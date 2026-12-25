//! Training and evaluation loop for `bim-llm-rs` (Stage 1 pretraining + Stage 2 fine-tuning).
//!
//! Uses:
//! - Dynamic per-batch padding (minimizes VRAM and compute on 6 GB GPUs)
//! - Masked Cross-Entropy loss computed ONLY over `<BIM>` geometry tokens (`<SPEC>` is masked)
//! - AdamW optimizer with linear warmup + cosine learning-rate decay
//! - Automatic best-validation checkpointing in `.safetensors` format

use std::fs;
use std::path::Path;
use std::time::Instant;

use anyhow::{ensure, Result};
use bim_tokenizer::{id_special, SpecialToken};
use candle_core::{DType, Device, Tensor};
use candle_nn::{loss, AdamW, Optimizer, ParamsAdamW, VarBuilder, VarMap};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use serde::{Deserialize, Serialize};

use crate::transformer::{count_parameters, BimTransformer};
use crate::ModelConfig;

/// Single tokenized training example.
#[derive(Debug, Clone)]
pub struct TrainingSample {
    pub tokens: Vec<u32>,
    /// Index of the first `<BIM>` token; tokens before this are conditioning prompt (`<SPEC>`).
    pub prompt_len: usize,
}

/// Hyperparameters controlling a training or fine-tuning run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainConfig {
    pub epochs: usize,
    pub batch_size: usize,
    pub learning_rate: f64,
    pub min_lr: f64,
    pub weight_decay: f64,
    pub warmup_steps: usize,
    pub eval_every_steps: usize,
    pub seed: u64,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            epochs: 5,
            batch_size: 8,
            learning_rate: 6e-4,
            min_lr: 6e-5,
            weight_decay: 0.01,
            warmup_steps: 50,
            eval_every_steps: 100,
            seed: 42,
        }
    }
}

/// Summary metrics persisted to `metrics.json` at the end of training.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainSummary {
    pub param_count: usize,
    pub total_steps: usize,
    pub final_train_loss: f64,
    pub best_val_loss: f64,
    pub avg_tokens_per_sec: f64,
    pub elapsed_secs: f64,
}

/// Computes next-token Cross-Entropy loss ONLY on `<BIM>` tokens (excluding `<SPEC>` and PAD).
pub fn compute_masked_ce_loss(
    model: &BimTransformer,
    batch: &[&TrainingSample],
    device: &Device,
) -> Result<(Tensor, usize)> {
    let bsz = batch.len();
    let max_seq_len = model.config.max_seq_len;
    let pad_id = id_special(SpecialToken::Pad);

    // Next-token prediction shifts by 1: input = tokens[..L-1], target = tokens[1..L]
    let max_input_len = batch
        .iter()
        .map(|s| s.tokens.len().min(max_seq_len).saturating_sub(1))
        .max()
        .unwrap_or(1)
        .max(1);

    let mut input_flat = vec![pad_id; bsz * max_input_len];
    let mut valid_positions: Vec<u32> = Vec::with_capacity(bsz * max_input_len);
    let mut valid_targets: Vec<u32> = Vec::with_capacity(bsz * max_input_len);

    for (b, sample) in batch.iter().enumerate() {
        let len = sample.tokens.len().min(max_seq_len);
        if len < 2 {
            continue;
        }
        let inp_len = len - 1;
        let row_offset = b * max_input_len;
        input_flat[row_offset..row_offset + inp_len].copy_from_slice(&sample.tokens[..inp_len]);

        // Position `t` predicts `sample.tokens[t + 1]`.
        // We compute loss starting when target index `t + 1 >= sample.prompt_len`.
        let start_t = sample.prompt_len.saturating_sub(1);
        for t in start_t..inp_len {
            valid_positions.push((row_offset + t) as u32);
            valid_targets.push(sample.tokens[t + 1]);
        }
    }

    ensure!(
        !valid_positions.is_empty(),
        "batch has zero valid <BIM> target tokens"
    );

    let valid_count = valid_positions.len();
    let input_tensor = Tensor::from_vec(input_flat, (bsz, max_input_len), device)?;
    let logits = model.forward(&input_tensor)?; // (B, T, V)
    let flat_logits = logits.reshape((bsz * max_input_len, model.config.vocab_size))?;

    let pos_tensor = Tensor::from_vec(valid_positions, (valid_count,), device)?;
    let tgt_tensor = Tensor::from_vec(valid_targets, (valid_count,), device)?;

    let selected_logits = flat_logits.index_select(&pos_tensor, 0)?;
    let ce_loss = loss::cross_entropy(&selected_logits, &tgt_tensor)?;

    Ok((ce_loss, valid_count))
}

/// Evaluates average masked Cross-Entropy loss over a validation dataset.
pub fn evaluate_loss(
    model: &BimTransformer,
    val_samples: &[TrainingSample],
    batch_size: usize,
    device: &Device,
) -> Result<f64> {
    if val_samples.is_empty() {
        return Ok(f64::NAN);
    }
    let mut total_loss = 0.0f64;
    let mut total_tokens = 0usize;

    for chunk in val_samples.chunks(batch_size.max(1)) {
        let refs: Vec<&TrainingSample> = chunk.iter().collect();
        let (loss_t, n_tok) = compute_masked_ce_loss(model, &refs, device)?;
        let loss_val = loss_t.to_scalar::<f32>()? as f64;
        total_loss += loss_val * (n_tok as f64);
        total_tokens += n_tok;
    }

    Ok(if total_tokens > 0 {
        total_loss / (total_tokens as f64)
    } else {
        f64::NAN
    })
}

/// Linear warmup followed by cosine annealing learning-rate schedule.
pub fn cosine_lr(
    step: usize,
    total_steps: usize,
    warmup_steps: usize,
    max_lr: f64,
    min_lr: f64,
) -> f64 {
    if total_steps == 0 {
        return max_lr;
    }
    if warmup_steps > 0 && step < warmup_steps {
        return max_lr * ((step + 1) as f64 / warmup_steps as f64);
    }
    let decay_steps = total_steps.saturating_sub(warmup_steps).max(1);
    let progress = ((step.saturating_sub(warmup_steps)) as f64 / decay_steps as f64).clamp(0.0, 1.0);
    let cosine = 0.5 * (1.0 + (std::f64::consts::PI * progress).cos());
    min_lr + (max_lr - min_lr) * cosine
}

/// Trains a new model (or fine-tunes from `init_checkpoint`) and saves the best checkpoint to `out_dir`.
pub fn train_model(
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    train_samples: &[TrainingSample],
    val_samples: &[TrainingSample],
    out_dir: &Path,
    init_checkpoint: Option<&Path>,
    device: &Device,
) -> Result<TrainSummary> {
    ensure!(!train_samples.is_empty(), "train_samples cannot be empty");
    fs::create_dir_all(out_dir)?;

    let mut varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, DType::F32, device);
    let model = BimTransformer::new(model_cfg.clone(), vb)?;

    if let Some(ckpt_dir) = init_checkpoint {
        let weights_path = ckpt_dir.join("model.safetensors");
        varmap.load(&weights_path)?;
        println!(
            "[train] Loaded initial weights for fine-tuning from {}",
            weights_path.display()
        );
    }

    let param_count = count_parameters(&varmap);
    println!(
        "[train] Device={device:?} | params={param_count} ({:.2}M) | train={} val={}",
        param_count as f64 / 1e6,
        train_samples.len(),
        val_samples.len()
    );

    // Persist config immediately
    fs::write(
        out_dir.join("config.json"),
        serde_json::to_string_pretty(&model_cfg)?,
    )?;

    let mut opt = AdamW::new(
        varmap.all_vars(),
        ParamsAdamW {
            lr: train_cfg.learning_rate,
            weight_decay: train_cfg.weight_decay,
            ..ParamsAdamW::default()
        },
    )?;

    let steps_per_epoch = (train_samples.len() + train_cfg.batch_size - 1) / train_cfg.batch_size;
    let total_steps = steps_per_epoch * train_cfg.epochs;
    let mut rng = StdRng::seed_from_u64(train_cfg.seed);
    let mut order: Vec<usize> = (0..train_samples.len()).collect();

    let start_time = Instant::now();
    let mut global_step = 0usize;
    let mut total_bim_tokens = 0usize;
    let mut best_val_loss = f64::INFINITY;
    let mut final_train_loss = f64::NAN;

    for epoch in 0..train_cfg.epochs {
        order.shuffle(&mut rng);
        for chunk in order.chunks(train_cfg.batch_size) {
            let lr = cosine_lr(
                global_step,
                total_steps,
                train_cfg.warmup_steps,
                train_cfg.learning_rate,
                train_cfg.min_lr,
            );
            opt.set_learning_rate(lr);

            let batch: Vec<&TrainingSample> = chunk.iter().map(|&i| &train_samples[i]).collect();
            let (loss_t, n_tok) = compute_masked_ce_loss(&model, &batch, device)?;
            opt.backward_step(&loss_t)?;

            let loss_val = loss_t.to_scalar::<f32>()? as f64;
            final_train_loss = loss_val;
            total_bim_tokens += n_tok;
            global_step += 1;

            let is_eval_step = global_step == 1
                || global_step % train_cfg.eval_every_steps == 0
                || global_step == total_steps;

            if is_eval_step {
                let val_loss = evaluate_loss(&model, val_samples, train_cfg.batch_size, device)?;
                let elapsed = start_time.elapsed().as_secs_f64().max(1e-6);
                let tok_s = total_bim_tokens as f64 / elapsed;

                let improved = val_loss.is_finite() && val_loss < best_val_loss;
                if improved {
                    best_val_loss = val_loss;
                    varmap.save(out_dir.join("model.safetensors"))?;
                }

                println!(
                    "[train] ep={}/{} step={}/{} lr={:.2e} train_loss={:.4} val_loss={:.4} ({:.0} tok/s){}",
                    epoch + 1,
                    train_cfg.epochs,
                    global_step,
                    total_steps,
                    lr,
                    loss_val,
                    val_loss,
                    tok_s,
                    if improved { " *best*" } else { "" }
                );
            }
        }
    }

    // Ensure a checkpoint always exists even if val_samples was empty
    if !out_dir.join("model.safetensors").exists() {
        varmap.save(out_dir.join("model.safetensors"))?;
    }

    let elapsed_secs = start_time.elapsed().as_secs_f64();
    let summary = TrainSummary {
        param_count,
        total_steps: global_step,
        final_train_loss,
        best_val_loss,
        avg_tokens_per_sec: total_bim_tokens as f64 / elapsed_secs.max(1e-6),
        elapsed_secs,
    };

    fs::write(
        out_dir.join("metrics.json"),
        serde_json::to_string_pretty(&summary)?,
    )?;

    Ok(summary)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::best_device;
    use bim_ir::synth::generate_synthetic_floor;
    use bim_tokenizer::codec::encode_floor;

    #[test]
    fn single_batch_overfit_decreases_loss() -> Result<()> {
        let device = best_device()?;
        let mut rng = StdRng::seed_from_u64(7);
        let floor = generate_synthetic_floor(&mut rng);
        let enc = encode_floor(&floor);
        let sample = TrainingSample {
            tokens: enc.tokens,
            prompt_len: enc.prompt_len,
        };

        let cfg = ModelConfig {
            vocab_size: bim_tokenizer::VOCAB_SIZE,
            max_seq_len: 512,
            d_model: 64,
            n_layers: 2,
            n_heads: 2,
            d_ff: 128,
            rope_theta: 10_000.0,
        };
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
        let model = BimTransformer::new(cfg, vb)?;
        let mut opt = AdamW::new(
            varmap.all_vars(),
            ParamsAdamW {
                lr: 3e-3,
                ..ParamsAdamW::default()
            },
        )?;

        let mut initial_loss = 0.0f64;
        let mut last_loss = 0.0f64;
        for step in 0..15 {
            let (loss_t, _) = compute_masked_ce_loss(&model, &[&sample], &device)?;
            let val = loss_t.to_scalar::<f32>()? as f64;
            if step == 0 {
                initial_loss = val;
            }
            last_loss = val;
            opt.backward_step(&loss_t)?;
        }

        println!("[bim-model] Overfit smoke test: loss {initial_loss:.4} -> {last_loss:.4}");
        assert!(
            last_loss < initial_loss * 0.6,
            "expected loss to drop significantly (start={initial_loss:.4}, end={last_loss:.4})"
        );
        Ok(())
    }
}
