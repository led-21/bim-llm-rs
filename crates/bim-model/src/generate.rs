//! Autoregressive floor-plan generation with optional `GrammarMask` constrained decoding.

use std::fs;
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result};
use bim_ir::validator::{validate, ValidationReport};
use bim_ir::{FloorIr, FloorSpec};
use bim_tokenizer::codec::{decode_floor, encode_spec_prompt};
use bim_tokenizer::grammar::GrammarMask;
use bim_tokenizer::{id_special, SpecialToken, VOCAB_SIZE};
use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::{VarBuilder, VarMap};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use crate::transformer::BimTransformer;
use crate::ModelConfig;

/// Sampling configuration for autoregressive generation.
#[derive(Debug, Clone)]
pub struct GenerateConfig {
    /// Sampling temperature (`<= 0.0` uses greedy argmax).
    pub temperature: f32,
    /// Restrict sampling to top-k highest logits (`0` disables top-k truncation).
    pub top_k: usize,
    /// Maximum `<BIM>` tokens to generate before forcing termination.
    pub max_new_tokens: usize,
    /// Deterministic RNG seed.
    pub seed: u64,
    /// Enable finite-state `GrammarMask` logit masking (guarantees 100% syntactic validity).
    pub constrained: bool,
}

impl Default for GenerateConfig {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_k: 32,
            max_new_tokens: 768,
            seed: 42,
            constrained: true,
        }
    }
}

/// Result of a single autoregressive floor generation.
#[derive(Debug, Clone)]
pub struct GeneratedOutput {
    pub floor: FloorIr,
    pub tokens: Vec<u32>,
    pub elapsed_ms: f64,
}

/// Loads `config.json` and `model.safetensors` from a checkpoint directory.
pub fn load_checkpoint(
    checkpoint_dir: &Path,
    device: &Device,
) -> Result<(ModelConfig, VarMap, BimTransformer)> {
    let cfg_path = checkpoint_dir.join("config.json");
    let cfg_text = fs::read_to_string(&cfg_path)
        .with_context(|| format!("failed to read {}", cfg_path.display()))?;
    let cfg: ModelConfig = serde_json::from_str(&cfg_text)?;

    let mut varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, DType::F32, device);
    let model = BimTransformer::new(cfg.clone(), vb)?;

    let weights_path = checkpoint_dir.join("model.safetensors");
    varmap
        .load(&weights_path)
        .with_context(|| format!("failed to load {}", weights_path.display()))?;

    Ok((cfg, varmap, model))
}

/// Generates a [`FloorIr`] conditioned on `spec` using autoregressive sampling.
pub fn generate_floor(
    model: &BimTransformer,
    spec: &FloorSpec,
    cfg: &GenerateConfig,
    device: &Device,
) -> Result<GeneratedOutput> {
    let start = Instant::now();
    let mut tokens = encode_spec_prompt(spec);
    let mut mask = GrammarMask::new(spec);
    let mut rng = StdRng::seed_from_u64(cfg.seed);

    let max_total = model.config.max_seq_len.min(tokens.len() + cfg.max_new_tokens);
    let eos_id = id_special(SpecialToken::Eos);

    while tokens.len() < max_total && !mask.is_done() {
        let seq_len = tokens.len();
        let input = Tensor::from_slice(&tokens, (1, seq_len), device)?;
        let logits = model.forward(&input)?;
        let last_logits = logits.i((0, seq_len - 1, ..))?;
        let mut logits_vec = last_logits.to_vec1::<f32>()?;
        debug_assert_eq!(logits_vec.len(), VOCAB_SIZE);

        if cfg.constrained {
            // If approaching context limit and BimEnd is currently allowed, bias it so the floor closes cleanly
            let remaining = max_total - tokens.len();
            if remaining <= 4 {
                let bim_end_idx = id_special(SpecialToken::BimEnd) as usize;
                logits_vec[bim_end_idx] += 100.0;
            }
            mask.apply_to_logits(&mut logits_vec);
        }

        let next_tok = sample_next_token(&logits_vec, cfg.temperature, cfg.top_k, &mut rng);
        tokens.push(next_tok);

        if cfg.constrained {
            mask.advance(next_tok)?;
        } else if next_tok == eos_id {
            break;
        }
    }

    let floor = decode_floor(&tokens)?;
    Ok(GeneratedOutput {
        floor,
        tokens,
        elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
    })
}

/// Result of verifier-guided Best-of-N generation.
#[derive(Debug, Clone)]
pub struct BestOfOutput {
    pub best: GeneratedOutput,
    pub report: ValidationReport,
    pub score: f64,
    pub candidates_tried: usize,
    pub closed_candidates: usize,
    pub total_elapsed_ms: f64,
}

/// Runs `n` candidate generations (candidate 0 uses `cfg.temperature`; subsequent candidates
/// use `max(cfg.temperature, 0.35)` for diversity) and selects the highest-scoring floor
/// according to [`ValidationReport::quality_score`].
pub fn generate_best_of_n(
    model: &BimTransformer,
    spec: &FloorSpec,
    cfg: &GenerateConfig,
    n: usize,
    device: &Device,
) -> Result<BestOfOutput> {
    let n = n.max(1);
    let start = Instant::now();
    let mut best_pair: Option<(GeneratedOutput, ValidationReport, f64)> = None;
    let mut closed_candidates = 0usize;

    for i in 0..n {
        let mut c = cfg.clone();
        c.seed = cfg.seed.wrapping_add(i as u64);
        if i > 0 && c.temperature < 0.25 {
            c.temperature = 0.35;
        }
        let Ok(out) = generate_floor(model, spec, &c, device) else {
            continue;
        };
        let report = validate(&out.floor);
        if report.metrics.exterior_closed {
            closed_candidates += 1;
        }
        let score = report.quality_score();
        let better = best_pair
            .as_ref()
            .is_none_or(|(_, _, best_score)| score > *best_score);
        if better {
            best_pair = Some((out, report, score));
        }
    }

    let (best, report, score) = best_pair.context("all Best-of-N candidates failed to decode")?;
    Ok(BestOfOutput {
        best,
        report,
        score,
        candidates_tried: n,
        closed_candidates,
        total_elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
    })
}

fn sample_next_token<R: Rng + ?Sized>(
    logits: &[f32],
    temperature: f32,
    top_k: usize,
    rng: &mut R,
) -> u32 {
    if temperature <= 0.0 {
        return logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i as u32)
            .unwrap_or(0);
    }

    let mut candidates: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .filter(|(_, &v)| v.is_finite())
        .map(|(i, &v)| (i, v / temperature))
        .collect();

    if candidates.is_empty() {
        return 0;
    }

    if top_k > 0 && candidates.len() > top_k {
        candidates.sort_by(|a, b| b.1.total_cmp(&a.1));
        candidates.truncate(top_k);
    }

    let max_l = candidates
        .iter()
        .map(|&(_, v)| v)
        .fold(f32::NEG_INFINITY, f32::max);

    let mut probs: Vec<(usize, f64)> = Vec::with_capacity(candidates.len());
    let mut sum = 0.0f64;
    for (idx, val) in candidates {
        let p = ((val - max_l) as f64).exp();
        sum += p;
        probs.push((idx, p));
    }

    let mut target = rng.gen::<f64>() * sum;
    for (idx, p) in &probs {
        target -= *p;
        if target <= 0.0 {
            return *idx as u32;
        }
    }
    probs.last().map(|&(i, _)| i as u32).unwrap_or(0)
}
