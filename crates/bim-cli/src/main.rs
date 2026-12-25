//! `bim-cli` — Command-line interface for `bim-llm-rs`.

use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use serde::{Deserialize, Serialize};
use walkdir::WalkDir;

use bim_ir::bim_codec::{compile_to_bim_json, extract_floors_from_bim, ExtractConfig};
use bim_ir::canonical::{dihedral_hash, dihedral_variants};
use bim_ir::dsl::{format_ir, parse_ir};
use bim_ir::synth::generate_synthetic_floor;
use bim_ir::validator::validate;
use bim_ir::{FloorSpec, Tick};
use bim_model::generate::{generate_best_of_n, load_checkpoint, GenerateConfig};
use bim_model::train::{train_model, TrainConfig, TrainingSample};
use bim_model::{best_device, ModelConfig};
use bim_tokenizer::codec::encode_floor;
use bim_tokenizer::grammar::GrammarMask;

#[derive(Debug, Serialize, Deserialize)]
struct DatasetRecord {
    id: String,
    hash: String,
    source: String,
    tokens_est: usize,
    ir: String,
}

#[derive(Parser)]
#[command(
    name = "bim-cli",
    version,
    about = "Domain-specific Mini LLM in Rust + CUDA for generating DotNetBIM .bim models"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Generate procedural synthetic floor plans in BIM-IR v1 format.
    Synth {
        /// Number of unique synthetic floors to generate.
        #[arg(long, default_value_t = 1000)]
        count: usize,
        /// Output directory (stored outside the Git repo, e.g. ../data/synthetic).
        #[arg(long)]
        out: PathBuf,
        /// Deterministic random seed.
        #[arg(long, default_value_t = 2026)]
        seed: u64,
        /// Optional path to export the first generated floor as a DotNetBIM .bim file.
        #[arg(long)]
        sample_bim: Option<PathBuf>,
    },
    /// Extract and canonically deduplicate single-floor plans from local .bim files.
    Extract {
        /// Root directory containing .bim project files.
        #[arg(long)]
        input: PathBuf,
        /// Output directory for extracted dataset (train.jsonl / val.jsonl).
        #[arg(long)]
        out: PathBuf,
        /// Apply 8x dihedral symmetry augmentation to the training split.
        #[arg(long, default_value_t = true)]
        augment: bool,
        /// Maximum walls per floor to include.
        #[arg(long, default_value_t = 80)]
        max_walls: usize,
        /// Maximum estimated tokens per floor.
        #[arg(long, default_value_t = 1024)]
        max_tokens: usize,
    },
    /// Inspect dataset statistics and geometric validity.
    Stats {
        /// Dataset directory containing train.jsonl / val.jsonl.
        #[arg(long)]
        data: PathBuf,
    },
    /// Compile a BIM-IR v1 text file into a DotNetBIM .bim JSON file.
    Compile {
        /// Input BIM-IR v1 text file.
        #[arg(long)]
        input: PathBuf,
        /// Output .bim file path.
        #[arg(long)]
        out: PathBuf,
        /// Project name inside the .bim file.
        #[arg(long, default_value = "bim-llm-rs Generated Floor")]
        name: String,
    },
    /// Train or fine-tune the Mini Transformer (CPU or CUDA).
    Train {
        /// Dataset directory containing train.jsonl and val.jsonl.
        #[arg(long)]
        data: PathBuf,
        /// Checkpoint output directory.
        #[arg(long)]
        out: PathBuf,
        /// Model profile: tiny (~2M), small (~11.5M), medium (~26M). Ignored if --init is set.
        #[arg(long, default_value = "small")]
        profile: String,
        /// Optional checkpoint directory to initialize weights from (Stage 2 fine-tuning).
        #[arg(long)]
        init: Option<PathBuf>,
        /// Number of training epochs.
        #[arg(long, default_value_t = 5)]
        epochs: usize,
        /// Batch size.
        #[arg(long, default_value_t = 8)]
        batch_size: usize,
        /// Peak learning rate.
        #[arg(long, default_value_t = 6e-4)]
        lr: f64,
        /// Evaluate validation loss every N optimizer steps.
        #[arg(long, default_value_t = 100)]
        eval_every: usize,
        /// Random seed for batch shuffling.
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
    /// Evaluate a trained checkpoint on validation specs (validity, closure, spec fidelity).
    Eval {
        /// Trained checkpoint directory.
        #[arg(long)]
        checkpoint: PathBuf,
        /// Dataset directory containing val.jsonl.
        #[arg(long)]
        data: PathBuf,
        /// Number of validation specs to generate and score.
        #[arg(long, default_value_t = 20)]
        limit: usize,
        /// Sampling temperature (0.0 for greedy).
        #[arg(long, default_value_t = 0.2)]
        temperature: f32,
        /// Number of verifier-ranked candidates per spec (1 = Pass@1, 8 = Best-of-8).
        #[arg(long, default_value_t = 1)]
        best_of: usize,
        /// Disable GrammarMask constrained decoding (for ablation benchmarks).
        #[arg(long, default_value_t = false)]
        unconstrained: bool,
        /// Deterministic seed.
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
    /// Generate a valid .bim project file from a structured floor specification.
    Generate {
        /// Trained checkpoint directory (config.json + model.safetensors).
        #[arg(long)]
        checkpoint: PathBuf,
        /// Building width in meters.
        #[arg(long)]
        width: f64,
        /// Building depth in meters.
        #[arg(long)]
        depth: f64,
        /// Floor-to-floor height in meters.
        #[arg(long, default_value_t = 3.0)]
        height: f64,
        /// Target number of enclosed rooms.
        #[arg(long, default_value_t = 4)]
        rooms: u16,
        /// Target number of doors.
        #[arg(long, default_value_t = 4)]
        doors: u16,
        /// Target number of windows.
        #[arg(long, default_value_t = 5)]
        wins: u16,
        /// Target number of structural columns.
        #[arg(long, default_value_t = 9)]
        cols: u16,
        /// Sampling temperature (0.0 for greedy argmax).
        #[arg(long, default_value_t = 0.3)]
        temperature: f32,
        /// Top-k sampling truncation.
        #[arg(long, default_value_t = 32)]
        top_k: usize,
        /// Number of verifier-ranked candidates (Best-of-N).
        #[arg(long, default_value_t = 8)]
        best_of: usize,
        /// Deterministic RNG seed.
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Disable GrammarMask constrained decoding.
        #[arg(long, default_value_t = false)]
        unconstrained: bool,
        /// Output .bim file path.
        #[arg(long)]
        out: PathBuf,
        /// Optional path to also save the generated BIM-IR v1 text.
        #[arg(long)]
        out_ir: Option<PathBuf>,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Commands::Synth {
            count,
            out,
            seed,
            sample_bim,
        } => cmd_synth(count, &out, seed, sample_bim.as_deref()),
        Commands::Extract {
            input,
            out,
            augment,
            max_walls,
            max_tokens,
        } => cmd_extract(&input, &out, augment, max_walls, max_tokens),
        Commands::Stats { data } => cmd_stats(&data),
        Commands::Compile { input, out, name } => cmd_compile(&input, &out, &name),
        Commands::Train {
            data,
            out,
            profile,
            init,
            epochs,
            batch_size,
            lr,
            eval_every,
            seed,
        } => cmd_train(
            &data,
            &out,
            &profile,
            init.as_deref(),
            epochs,
            batch_size,
            lr,
            eval_every,
            seed,
        ),
        Commands::Eval {
            checkpoint,
            data,
            limit,
            temperature,
            best_of,
            unconstrained,
            seed,
        } => cmd_eval(&checkpoint, &data, limit, temperature, best_of, !unconstrained, seed),
        Commands::Generate {
            checkpoint,
            width,
            depth,
            height,
            rooms,
            doors,
            wins,
            cols,
            temperature,
            top_k,
            best_of,
            seed,
            unconstrained,
            out,
            out_ir,
        } => {
            let spec = FloorSpec {
                width: Tick::from_meters(width),
                depth: Tick::from_meters(depth),
                height: Tick::from_meters(height),
                rooms,
                doors,
                wins,
                cols,
            };
            cmd_generate(
                &checkpoint,
                &spec,
                GenerateConfig {
                    temperature,
                    top_k,
                    max_new_tokens: 768,
                    seed,
                    constrained: !unconstrained,
                },
                best_of,
                &out,
                out_ir.as_deref(),
            )
        }
    }
}

fn load_training_samples(path: &Path) -> Result<Vec<TrainingSample>> {
    let file = File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
    let reader = BufReader::new(file);
    let mut samples = Vec::new();
    for line in reader.lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let rec: DatasetRecord = serde_json::from_str(&line)?;
        let floor = parse_ir(&rec.ir)?;
        let enc = encode_floor(&floor);
        samples.push(TrainingSample {
            tokens: enc.tokens,
            prompt_len: enc.prompt_len,
        });
    }
    Ok(samples)
}

#[allow(clippy::too_many_arguments)]
fn cmd_train(
    data: &Path,
    out: &Path,
    profile: &str,
    init: Option<&Path>,
    epochs: usize,
    batch_size: usize,
    lr: f64,
    eval_every: usize,
    seed: u64,
) -> Result<()> {
    let device = best_device()?;
    let model_cfg = if let Some(init_dir) = init {
        let cfg_text = fs::read_to_string(init_dir.join("config.json"))?;
        serde_json::from_str(&cfg_text)?
    } else {
        ModelConfig::from_profile(profile)?
    };

    let train_samples = load_training_samples(&data.join("train.jsonl"))?;
    let val_path = data.join("val.jsonl");
    let val_samples = if val_path.exists() {
        load_training_samples(&val_path)?
    } else {
        Vec::new()
    };

    let train_cfg = TrainConfig {
        epochs,
        batch_size,
        learning_rate: lr,
        min_lr: lr * 0.1,
        weight_decay: 0.01,
        warmup_steps: (epochs * (train_samples.len() / batch_size.max(1)) / 10).clamp(5, 200),
        eval_every_steps: eval_every,
        seed,
    };

    let summary = train_model(
        model_cfg,
        train_cfg,
        &train_samples,
        &val_samples,
        out,
        init,
        &device,
    )?;

    println!(
        "[train] Done in {:.1}s | best_val_loss={:.4} | avg {:.0} tok/s | saved to {}",
        summary.elapsed_secs,
        summary.best_val_loss,
        summary.avg_tokens_per_sec,
        out.display()
    );
    Ok(())
}

fn cmd_eval(
    checkpoint: &Path,
    data: &Path,
    limit: usize,
    temperature: f32,
    best_of: usize,
    constrained: bool,
    seed: u64,
) -> Result<()> {
    let device = best_device()?;
    let (_cfg, _vm, model) = load_checkpoint(checkpoint, &device)?;

    let file = File::open(data.join("val.jsonl"))?;
    let reader = BufReader::new(file);

    let mut total = 0usize;
    let mut compiled = 0usize;
    let mut valid = 0usize;
    let mut closed = 0usize;
    let mut sum_op_rate = 0.0f64;
    let mut sum_w_err = 0.0f64;
    let mut sum_d_err = 0.0f64;
    let mut sum_ms = 0.0f64;

    for (idx, line) in reader.lines().enumerate() {
        if idx >= limit {
            break;
        }
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let rec: DatasetRecord = serde_json::from_str(&line)?;
        let gt_floor = parse_ir(&rec.ir)?;
        total += 1;

        let gen_cfg = GenerateConfig {
            temperature,
            top_k: 32,
            max_new_tokens: 768,
            seed: seed + (idx as u64) * 100,
            constrained,
        };

        if let Ok(res) = generate_best_of_n(&model, &gt_floor.spec, &gen_cfg, best_of, &device) {
            sum_ms += res.total_elapsed_ms;
            if compile_to_bim_json(&res.best.floor, "Eval Floor").is_ok() {
                compiled += 1;
            }
            if res.report.is_valid {
                valid += 1;
            }
            if res.report.metrics.exterior_closed {
                closed += 1;
            }
            sum_op_rate += res.report.metrics.opening_validity_rate;
            sum_w_err += res.report.metrics.width_error_m;
            sum_d_err += res.report.metrics.depth_error_m;
        }
    }

    if total == 0 {
        println!("[eval] No validation samples found.");
        return Ok(());
    }

    let n = total as f64;
    println!(
        "[eval] samples={total} best_of={best_of} constrained={constrained} temp={temperature:.2} | compile={:.1}% valid={:.1}% closed_ext={:.1}% op_valid={:.1}% | width_MAE={:.2}m depth_MAE={:.2}m | avg_latency={:.0}ms",
        100.0 * compiled as f64 / n,
        100.0 * valid as f64 / n,
        100.0 * closed as f64 / n,
        100.0 * sum_op_rate / n,
        sum_w_err / n,
        sum_d_err / n,
        sum_ms / n
    );
    Ok(())
}

fn cmd_generate(
    checkpoint: &Path,
    spec: &FloorSpec,
    cfg: GenerateConfig,
    best_of: usize,
    out_bim: &Path,
    out_ir: Option<&Path>,
) -> Result<()> {
    let device = best_device()?;
    let (_model_cfg, _vm, model) = load_checkpoint(checkpoint, &device)?;

    let res = generate_best_of_n(&model, spec, &cfg, best_of, &device)?;
    let report = &res.report;

    println!(
        "[generate] Best of {} ({} closed) -> {} tokens in {:.1} ms on {device:?} | score={:.1}",
        res.candidates_tried,
        res.closed_candidates,
        res.best.tokens.len(),
        res.total_elapsed_ms,
        res.score
    );
    println!(
        "[generate] Valid={} | closed_ext={} | overlap_walls={} dup_cols={} | walls={} openings={} slabs={} cols={} | width_err={:.2}m depth_err={:.2}m",
        report.is_valid,
        report.metrics.exterior_closed,
        report.metrics.overlapping_walls,
        report.metrics.duplicate_columns,
        report.metrics.wall_count,
        report.metrics.opening_count,
        report.metrics.slab_count,
        report.metrics.column_count,
        report.metrics.width_error_m,
        report.metrics.depth_error_m
    );
    if !report.errors.is_empty() {
        println!("[generate] Errors: {:?}", report.errors);
    }

    if let Some(ir_path) = out_ir {
        if let Some(parent) = ir_path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(ir_path, format_ir(&res.best.floor))?;
        println!("[generate] Saved BIM-IR -> {}", ir_path.display());
    }

    if let Some(parent) = out_bim.parent() {
        fs::create_dir_all(parent)?;
    }
    let bim_json = compile_to_bim_json(&res.best.floor, "bim-llm-rs AI Generated Floor")?;
    fs::write(out_bim, bim_json)?;
    println!("[generate] Saved DotNetBIM .bim -> {}", out_bim.display());
    Ok(())
}

fn cmd_synth(
    count: usize,
    out: &Path,
    seed: u64,
    sample_bim: Option<&Path>,
) -> Result<()> {
    fs::create_dir_all(out)?;
    let mut rng = StdRng::seed_from_u64(seed);
    let mut seen_hashes = HashSet::with_capacity(count);
    let mut records = Vec::with_capacity(count);

    let mut attempts = 0usize;
    let max_attempts = count.saturating_mul(10).max(100);
    let mut sample_written = false;

    while records.len() < count && attempts < max_attempts {
        attempts += 1;
        let floor = generate_synthetic_floor(&mut rng);
        let report = validate(&floor);
        if !report.is_valid {
            continue;
        }
        let hash = dihedral_hash(&floor);
        if !seen_hashes.insert(hash.clone()) {
            continue;
        }

        if let Some(sample_path) = sample_bim {
            if !sample_written {
                if let Some(parent) = sample_path.parent() {
                    fs::create_dir_all(parent)?;
                }
                let bim_json = compile_to_bim_json(&floor, "bim-llm-rs Synthetic Sample")?;
                fs::write(sample_path, bim_json)?;
                println!("[synth] Exported sample .bim -> {}", sample_path.display());
                sample_written = true;
            }
        }

        let idx = records.len();
        records.push(DatasetRecord {
            id: format!("synth-{idx:06}"),
            hash,
            source: "synthetic".to_string(),
            tokens_est: floor.estimated_tokens(),
            ir: format_ir(&floor),
        });
    }

    let val_count = (records.len() / 20).max(1).min(records.len());
    let split_idx = records.len() - val_count;
    write_jsonl(&out.join("train.jsonl"), &records[..split_idx])?;
    write_jsonl(&out.join("val.jsonl"), &records[split_idx..])?;

    println!(
        "[synth] Generated {} unique valid floors ({} train / {} val) in {}",
        records.len(),
        split_idx,
        val_count,
        out.display()
    );
    Ok(())
}

fn cmd_extract(
    input: &Path,
    out: &Path,
    augment: bool,
    max_walls: usize,
    max_tokens: usize,
) -> Result<()> {
    fs::create_dir_all(out)?;
    let cfg = ExtractConfig {
        max_walls,
        max_tokens,
        ..ExtractConfig::default()
    };

    let mut files_scanned = 0usize;
    let mut files_failed = 0usize;
    let mut total_floors_seen = 0usize;
    let mut seen_hashes: HashSet<String> = HashSet::new();
    let mut unique_floors = Vec::new();

    for entry in WalkDir::new(input).into_iter().filter_map(|e| e.ok()) {
        if !entry.file_type().is_file() {
            continue;
        }
        if entry.path().extension().and_then(|s| s.to_str()) != Some("bim") {
            continue;
        }
        files_scanned += 1;
        let content = match fs::read_to_string(entry.path()) {
            Ok(c) => c,
            Err(_) => {
                files_failed += 1;
                continue;
            }
        };
        let extracted = match extract_floors_from_bim(&content, &cfg) {
            Ok(v) => v,
            Err(_) => {
                files_failed += 1;
                continue;
            }
        };

        let rel_source = entry
            .path()
            .strip_prefix(input)
            .unwrap_or(entry.path())
            .display()
            .to_string();

        for item in extracted {
            total_floors_seen += 1;
            if seen_hashes.insert(item.dihedral_hash.clone()) {
                unique_floors.push((rel_source.clone(), item));
            }
        }
    }

    let mut rng = StdRng::seed_from_u64(42);
    unique_floors.shuffle(&mut rng);

    let val_count = (unique_floors.len() * 15 / 100)
        .max(1)
        .min(unique_floors.len());
    let train_count = unique_floors.len().saturating_sub(val_count);

    let mut train_records = Vec::new();
    for (idx, (src, item)) in unique_floors[..train_count].iter().enumerate() {
        if augment {
            for (sym_i, variant) in dihedral_variants(&item.floor).into_iter().enumerate() {
                train_records.push(DatasetRecord {
                    id: format!("real-{idx:04}-sym{sym_i}"),
                    hash: item.dihedral_hash.clone(),
                    source: format!("{src} [{}]", item.level_id),
                    tokens_est: variant.estimated_tokens(),
                    ir: format_ir(&variant),
                });
            }
        } else {
            train_records.push(DatasetRecord {
                id: format!("real-{idx:04}"),
                hash: item.dihedral_hash.clone(),
                source: format!("{src} [{}]", item.level_id),
                tokens_est: item.floor.estimated_tokens(),
                ir: format_ir(&item.floor),
            });
        }
    }

    let mut val_records = Vec::new();
    for (idx, (src, item)) in unique_floors[train_count..].iter().enumerate() {
        val_records.push(DatasetRecord {
            id: format!("real-val-{idx:04}"),
            hash: item.dihedral_hash.clone(),
            source: format!("{src} [{}]", item.level_id),
            tokens_est: item.floor.estimated_tokens(),
            ir: format_ir(&item.floor),
        });
    }

    write_jsonl(&out.join("train.jsonl"), &train_records)?;
    write_jsonl(&out.join("val.jsonl"), &val_records)?;

    println!("[extract] Scanned {files_scanned} .bim files ({files_failed} failed)");
    println!(
        "[extract] Candidate floors: {total_floors_seen} -> Unique (dihedral-deduped): {}",
        unique_floors.len()
    );
    println!(
        "[extract] Split saved to {}: {} train records (augment={augment}) / {} val records",
        out.display(),
        train_records.len(),
        val_records.len()
    );
    Ok(())
}

fn cmd_stats(data: &Path) -> Result<()> {
    for split in ["train.jsonl", "val.jsonl"] {
        let path = data.join(split);
        if !path.exists() {
            continue;
        }
        let file = File::open(&path)?;
        let reader = BufReader::new(file);

        let mut tokens = Vec::new();
        let mut valid_count = 0usize;
        let mut closed_count = 0usize;
        let mut grammar_ok_count = 0usize;
        let mut total = 0usize;

        for line in reader.lines() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            let rec: DatasetRecord = serde_json::from_str(&line)?;
            let floor = parse_ir(&rec.ir)?;
            let report = validate(&floor);
            let encoded = encode_floor(&floor);
            let mut mask = GrammarMask::new(&floor.spec);
            let grammar_ok = encoded.tokens[encoded.prompt_len..]
                .iter()
                .all(|&tok| mask.advance(tok).is_ok())
                && mask.is_done();

            total += 1;
            tokens.push(encoded.tokens.len());
            if report.is_valid {
                valid_count += 1;
            }
            if report.metrics.exterior_closed {
                closed_count += 1;
            }
            if grammar_ok {
                grammar_ok_count += 1;
            }
        }

        if total == 0 {
            println!("[stats] {split}: 0 records");
            continue;
        }
        tokens.sort_unstable();
        let med = tokens[tokens.len() / 2];
        let p90 = tokens[(tokens.len() * 90 / 100).min(tokens.len() - 1)];
        let max = *tokens.last().unwrap();
        let min = tokens[0];

        println!(
            "[stats] {split}: {total} records | exact tokens min={min} med={med} p90={p90} max={max} | valid={:.1}% | closed_ext={:.1}% | grammar_ok={:.1}%",
            100.0 * valid_count as f64 / total as f64,
            100.0 * closed_count as f64 / total as f64,
            100.0 * grammar_ok_count as f64 / total as f64
        );
    }
    Ok(())
}

fn cmd_compile(input: &Path, out: &Path, name: &str) -> Result<()> {
    let text = fs::read_to_string(input)
        .with_context(|| format!("failed to read {}", input.display()))?;
    let floor = parse_ir(&text)?;
    let report = validate(&floor);
    println!(
        "[compile] Valid={} | walls={} openings={} slabs={} cols={} | warnings={}",
        report.is_valid,
        report.metrics.wall_count,
        report.metrics.opening_count,
        report.metrics.slab_count,
        report.metrics.column_count,
        report.warnings.len()
    );
    let bim_json = compile_to_bim_json(&floor, name)?;
    if let Some(parent) = out.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(out, bim_json)?;
    println!("[compile] Wrote DotNetBIM file -> {}", out.display());
    Ok(())
}

fn write_jsonl(path: &Path, records: &[DatasetRecord]) -> Result<()> {
    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);
    for rec in records {
        serde_json::to_writer(&mut writer, rec)?;
        writeln!(writer)?;
    }
    writer.flush()?;
    Ok(())
}
