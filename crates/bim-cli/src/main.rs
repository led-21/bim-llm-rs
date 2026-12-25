//! `bim-cli` — Command-line interface for `bim-llm-rs`.

use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::PathBuf;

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
        /// Dataset directory.
        #[arg(long)]
        data: PathBuf,
        /// Checkpoint output directory.
        #[arg(long)]
        out: PathBuf,
    },
    /// Generate a valid .bim project file from a structured floor specification.
    Generate {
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
        /// Output .bim file path.
        #[arg(long)]
        out: PathBuf,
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
        Commands::Train { data, out } => {
            let dev = bim_model::best_device()?;
            println!(
                "[bim-cli] train (planned Phase 4): device={dev:?}, data={}, out={}",
                data.display(),
                out.display()
            );
            Ok(())
        }
        Commands::Generate {
            width,
            depth,
            height,
            rooms,
            out,
        } => {
            println!(
                "[bim-cli] generate (planned Phase 4): {width}x{depth}x{height}m, rooms={rooms}, out={}",
                out.display()
            );
            Ok(())
        }
    }
}

fn cmd_synth(count: usize, out: &PathBuf, seed: u64, sample_bim: Option<&std::path::Path>) -> Result<()> {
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
    input: &PathBuf,
    out: &PathBuf,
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

    // Deterministic shuffle BEFORE train/val split (zero leakage between splits)
    let mut rng = StdRng::seed_from_u64(42);
    unique_floors.shuffle(&mut rng);

    let val_count = (unique_floors.len() * 15 / 100).max(1).min(unique_floors.len());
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

fn cmd_stats(data: &PathBuf) -> Result<()> {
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

fn cmd_compile(input: &PathBuf, out: &PathBuf, name: &str) -> Result<()> {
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

fn write_jsonl(path: &PathBuf, records: &[DatasetRecord]) -> Result<()> {
    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);
    for rec in records {
        serde_json::to_writer(&mut writer, rec)?;
        writeln!(writer)?;
    }
    writer.flush()?;
    Ok(())
}
