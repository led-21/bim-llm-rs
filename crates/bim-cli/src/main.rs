//! `bim-cli` — Command-line interface for `bim-llm-rs`.

use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand};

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
        /// Number of synthetic floors to generate.
        #[arg(long, default_value_t = 1000)]
        count: usize,
        /// Output directory (stored outside the Git repo, e.g. ../data/synthetic).
        #[arg(long)]
        out: PathBuf,
    },
    /// Extract and canonically deduplicate single-floor plans from local .bim files.
    Extract {
        /// Root directory containing .bim project files.
        #[arg(long)]
        input: PathBuf,
        /// Output directory for extracted dataset.
        #[arg(long)]
        out: PathBuf,
    },
    /// Inspect dataset statistics and vocabulary coverage.
    Stats {
        /// Dataset directory.
        #[arg(long)]
        data: PathBuf,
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
        Commands::Synth { count, out } => {
            println!("[bim-cli] synth (planned Phase 2): count={count}, out={}", out.display());
        }
        Commands::Extract { input, out } => {
            println!(
                "[bim-cli] extract (planned Phase 2): input={}, out={}",
                input.display(),
                out.display()
            );
        }
        Commands::Stats { data } => {
            println!("[bim-cli] stats (planned Phase 2): data={}", data.display());
        }
        Commands::Train { data, out } => {
            println!(
                "[bim-cli] train (planned Phase 4): data={}, out={}",
                data.display(),
                out.display()
            );
        }
        Commands::Generate { width, depth, height, rooms, out } => {
            println!(
                "[bim-cli] generate (planned Phase 4): {width}x{depth}x{height}m, rooms={rooms}, out={}",
                out.display()
            );
        }
    }

    Ok(())
}
