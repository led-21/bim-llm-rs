//! `bim-model` — Decoder-only Mini Transformer (Llama-style) built on Rust + Candle.

use serde::{Deserialize, Serialize};

/// Hyperparameter configuration for the `bim-llm-rs` Transformer.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelConfig {
    pub vocab_size: usize,
    pub max_seq_len: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub d_ff: usize,
    pub rope_theta: f32,
}

impl ModelConfig {
    /// Debug / CPU-friendly configuration (~2M params).
    pub fn tiny() -> Self {
        Self {
            vocab_size: bim_tokenizer::VOCAB_SIZE,
            max_seq_len: 512,
            d_model: 192,
            n_layers: 4,
            n_heads: 4,
            d_ff: 512,
            rope_theta: 10_000.0,
        }
    }

    /// Baseline v1 configuration (~11.5M params, fits comfortably in 6 GB VRAM).
    pub fn small() -> Self {
        Self {
            vocab_size: bim_tokenizer::VOCAB_SIZE,
            max_seq_len: 1024,
            d_model: 384,
            n_layers: 6,
            n_heads: 6,
            d_ff: 1024,
            rope_theta: 10_000.0,
        }
    }
}
