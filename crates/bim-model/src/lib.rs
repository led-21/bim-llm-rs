//! `bim-model` — Decoder-only Mini Transformer (Llama-style) built from scratch in Rust + Candle.
//!
//! Modules:
//! - [`transformer`] — RMSNorm, RoPE, Multi-Head Causal Self-Attention, SwiGLU MLP, `BimTransformer`
//! - [`train`] — Masked Cross-Entropy training loop (AdamW, cosine LR, `.safetensors` checkpoints)
//! - [`generate`] — Autoregressive sampler with `GrammarMask` constrained decoding

pub mod generate;
pub mod train;
pub mod transformer;

use anyhow::{bail, Result};
use candle_core::Device;
use serde::{Deserialize, Serialize};

/// Returns the preferred compute device: CUDA GPU 0 when compiled with `--features cuda`
/// and available at runtime, falling back to CPU otherwise.
pub fn best_device() -> Result<Device> {
    #[cfg(feature = "cuda")]
    {
        if candle_core::utils::cuda_is_available() {
            return Ok(Device::new_cuda(0)?);
        }
    }
    Ok(Device::Cpu)
}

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
    /// Debug / fast-iteration profile (~2.0M params).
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

    /// Baseline v1 profile (~11.5M params, fits comfortably in 6 GB VRAM).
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

    /// Stretch profile (~26M params, ~4.5 GB VRAM with moderate batch size).
    pub fn medium() -> Self {
        Self {
            vocab_size: bim_tokenizer::VOCAB_SIZE,
            max_seq_len: 1024,
            d_model: 512,
            n_layers: 8,
            n_heads: 8,
            d_ff: 1536,
            rope_theta: 10_000.0,
        }
    }

    /// Resolves a named profile (`"tiny"`, `"small"`, or `"medium"`).
    pub fn from_profile(name: &str) -> Result<Self> {
        match name.to_lowercase().as_str() {
            "tiny" => Ok(Self::tiny()),
            "small" => Ok(Self::small()),
            "medium" => Ok(Self::medium()),
            other => bail!("unknown model profile '{other}' (expected: tiny, small, medium)"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Tensor};
    use std::time::Instant;

    #[test]
    fn device_matmul_smoke_test() -> Result<()> {
        let device = best_device()?;
        println!("[bim-model] Active device: {device:?}");

        #[cfg(feature = "cuda")]
        assert!(device.is_cuda(), "Expected CUDA device when built with --features cuda");

        let a = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0], (2, 2), &device)?;
        let b = Tensor::from_slice(&[5.0f32, 6.0, 7.0, 8.0], (2, 2), &device)?;
        let c = a.matmul(&b)?.to_vec2::<f32>()?;
        assert_eq!(c, vec![vec![19.0, 22.0], vec![43.0, 50.0]]);

        let x = Tensor::randn(0f32, 1f32, (1024, 1024), &device)?;
        let y = Tensor::randn(0f32, 1f32, (1024, 1024), &device)?;
        let _ = x.matmul(&y)?.sum_all()?.to_scalar::<f32>()?;

        let start = Instant::now();
        let z = x.matmul(&y)?;
        let _sum = z.sum_all()?.to_scalar::<f32>()?;
        let elapsed = start.elapsed();
        println!(
            "[bim-model] 1024x1024 {:?} matmul succeeded in {:.2} ms",
            DType::F32,
            elapsed.as_secs_f64() * 1000.0
        );

        Ok(())
    }
}
