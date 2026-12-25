//! Llama-style decoder-only Transformer implemented from scratch on Candle.
//!
//! Architecture:
//! - Token Embedding (`vocab_size × d_model`)
//! - `N` Transformer blocks, each with:
//!   - Pre-norm [`RmsNorm`] + Multi-Head Causal Self-Attention with **RoPE**
//!   - Pre-norm [`RmsNorm`] + **SwiGLU** Feed-Forward Network
//! - Final [`RmsNorm`] + linear LM head (`d_model × vocab_size`)

use anyhow::{ensure, Result};
use candle_core::{DType, Device, IndexOp, Tensor, D};
use candle_nn::{embedding, linear_no_bias, ops, Embedding, Init, Linear, Module, VarBuilder, VarMap};

use crate::ModelConfig;

/// Differentiable Root Mean Square Layer Normalization (Llama-style pre-norm).
pub struct RmsNorm {
    weight: Tensor,
    eps: f64,
}

impl RmsNorm {
    pub fn new(dim: usize, eps: f64, vb: VarBuilder) -> Result<Self> {
        let weight = vb.get_with_hints(dim, "weight", Init::Const(1.0))?;
        Ok(Self { weight, eps })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mean_sq = x.sqr()?.mean_keepdim(D::Minus1)?;
        let inv_rms = (mean_sq + self.eps)?.sqrt()?;
        let normed = x.broadcast_div(&inv_rms)?;
        Ok(normed.broadcast_mul(&self.weight)?)
    }
}

/// Precomputed Rotary Position Embedding (RoPE) cosine and sine tables.
pub struct RotaryCache {
    cos: Tensor, // (max_seq_len, head_dim / 2)
    sin: Tensor, // (max_seq_len, head_dim / 2)
}

impl RotaryCache {
    pub fn new(head_dim: usize, max_seq_len: usize, theta: f32, device: &Device) -> Result<Self> {
        ensure!(head_dim % 2 == 0, "head_dim must be even for RoPE");
        let half = head_dim / 2;
        let inv_freq: Vec<f32> = (0..half)
            .map(|i| 1.0f32 / theta.powf((2 * i) as f32 / head_dim as f32))
            .collect();

        let mut cos_data = Vec::with_capacity(max_seq_len * half);
        let mut sin_data = Vec::with_capacity(max_seq_len * half);
        for pos in 0..max_seq_len {
            let p = pos as f32;
            for &freq in &inv_freq {
                let angle = p * freq;
                cos_data.push(angle.cos());
                sin_data.push(angle.sin());
            }
        }

        let cos = Tensor::from_vec(cos_data, (max_seq_len, half), device)?;
        let sin = Tensor::from_vec(sin_data, (max_seq_len, half), device)?;
        Ok(Self { cos, sin })
    }

    /// Applies rotary embeddings to `x` of shape `(B, H, T, head_dim)`.
    pub fn apply(&self, x: &Tensor) -> Result<Tensor> {
        let (_b, _h, seq_len, head_dim) = x.dims4()?;
        let half = head_dim / 2;

        // Slice (T, half) and reshape to (1, 1, T, half) for broadcasting over (B, H)
        let cos = self.cos.i(..seq_len)?.reshape((1, 1, seq_len, half))?;
        let sin = self.sin.i(..seq_len)?.reshape((1, 1, seq_len, half))?;

        let x1 = x.narrow(D::Minus1, 0, half)?;
        let x2 = x.narrow(D::Minus1, half, half)?;

        let r1 = (x1.broadcast_mul(&cos)? - x2.broadcast_mul(&sin)?)?;
        let r2 = (x1.broadcast_mul(&sin)? + x2.broadcast_mul(&cos)?)?;
        Ok(Tensor::cat(&[&r1, &r2], D::Minus1)?)
    }
}

/// Multi-Head Causal Self-Attention with RoPE.
pub struct CausalSelfAttention {
    wq: Linear,
    wk: Linear,
    wv: Linear,
    wo: Linear,
    n_heads: usize,
    head_dim: usize,
    scale: f64,
}

impl CausalSelfAttention {
    pub fn new(cfg: &ModelConfig, vb: VarBuilder) -> Result<Self> {
        ensure!(
            cfg.d_model % cfg.n_heads == 0,
            "d_model ({}) must be divisible by n_heads ({})",
            cfg.d_model,
            cfg.n_heads
        );
        let head_dim = cfg.d_model / cfg.n_heads;
        let wq = linear_no_bias(cfg.d_model, cfg.d_model, vb.pp("wq"))?;
        let wk = linear_no_bias(cfg.d_model, cfg.d_model, vb.pp("wk"))?;
        let wv = linear_no_bias(cfg.d_model, cfg.d_model, vb.pp("wv"))?;
        let wo = linear_no_bias(cfg.d_model, cfg.d_model, vb.pp("wo"))?;
        Ok(Self {
            wq,
            wk,
            wv,
            wo,
            n_heads: cfg.n_heads,
            head_dim,
            scale: 1.0 / (head_dim as f64).sqrt(),
        })
    }

    pub fn forward(&self, x: &Tensor, rope: &RotaryCache, causal_mask: &Tensor) -> Result<Tensor> {
        let (b, t, c) = x.dims3()?;

        let q = self
            .wq
            .forward(x)?
            .reshape((b, t, self.n_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let k = self
            .wk
            .forward(x)?
            .reshape((b, t, self.n_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let v = self
            .wv
            .forward(x)?
            .reshape((b, t, self.n_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        let q = rope.apply(&q)?;
        let k = rope.apply(&k)?;

        // Scaled dot-product attention: (B, H, T, Dh) @ (B, H, Dh, T) -> (B, H, T, T)
        let att = (q.matmul(&k.transpose(2, 3)?.contiguous()?)? * self.scale)?;
        let att = att.broadcast_add(causal_mask)?;
        let att = ops::softmax_last_dim(&att)?;

        // Weighted sum of values -> (B, H, T, Dh) -> (B, T, C)
        let y = att
            .matmul(&v)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, t, c))?;

        Ok(self.wo.forward(&y)?)
    }
}

/// SwiGLU Feed-Forward Network (`w_down(silu(w_gate(x)) * w_up(x))`).
pub struct SwiGluMlp {
    w_gate: Linear,
    w_up: Linear,
    w_down: Linear,
}

impl SwiGluMlp {
    pub fn new(cfg: &ModelConfig, vb: VarBuilder) -> Result<Self> {
        let w_gate = linear_no_bias(cfg.d_model, cfg.d_ff, vb.pp("w_gate"))?;
        let w_up = linear_no_bias(cfg.d_model, cfg.d_ff, vb.pp("w_up"))?;
        let w_down = linear_no_bias(cfg.d_ff, cfg.d_model, vb.pp("w_down"))?;
        Ok(Self {
            w_gate,
            w_up,
            w_down,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let gate = ops::silu(&self.w_gate.forward(x)?)?;
        let up = self.w_up.forward(x)?;
        Ok(self.w_down.forward(&(gate * up)?)?)
    }
}

/// Single pre-norm Transformer decoder block.
pub struct TransformerBlock {
    norm_attn: RmsNorm,
    attn: CausalSelfAttention,
    norm_mlp: RmsNorm,
    mlp: SwiGluMlp,
}

impl TransformerBlock {
    pub fn new(cfg: &ModelConfig, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            norm_attn: RmsNorm::new(cfg.d_model, 1e-6, vb.pp("norm_attn"))?,
            attn: CausalSelfAttention::new(cfg, vb.pp("attn"))?,
            norm_mlp: RmsNorm::new(cfg.d_model, 1e-6, vb.pp("norm_mlp"))?,
            mlp: SwiGluMlp::new(cfg, vb.pp("mlp"))?,
        })
    }

    pub fn forward(&self, x: &Tensor, rope: &RotaryCache, causal_mask: &Tensor) -> Result<Tensor> {
        let h = self.attn.forward(&self.norm_attn.forward(x)?, rope, causal_mask)?;
        let x = (x + h)?;
        let h = self.mlp.forward(&self.norm_mlp.forward(&x)?)?;
        Ok((x + h)?)
    }
}

/// Complete `bim-llm-rs` Decoder-Only Mini Transformer.
pub struct BimTransformer {
    pub config: ModelConfig,
    tok_emb: Embedding,
    blocks: Vec<TransformerBlock>,
    norm_f: RmsNorm,
    lm_head: Linear,
    rope: RotaryCache,
    causal_mask_full: Tensor, // (1, 1, max_seq_len, max_seq_len)
}

impl BimTransformer {
    pub fn new(config: ModelConfig, vb: VarBuilder) -> Result<Self> {
        let device = vb.device();
        let head_dim = config.d_model / config.n_heads;

        let tok_emb = embedding(config.vocab_size, config.d_model, vb.pp("tok_emb"))?;
        let mut blocks = Vec::with_capacity(config.n_layers);
        for i in 0..config.n_layers {
            blocks.push(TransformerBlock::new(&config, vb.pp(format!("blocks.{i}")))?);
        }
        let norm_f = RmsNorm::new(config.d_model, 1e-6, vb.pp("norm_f"))?;
        let lm_head = linear_no_bias(config.d_model, config.vocab_size, vb.pp("lm_head"))?;
        let rope = RotaryCache::new(head_dim, config.max_seq_len, config.rope_theta, device)?;
        let causal_mask_full = build_causal_mask(config.max_seq_len, device)?;

        Ok(Self {
            config,
            tok_emb,
            blocks,
            norm_f,
            lm_head,
            rope,
            causal_mask_full,
        })
    }

    /// Forward pass taking token IDs `(B, T)` (`u32`) and returning logits `(B, T, vocab_size)`.
    pub fn forward(&self, input_ids: &Tensor) -> Result<Tensor> {
        let (_b, seq_len) = input_ids.dims2()?;
        ensure!(
            seq_len <= self.config.max_seq_len,
            "sequence length {seq_len} exceeds max_seq_len {}",
            self.config.max_seq_len
        );

        let causal_mask = self
            .causal_mask_full
            .i((.., .., ..seq_len, ..seq_len))?;

        let mut x = self.tok_emb.forward(input_ids)?;
        for block in &self.blocks {
            x = block.forward(&x, &self.rope, &causal_mask)?;
        }
        let x = self.norm_f.forward(&x)?;
        Ok(self.lm_head.forward(&x)?)
    }
}

/// Counts total trainable scalar parameters stored in a [`VarMap`].
pub fn count_parameters(varmap: &VarMap) -> usize {
    varmap
        .all_vars()
        .iter()
        .map(|v| v.elem_count())
        .sum()
}

/// Builds an additive upper-triangular causal attention mask `(1, 1, T, T)` where
/// future positions (`j > i`) have `-1e9` and allowed positions (`j <= i`) have `0.0`.
fn build_causal_mask(max_seq_len: usize, device: &Device) -> Result<Tensor> {
    let mut data = vec![0.0f32; max_seq_len * max_seq_len];
    for i in 0..max_seq_len {
        for j in (i + 1)..max_seq_len {
            data[i * max_seq_len + j] = -1e9;
        }
    }
    Ok(Tensor::from_vec(
        data,
        (1, 1, max_seq_len, max_seq_len),
        device,
    )?
    .to_dtype(DType::F32)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::best_device;

    #[test]
    fn transformer_forward_shape_and_param_count() -> Result<()> {
        let device = best_device()?;
        let cfg = ModelConfig::tiny();
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
        let model = BimTransformer::new(cfg.clone(), vb)?;

        let params = count_parameters(&varmap);
        println!("[bim-model] tiny profile parameters: {params}");
        assert!(params > 1_500_000 && params < 3_000_000);

        let input = Tensor::from_slice(&[1u32, 3, 7, 100, 5, 14, 92, 6], (2, 4), &device)?;
        let logits = model.forward(&input)?;
        assert_eq!(logits.dims3()?, (2, 4, cfg.vocab_size));
        Ok(())
    }
}
