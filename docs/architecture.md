# Model & Training Architecture

## 1. Model Overview

`bim-llm-rs` implements a modern **decoder-only Transformer** (Llama-style architecture) from scratch in Rust using **Candle** (`candle-core` + `candle-nn`), supporting seamless switching between CPU and NVIDIA CUDA.

### Architectural Components
- **Token Embeddings:** Custom spatial vocabulary (`~1,050` tokens)
- **Normalization:** Pre-norm **RMSNorm**
- **Positional Encoding:** **RoPE** (Rotary Position Embeddings)
- **Attention:** Multi-Head Causal Self-Attention (with KV-Cache for fast autoregressive generation)
- **Feed-Forward:** **SwiGLU** MLP block
- **Decoding:** Temperature / Top-k / Top-p sampling with **Grammar-Constrained Logit Masking**

---

## 2. Target Configurations (6 GB VRAM Budget)

Designed specifically to train fast on a single **NVIDIA RTX 4050 Laptop GPU (6 GB VRAM)** in `BF16`/`FP16`:

| Profile | Layers | Heads | `d_model` | `d_ff` | Context | Approx. Params | Est. Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`tiny` (debug / CPU)** | 4 | 4 | 192 | 512 | 512 | ~2.0M | < 0.8 GB |
| **`small` (v1 baseline)** | 6 | 6 | 384 | 1024 | 1024 | ~11.5M | ~2.5 GB |
| **`medium` (stretch)** | 8 | 8 | 512 | 1536 | 1024 | ~26.0M | ~4.5 GB |

---

## 3. Two-Stage Training Pipeline

### Stage 1 — Procedural Synthetic Pretraining
- Generated locally in Rust by `bim-ir::synth` (`30,000–50,000` unique floor plans in seconds).
- Covers diverse residential and rectangular/L-shaped layouts with guaranteed physical validity (closed perimeters, connected rooms, exterior windows, aligned structural column grids).
- Objective: standard next-token Cross-Entropy loss computed **only on `<BIM>` tokens** (loss masked on `<SPEC>` prompt tokens).

### Stage 2 — Real-World Fine-Tuning
- Extracted from real DotNetBIM `.bim` projects (kept strictly private outside this repository).
- Filtered to single-floor building footprints (`<= 1,024` tokens, `<= 80` walls).
- **Canonical Geometric Deduplication:** eliminates typical-floor repetitions and saved project revisions before train/validation splitting (zero leakage).
- **8× Dihedral Augmentation:** applies the 8 symmetries of the square (rotations 0°/90°/180°/270° × horizontal/vertical flips) to the training split only.

---

## 4. Evaluation Metrics

Every checkpoint is evaluated not just by validation loss, but by **engineering validity**:
1. **Compile Rate:** % of outputs that parse and compile into valid `.bim` JSON (target: 100% with constrained decoding).
2. **Perimeter Closure Rate:** % of generated floors whose exterior walls form a closed polygon.
3. **Opening Validity Rate:** % of openings strictly within host wall length and height bounds without overlap.
4. **Spec Fidelity:** MAE between requested `<SPEC>` (`WIDTH`, `DEPTH`, `DOORS`, `WINS`, `COLS`) and generated geometry.
