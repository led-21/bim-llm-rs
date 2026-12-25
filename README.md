# `bim-llm-rs`

> A domain-specific Mini LLM written from scratch in **Rust + CUDA** that generates valid `.bim` building models for **DotNetBIM** — trained on a single 6 GB laptop GPU.

[![Language: Rust](https://img.shields.io/badge/language-Rust-orange.svg)](#workspace-structure)
[![Domain: BIM / AEC](https://img.shields.io/badge/domain-BIM%20%2F%20AEC-blue.svg)](#why-a-domain-specific-mini-llm)
[![License: All Rights Reserved](https://img.shields.io/badge/license-All%20Rights%20Reserved-red.svg)](./LICENSE)

---

## Overview

`bim-llm-rs` is an authorial R&D and engineering portfolio project exploring how small, specialized autoregressive Transformers (~10M–15M parameters) can learn architectural and structural geometry **without needing general natural-language fluency**.

Instead of generating verbose raw JSON, the model operates in a compact, spatially quantized intermediate representation (**`BIM-IR v1`**) and compiles outputs deterministically into valid `.bim` project files ready to open and render in **DotNetBIM**.

> **Showcase & Portfolio Notice:** This repository is publicly visible for technical evaluation, study, and showcasing **DotNetBIM**'s AI-native `.bim` format. It is an authorial project (**All Rights Reserved**) and is not open to external pull requests.

---

## System Architecture

```mermaid
flowchart LR
    U["User Prompt (Optional)"] --> EXT["General LLM<br/>(Intent → Spec)"]
    EXT --> SPEC["Structured &lt;SPEC&gt;"]
    SPEC --> LLM["bim-llm-rs<br/>Rust + Candle (CUDA)<br/>~10M–15M Params"]
    LLM --> MASK["Grammar-Constrained<br/>Decoder"]
    MASK --> IR["BIM-IR v1<br/>(~450 tokens/floor)"]
    IR --> COMP["Deterministic Compiler<br/>& Geometric Validator"]
    COMP --> BIM[".bim Project File"]
    BIM --> ENGINE["DotNetBIM Engine<br/>(3D / Structural / Docs)"]
```

*(Optionally, `<SPEC>` can be supplied directly via CLI with zero external LLM dependency — running 100% offline).*

---

## Why a Domain-Specific Mini LLM?

Raw `.bim` files are rich engineering documents designed for full CAD/BIM engines, not token-level neural generation:

| Representation | Typical Floor Size | Issues for Small Models |
| :--- | :--- | :--- |
| **Raw `.bim` JSON** | ~200 KB–4.3 MB (100k–1M+ tokens) | Random GUIDs, redundant floats, nested boilerplate |
| **`BIM-IR v1` (this project)** | **~450 tokens** (median) | Compact, 5 cm grid-quantized, zero IDs, 100% deterministic compilation |

### Key Engineering Decisions

1. **Compact Spatial DSL (`BIM-IR v1`) & 5 cm Quantization** — Coordinates from `0.00 m` to `50.00 m` are quantized to a `5 cm` architectural grid (`1,001` numeric tokens). Every coordinate is a single token, enabling exact corner closure within a `~1,050`-token vocabulary.
2. **Zero-ID Grammar & Canonical Ordering** — Openings (`O`) automatically bind to the immediately preceding wall (`W`). Floors follow a deterministic construction sequence: `LVL` → Slabs (`SR`/`SP`) → Exterior Walls (`W EXT`) → Interior/Structural Walls (`W INT`/`W STR`) → Columns (`C`).
3. **Canonical Floor Deduplication** — Real-world multi-story BIM datasets contain heavy repetition (typical floors and project revisions). Translation- and dihedral-invariant geometric hashing removes duplicate floors (in our real dataset audit: **560 non-empty floors → 138 unique geometries**), preventing overfitting and train/val leakage.
4. **Two-Stage Training on Consumer Hardware (RTX 4050 6 GB)** — Procedural synthetic pretraining in Rust (30k–50k geometrically valid floor plans) teaches spatial laws and `<SPEC>` adherence, followed by fine-tuning on deduplicated real `.bim` floors with 8× dihedral augmentation.
5. **Grammar-Constrained Decoding** — Logit masking enforces fixed-arity command syntax and wall-bounds constraints at inference time, guaranteeing **0% syntax errors**.

---

## Example: `<SPEC>` → `BIM-IR v1`

```text
<SPEC>
WIDTH 12.00
DEPTH 10.00
HEIGHT 3.00
ROOMS 5
DOORS 5
WINS 6
COLS 9
</SPEC>
<BIM>
LVL 3.00
SR 0.00 0.00 12.00 10.00 0.15
W EXT 0.00 0.00 12.00 0.00 0.20
O DOOR 5.50 1.00 2.10 0.00
O WIN 1.50 1.80 1.20 1.00
W EXT 12.00 0.00 12.00 10.00 0.20
O WIN 4.00 1.50 1.20 1.00
W INT 6.00 0.00 6.00 6.00 0.15
O DOOR 2.50 0.80 2.10 0.00
C 0.00 0.00 0.25 0.25
C 6.00 0.00 0.25 0.25
C 12.00 0.00 0.25 0.25
</BIM>
```

See the full formal specification in [docs/dsl-spec.md](./docs/dsl-spec.md) and model design in [docs/architecture.md](./docs/architecture.md).

---

## Workspace Structure

```text
bim-llm-rs/
├── crates/
│   ├── bim-ir/          # .bim ↔ BIM-IR compiler, canonical deduplication, synthetic generator, geometric validator
│   ├── bim-tokenizer/   # Custom ~1,050-token vocabulary, 5 cm spatial quantization, constrained decoding masks
│   ├── bim-model/       # Decoder-only Transformer (RoPE, RMSNorm, SwiGLU) built on Rust + Candle (CPU/CUDA)
│   └── bim-cli/         # CLI: synth, extract, stats, train, eval, generate
├── docs/
│   ├── dsl-spec.md      # Formal BIM-IR v1 specification
│   ├── architecture.md  # Transformer & training pipeline design
│   └── assets/          # DotNetBIM 3D renders & training metrics
└── examples/            # Sample generated .bim files and corresponding specs
```

---

## Roadmap & Status

- [x] **Phase 0:** Real `.bim` dataset audit, deduplication analysis, and `BIM-IR v1` specification
- [x] **Phase 1:** Rust Cargo workspace scaffold and documentation
- [x] **Phase 2:** `bim-ir` — `.bim ↔ BIM-IR` roundtrip compiler, canonical deduplicator, geometric validator, and procedural synthetic floor generator (verified live in **DotNetBIM** with `0` preflight errors)
- [x] **Phase 3:** `bim-tokenizer` — Custom `1,098`-token spatial vocabulary, lossless `FloorIr ↔ Vec<u32>` codec, and finite-state `GrammarMask` for constrained decoding
- [x] **Phase 4:** `bim-model` — Llama-style Mini Transformer from scratch in Rust + Candle (CUDA), masked CE training loop, `.safetensors` checkpoints, and constrained generation CLI
- [x] **Phase 5:** Full-scale pretraining (20k synthetic floors on RTX 4050) + Stage 2 real-world fine-tuning, constrained vs. unconstrained ablation benchmarks, and live **DotNetBIM** validation

---

## Benchmarks *(Measured on NVIDIA RTX 4050 Laptop GPU, 6 GB VRAM)*

### Synthetic Pretraining (`small` profile — `11.47M` parameters)

| Metric | Value |
| :--- | :--- |
| Model Parameters | **11,465,088** (`11.47M`, 6 layers, 6 heads, `d_model=384`, `d_ff=1024`) |
| Context Length / Vocab | `1,024` tokens / `1,098` custom spatial tokens |
| Synthetic Dataset Generation | **20,000** unique valid floors in **1.66 s** (~12,000 floors/s in Rust) |
| Stage 1 Training Throughput | **10,897 tok/s** (4 epochs, 4,752 steps, `batch_size=16`, 29.0 min) |
| Stage 1 Validation Loss | `8.0058` → **`0.6521`** (`train_loss = 0.4544`, zero NaNs, < 3 GB VRAM) |
| Stage 2 Real Fine-Tuning (86 unique real floors, ×8 dihedral) | Real `val_loss`: `9.8713` → **`3.5521`** (~550× perplexity reduction) |

### Ablation: Grammar-Constrained Decoding (`eval`, 25 unseen validation specs)

| Mode | Compile Rate | Geometric Validity | Opening Validity | `WIDTH` MAE | `DEPTH` MAE | Exterior Closure |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Unconstrained sampling (`temp=0.2`) | `0.0%` | `0.0%` | `0.0%` | — | — | `0.0%` |
| **With `GrammarMask` (`temp=0.2`)** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`0.00 m`** | **`0.64 m`** | **`12.0%`** |

> Sample AI-generated output (verified with **0 errors** in DotNetBIM): [examples/ai_small_12x10.ir](./examples/ai_small_12x10.ir) and [examples/ai_small_12x10.bim](./examples/ai_small_12x10.bim).

---

## Quick Start *(Planned CLI Interface)*

```bash
# 1. Generate synthetic pretraining dataset
cargo run --release -p bim-cli -- synth --count 30000 --out ../data/synthetic

# 2. Extract & deduplicate local .bim projects (optional, private data stays outside the repo)
cargo run --release -p bim-cli -- extract --input /path/to/bims --out ../data/real_extracted

# 3. Train on GPU (CUDA)
cargo run --release --features cuda -p bim-cli -- train --data ../data/synthetic --out ../checkpoints

# 4. Generate a valid .bim file from a specification
cargo run --release -p bim-cli -- generate --width 12.0 --depth 10.0 --rooms 5 --out ../outputs/plan.bim
```

---

## About DotNetBIM & Author

**DotNetBIM** is a proprietary BIM engineering engine supporting architectural modeling, structural analysis, MEP, and technical documentation using a structured `.bim` project format. `bim-llm-rs` demonstrates how an open, clean intermediate representation makes DotNetBIM natively compatible with specialized generative AI models.

- **Author:** Adriano Lopes Godoy
- **LinkedIn:** [Adriano Godoy](https://www.linkedin.com/in/adriano-godoy-84246051/)

## License

Copyright © 2026 Adriano Lopes Godoy. All Rights Reserved.  
See [LICENSE](./LICENSE) for full Source-Available portfolio and evaluation terms.
