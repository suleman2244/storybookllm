---
title: StoryLLM
emoji: 📚
colorFrom: blue
colorTo: green
sdk: gradio
app_file: app.py
pinned: false
license: mit
---

# StoryLLM — From-Scratch Mini-GPT & Apple MLX LoRA Lab

[![Live Demo](https://img.shields.io/badge/🤗%20Live%20Demo-Hugging%20Face%20Spaces-ffd21e?style=for-the-badge)](https://huggingface.co/spaces/Sulaman12/storybookllm)
[![Source Code](https://img.shields.io/badge/GitHub-storybookllm-181717?style=for-the-badge&logo=github)](https://github.com/suleman2244/storybookllm)
[![License: MIT](https://img.shields.io/badge/License-MIT-3ed6c4?style=for-the-badge)](https://opensource.org/licenses/MIT)

> **Try it live in your browser (Free ZeroGPU):** https://huggingface.co/spaces/Sulaman12/storybookllm

An end-to-end LLM engineering portfolio project running **100% locally on Apple Silicon (M4, 16 GB)**:

1. **Phase 1 — Build & Pretrain a Modern Mini-GPT from Scratch (`src/storyllm/`)**:
   - Pure-Python educational BPE tokenizer (`SimpleBPE`) + fast byte-level BPE (`StoryTokenizer`)
   - Modern decoder-only Transformer (`StoryGPT`) with **RMSNorm**, **RoPE**, **Causal Multi-Head Attention**, **SwiGLU FFN**, and tied embeddings — zero black-box `nn.Transformer`
   - PyTorch **MPS** training loop with cosine LR decay + warmup, decoupled AdamW weight decay, gradient accumulation, gradient clipping, and live JSON metrics
   - Sampling (`temperature`, `top-k`, `top-p`) + perplexity evaluation suite
2. **Phase 2 — Fine-Tune an Open Model with LoRA on Apple MLX (`phase2_mlx_lora/`)**:
   - Prepares instruction/chat JSONL data (`train.jsonl`, `valid.jsonl`, `test.jsonl`)
   - Fine-tunes `Qwen/Qwen2.5-0.5B-Instruct` (or any 4-bit MLX model) using Low-Rank Adaptation (`mlx_lm`) tuned for 16 GB unified memory
   - Side-by-side base vs. LoRA evaluation script
3. **Interactive Portfolio Web Lab (`app/`)**:
   - Local FastAPI + zero-build interactive UI featuring:
     - **Live Story Playground** with per-token probability distributions (click any generated token to inspect top candidates!)
     - **Attention Heatmap Inspector** across every Transformer layer & head
     - **Training Telemetry Dashboard** (train/val loss curves, perplexity, parameter breakdown, sample progression)
     - **Tokenizer Lab** (visualize subword tokenization & token IDs)
     - **Phase 2 MLX LoRA Overview** (pipeline status & side-by-side comparison viewer)

---

## Quick Start

```bash
# 1. Install dependencies (Python 3.12 via uv)
uv sync --python 3.12 --extra dev --extra mlx

# 2. Download & tokenize a fast TinyStories shard (40 MB train + 5 MB val)
uv run python -m storyllm.data --preset small --train-mb 40 --val-mb 5

# 3. Train StoryGPT from scratch on Apple MPS (or pick --preset nano for a 1-min smoke test)
uv run python -m storyllm.train --preset small

# 4. Evaluate perplexity & qualitative prompts
uv run python -m storyllm.evaluate --checkpoint checkpoints/small/best.pt

# 5. Launch the interactive portfolio web lab
uv run uvicorn app.server:app --reload
# Open http://localhost:8000
```

## Architecture (`StoryGPT`)

```text
Token IDs (B, T)
   │
   ▼
Token Embeddings ────────────────────────────────────┐ (weight tying)
   │                                                 │
   ▼                                                 │
┌─────────────────────────────────────────┐          │
│ TransformerBlock × N                    │          │
│  ├─ RMSNorm                             │          │
│  ├─ Causal Multi-Head Self-Attention    │          │
│  │    └─ RoPE applied to Q & K          │          │
│  ├─ Residual Add                        │          │
│  ├─ RMSNorm                             │          │
│  ├─ SwiGLU FFN: down(SiLU(gate) * up)   │          │
│  └─ Residual Add                        │          │
└─────────────────────────────────────────┘          │
   │                                                 │
   ▼                                                 │
Final RMSNorm                                        │
   │                                                 │
   ▼                                                 │
LM Head Linear Projection ◄──────────────────────────┘
   │
   ▼
Next-Token Logits (B, T, vocab_size)
```

### Presets

| Preset | Params | `d_model` | Layers | Heads | Context | Vocab | Typical M4 Runtime |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `nano` | ~1.1M | 128 | 4 | 4 | 128 | 2,048 | ~1 min (400 steps) |
| `small` | ~7.4M | 256 | 6 | 8 | 256 | 4,096 | ~5–8 min (2,000 steps) |
| `medium` | ~22M | 384 | 8 | 8 | 256 | 8,192 | ~20–30 min (4,000 steps) |

## Phase 2 — Fine-Tuning with Apple MLX LoRA

See [phase2_mlx_lora/README.md](phase2_mlx_lora/README.md) for full details:

```bash
uv run python phase2_mlx_lora/prepare_lora_data.py
uv run python phase2_mlx_lora/run_lora.py --mode train
uv run python phase2_mlx_lora/run_lora.py --mode compare
```

## Run Tests

```bash
uv run pytest
```

## Learning Companion

Read [LEARNING_GUIDE.md](LEARNING_GUIDE.md) for a concise, math-friendly walkthrough of every component implemented here — from Byte-Pair Encoding to RoPE, causal masking, SwiGLU, AdamW, perplexity, and LoRA.
