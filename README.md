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

# StoryLLM — From-Scratch Mini-GPT, Apple MLX LoRA & Sandboxed Coding Agent

[![Live Demo](https://img.shields.io/badge/🤗%20Live%20Demo-Hugging%20Face%20Spaces-ffd21e?style=for-the-badge)](https://huggingface.co/spaces/Sulaman12/storybookllm)
[![Source Code](https://img.shields.io/badge/GitHub-storybookllm-181717?style=for-the-badge&logo=github)](https://github.com/suleman2244/storybookllm)
[![License: MIT](https://img.shields.io/badge/License-MIT-3ed6c4?style=for-the-badge)](https://opensource.org/licenses/MIT)

> **Try it live in your browser (Free ZeroGPU):** https://huggingface.co/spaces/Sulaman12/storybookllm

I believe **open-source LLMs are the future** — not just consuming black-box APIs, but actually understanding, training, fine-tuning, and deploying AI locally on our own hardware.

**StoryLLM** is a 3-phase, end-to-end LLM engineering project built **100% locally on an Apple M4 (16 GB unified memory)**:

1. **Phase 1 — Build & Pretrain a Modern Mini-GPT from Scratch (`src/storyllm/`)**
   - Pure-Python educational BPE tokenizer (`SimpleBPE`) + fast byte-level BPE (`StoryTokenizer`, vocab `4,096`)
   - Decoder-only Transformer (`StoryGPT`) written from zero in PyTorch with **RMSNorm**, **RoPE**, **Causal Multi-Head Self-Attention** (with attention-weight extraction for visualization), **SwiGLU FFN**, and tied embeddings — zero black-box `nn.Transformer`
   - PyTorch **MPS** training loop with cosine LR warmup/decay, decoupled AdamW weight decay, gradient accumulation, gradient clipping, and live JSON telemetry
2. **Phase 2 — Fine-Tune an Open-Weights LLM with Apple MLX LoRA (`phase2_mlx_lora/`)**
   - Prepares chat-formatted JSONL datasets (`train.jsonl`, `valid.jsonl`, `test.jsonl`)
   - Fine-tunes `mlx-community/Qwen2.5-0.5B-Instruct-4bit` locally on Apple Silicon unified memory using Low-Rank Adaptation (`mlx_lm`)
   - Trains only **`0.445%`** of the model's parameters (`2.20M / 494.03M`) to learn structured storytelling (`Title:` → concise story → `Moral:`)
   - Side-by-side Base vs. LoRA evaluation saved to `artifacts/lora_comparison.json`
3. **Phase 3 — Sandboxed Autonomous Coding Agent (`phase3_coding_agent/`)**
   - ReAct / tool-use coding agent powered locally by `mlx-community/Qwen2.5-Coder-3B-Instruct-4bit` (Apple MLX)
   - Path-traversal-guarded `SandboxToolkit` (`write_file`, `read_file`, `run_python`, `run_pytest`, `list_files`) with subprocess timeouts and `-B` (no stale `.pyc` bytecode during rapid edit-and-retest loops)
   - XML tag tool-calling protocol (`<thought>`, `<tool>`, `<path>`, `<content>`) so multi-line Python code requires zero fragile JSON escaping
   - Enforces a `finish` guardrail that prevents stopping until `run_pytest` actually passes
4. **Two Interfaces — Local FastAPI Chat UI (`web/`) + Cloud Gradio Space (`app.py`)**
   - **Local (`web/`):** Simple ChatGPT-style UI switching between **`Coding Agent`**, **`My Fine-Tuned`**, **`Base Qwen`**, **`From Scratch`**, and **`Compare`**, plus a slide-over **`What I Learned`** drawer (loss curve, attention heatmap, tokenizer lab).
   - **Cloud (`app.py`):** Public Hugging Face Space running live `StoryGPT` inference on ZeroGPU Free alongside recorded M4 runs for Phase 2 LoRA and Phase 3 Coding Agent.

---

## Verified Results (Apple M4, 16 GB)

### Phase 1 — Pretraining `StoryGPT` from Scratch

| Metric | Value |
| --- | --- |
| Preset | `nano` (`d_model=128`, `4` layers, `4` heads, `ctx=128`, `vocab=4,096`) |
| Parameters | `1,328,256` (`1.33M`, tied embeddings) |
| Dataset | TinyStoriesV2-GPT4 (`5.23M` train tokens / `784K` val tokens) |
| Throughput | `~92,000 tokens/sec` on Apple M4 (`mps`) |
| Training time | `25.0s` (`400` steps) |
| Validation loss | `8.3244` (random guessing $\approx \ln 4096$) → **`3.4413`** |
| Perplexity | `4123.12` → **`31.23`** |

### Phase 2 — Apple MLX LoRA Fine-Tuning

| Metric | Value |
| --- | --- |
| Base model | `mlx-community/Qwen2.5-0.5B-Instruct-4bit` (`494.03M` params) |
| Trainable weights | **`0.445%`** (`2.20M / 494.03M`, rank `r=8`, `12` layers) |
| Iterations | `120` (`batch_size=4`, `lr=1.5e-4`, AdamW) |
| Validation loss | `2.795` → **`0.954`** (iter 80) |
| Learned behavior | Consistently outputs **`Title: ...` → concise story → `Moral: ...`** |

### Phase 3 — Autonomous Coding Agent (`is_balanced(s)` + `pytest`)

| Step | Tool | Status | What Happened |
| ---: | --- | :---: | --- |
| 1 | `write_file` | ✓ | Wrote `solution.py` (`is_balanced(s)`) |
| 2 | `run_pytest` | ✗ | Ran pytest before test file existed |
| 3 | `read_file` | ✗ | Checked missing test file |
| 4 | `write_file` | ✓ | Created `test_is_balanced.py` |
| 5 | `run_pytest` | ✓ | Tests passed (`0.00s`) |
| 6 | `finish` | ✓ | Verified completion (`31.23s` total) |

---

## Architecture

### Phase 1: `StoryGPT` (Decoder-Only Transformer)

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

### Phase 3: Sandboxed ReAct Coding Agent

```text
User Coding Task
   │
   ▼
┌─────────────────────────────────────────────┐
│ Agent Loop (max_steps = 8)                  │
│  1. Qwen2.5-Coder-3B emits XML tool call    │
│  2. SandboxToolkit executes safely          │
│     (path-guarded + subprocess timeout)     │
│  3. Real stdout / traceback fed back        │
│  4. finish() blocked until pytest passes    │
└─────────────────────────────────────────────┘
   │
   ▼
Summary + Step Trace + Generated Files
```

---

## Quick Start (Local Apple Silicon)

```bash
# 1. Install dependencies (Python 3.12 via uv)
uv sync --python 3.12 --extra dev --extra mlx

# 2. Launch the full local chat UI (StoryGPT + Live LoRA + Coding Agent)
uv run uvicorn web.server:app --port 8000
# Open http://127.0.0.1:8000
```

### Reproduce Each Phase from Scratch

```bash
# Phase 1: Download TinyStories shard, train tokenizer & StoryGPT
uv run python -m storyllm.data --preset small --train-mb 20 --val-mb 3
uv run python -m storyllm.train --preset nano
uv run python -m storyllm.evaluate --checkpoint checkpoints/nano/best.pt

# Phase 2: Prepare JSONL data, LoRA fine-tune & compare
uv run python phase2_mlx_lora/prepare_lora_data.py
uv run python phase2_mlx_lora/run_lora.py --mode train
uv run python phase2_mlx_lora/run_lora.py --mode compare

# Phase 3: Run the autonomous coding agent via CLI
uv run python -m phase3_coding_agent.agent \
  --task "Implement an LRUCache class with pytest tests and verify they pass."

# Run unit tests (12/12 passing)
uv run pytest -v
```

---

## Project Structure

```text
storybookllm/
├── src/storyllm/            # Phase 1: From-scratch GPT, tokenizer, data, train, eval
├── phase2_mlx_lora/         # Phase 2: Apple MLX LoRA fine-tuning pipeline
├── phase3_coding_agent/     # Phase 3: Sandboxed ReAct coding agent & toolkit
├── web/                     # Local FastAPI server + simple ChatGPT-style UI
├── app.py                   # Hugging Face Spaces (Gradio ZeroGPU) entrypoint
├── deploy/                  # Slim weights-only checkpoint (5.3 MB), tokenizer, metrics
├── artifacts/               # Saved eval, LoRA comparison, and coding agent traces
├── tests/                   # Unit tests for Transformer, BPE, sandbox, and agent loop
├── LEARNING_GUIDE.md        # Math-friendly walkthrough of every component
└── DEPLOY.md                # Free deployment guide (GitHub + Hugging Face Spaces)
```

---

## Learn More

- Read [LEARNING_GUIDE.md](LEARNING_GUIDE.md) for a step-by-step explanation of BPE, RMSNorm, RoPE, causal attention, SwiGLU, AdamW, perplexity, and LoRA.
- Read [DEPLOY.md](DEPLOY.md) for how this repo deploys cleanly to GitHub and Hugging Face Spaces.

## License

MIT License — feel free to fork, learn, and build on it.
