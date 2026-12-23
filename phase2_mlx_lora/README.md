# Phase 2 — Fine-Tuning an Open Model with Apple MLX LoRA

Once you understand how a Transformer works from scratch (Phase 1), **Phase 2** shows how modern AI teams adapt strong open-weights models on consumer hardware using **LoRA (Low-Rank Adaptation)** via Apple's native **MLX** framework.

## Why This Fits Apple M4 (16 GB)

- `mlx-lm` runs natively on Apple Silicon unified memory (Metal).
- A compact instruction model like `mlx-community/Qwen2.5-0.5B-Instruct-4bit` uses under **1 GB** of memory, trains in **~2–4 minutes**, and runs at blazing speed.
- You can upgrade to `mlx-community/Qwen2.5-1.5B-Instruct-4bit` or `mlx-community/Llama-3.2-1B-Instruct-4bit` just by changing `model:` in `lora_config.yaml`.

## Steps

```bash
# 1. Build clean chat-style train/valid/test JSONL files from TinyStories
uv run python phase2_mlx_lora/prepare_lora_data.py --num-train 600 --num-valid 100

# 2. Fine-tune LoRA adapters on Apple Silicon GPU
uv run python phase2_mlx_lora/run_lora.py --mode train

# 3. Compare base model vs. LoRA-tuned model side by side
#    (also saves results to artifacts/lora_comparison.json for the web UI!)
uv run python phase2_mlx_lora/run_lora.py --mode compare
```

## Customization Idea for Your Portfolio

Swap the prompt template inside `prepare_lora_data.py` to specialize the model into a **distinct persona or domain** — e.g.:
- Bedtime stories that always end with a gentle life lesson
- Coding tutor explanations
- Stories written in a specific format (title, moral, vocabulary word)

Then show the **exact before/after comparison** inside the portfolio web app!
