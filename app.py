"""Hugging Face Spaces (Free Gradio / ZeroGPU) entrypoint for StoryLLM.

Runs your from-scratch StoryGPT (5.3 MB PyTorch checkpoint) LIVE inside a clean,
ChatGPT-style interface, and includes your real Apple M4 MLX LoRA before/after
comparisons plus training metrics in a neat "What I Learned" tab.

For the full local FastAPI + live Apple MLX experience on Mac, run:
    uv run uvicorn app.server:app --port 8000
"""

from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path
from typing import List

import gradio as gr
import torch

ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from storyllm.config import ModelConfig  # noqa: E402
from storyllm.generate import generate_with_trace  # noqa: E402
from storyllm.model import StoryGPT  # noqa: E402
from storyllm.tokenizer import StoryTokenizer  # noqa: E402

try:
    import spaces  # type: ignore

    gpu_decorator = spaces.GPU
except Exception:
    def gpu_decorator(fn):
        return fn

DEPLOY_DIR = ROOT / "deploy"
ARTIFACTS_DIR = ROOT / "artifacts"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load slim StoryGPT weights once on startup (auto-fetch from GitHub if omitted for HF git push)
_ckpt_path = DEPLOY_DIR / "storygpt_nano.pt"
_tok_path = DEPLOY_DIR / "tokenizer.json"
_metrics_path = DEPLOY_DIR / "metrics.json"
_lora_comp_path = ARTIFACTS_DIR / "lora_comparison.json"
_agent_demo_path = ARTIFACTS_DIR / "agent_demo.json"

WEIGHTS_URL = (
    "https://raw.githubusercontent.com/suleman2244/storybookllm/main/deploy/storygpt_nano.pt"
)
if not _ckpt_path.exists():
    _ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(WEIGHTS_URL, _ckpt_path)

_ckpt = torch.load(_ckpt_path, map_location="cpu", weights_only=False)
MODEL = StoryGPT(ModelConfig.from_dict(_ckpt["model_config"])).to(DEVICE)
MODEL.load_state_dict(_ckpt["model_state"])
MODEL.eval()
TOKENIZER = StoryTokenizer.load(_tok_path)

METRICS = json.loads(_metrics_path.read_text(encoding="utf-8")) if _metrics_path.exists() else {}
LORA_COMP = (
    json.loads(_lora_comp_path.read_text(encoding="utf-8")) if _lora_comp_path.exists() else {}
)
AGENT_DEMO = (
    json.loads(_agent_demo_path.read_text(encoding="utf-8")) if _agent_demo_path.exists() else {}
)


def _match_lora_sample(prompt: str) -> dict | None:
    items = LORA_COMP.get("comparisons") or []
    if not items:
        return None
    low = prompt.lower()
    for item in items:
        for kw in ("fox", "maya", "rainy", "leo", "cookie"):
            if kw in low and kw in item["prompt"].lower():
                return item
    return items[0]


@gpu_decorator
def _run_storygpt(prompt: str, temperature: float, max_tokens: int) -> str:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    MODEL.to(dev)
    res = generate_with_trace(
        MODEL,
        TOKENIZER,
        prompt=prompt.strip(),
        max_new_tokens=int(max_tokens),
        temperature=float(temperature),
        top_k=40,
        top_p=0.92,
        device=dev,
    )
    return res["full_text"]


def respond(message: str, history: List, mode: str, temperature: float) -> str:
    prompt = (message or "").strip()
    if not prompt:
        return "Write the beginning of a story to get started!"

    if mode == "From Scratch (StoryGPT — Live)":
        return _run_storygpt(prompt, temperature=temperature, max_tokens=110)

    sample = _match_lora_sample(prompt)
    if not sample:
        return "No saved Apple M4 MLX LoRA comparison found."

    if mode == "My Fine-Tuned LoRA (M4 Snapshot)":
        return (
            f"*(Recorded on Apple M4 MLX · prompt: {sample['prompt']})*\n\n"
            f"{sample['lora_output']}"
        )

    return (
        f"*(Recorded on Apple M4 MLX · prompt: {sample['prompt']})*\n\n"
        f"**Base Qwen2.5-0.5B-Instruct (untuned):**\n{sample['base_output']}\n\n"
        f"---\n\n"
        f"**My Fine-Tuned LoRA (0.445% trainable weights):**\n{sample['lora_output']}"
    )


def build_summary_markdown() -> str:
    best_val = METRICS.get("best_val_loss", "3.44")
    best_ppl = METRICS.get("best_perplexity", "31.23")
    params = METRICS.get("param_breakdown", {}).get("total", 1_328_256)
    elapsed = METRICS.get("elapsed_seconds", "25")
    history = METRICS.get("history") or []
    samples = (METRICS.get("samples") or [])[-4:]

    rows = "\n".join(
        f"| {h['step']} | {h['train_loss']} | {h['val_loss']} | {h['val_ppl']} |"
        for h in history
    )
    sample_md = "\n\n".join(f"**Step {s['step']}:** {s['text']}" for s in samples)

    return f"""### Phase 1 — From-Scratch Mini-GPT (`StoryGPT`)
- **Architecture:** Decoder-only Transformer written from zero in PyTorch (**RMSNorm**, **RoPE**, **Causal Multi-Head Attention**, **SwiGLU FFN**, tied embeddings)
- **Parameters:** `{params:,}` ({params / 1e6:.2f}M) · **Dataset:** TinyStoriesV2-GPT4 (`5.23M` train tokens, custom `4,096` byte-level BPE vocab)
- **Training Result (Apple M4 MPS, {elapsed}s):** val loss `8.32 → {best_val}` · perplexity `4123 → {best_ppl}`

| Step | Train Loss | Val Loss | Perplexity |
| ---: | ---: | ---: | ---: |
{rows}

#### Sample Progression
{sample_md}

---

### Phase 2 — Fine-Tuning with Apple MLX LoRA
- **Base model:** `mlx-community/Qwen2.5-0.5B-Instruct-4bit` (`494.03M` params)
- **Trainable LoRA weights:** **`0.445%` (`2.20M / 494.03M`)** — rank `r=8`, `12` layers, `120` iters
- **Validation loss:** **`2.795 → 0.954`** (iter 80)
- **What changed:** Base Qwen writes unstructured stories; after LoRA fine-tuning, it consistently responds with `Title: ...`, a concise story, and a closing `Moral: ...`.

Source code & full local FastAPI + live MLX app: **https://github.com/suleman2244/storybookllm**
"""


def build_agent_markdown() -> str:
    if not AGENT_DEMO:
        return "No recorded Coding Agent demo found yet."

    steps = AGENT_DEMO.get("steps") or []
    files = AGENT_DEMO.get("files") or []
    passed = "✅ PASSED" if AGENT_DEMO.get("tests_passed") else "⚠️ Check Steps"
    elapsed = AGENT_DEMO.get("elapsed", "—")

    step_lines = []
    for s in steps:
        icon = "✓" if s.get("ok") else "✗"
        obs = s.get("observation") or {}
        detail = obs.get("output") or obs.get("error") or (f"wrote {obs.get('path')}" if obs.get("path") else "")
        block = f"- **[{s['step']}] `{s['tool']}` {icon}** — {s.get('thought', '')}"
        if detail:
            block += f"\n  ```\n  {detail[:500]}\n  ```"
        step_lines.append(block)

    file_blocks = []
    for f in files:
        file_blocks.append(f"#### `{f['path']}`\n```python\n{f['content'].strip()}\n```")

    return f"""### Phase 3 — Sandboxed Autonomous Coding Agent (`Qwen2.5-Coder-3B`)
> Runs **100% locally on Apple M4 MLX** (`uv run uvicorn web.server:app --port 8000`).
> Below is a **real recorded autonomous run** with XML tool calling, sandbox path-traversal protection, and a `finish` guardrail requiring passing `pytest`.

- **Task:** {AGENT_DEMO.get('task', '')}
- **Result:** **{passed}** · **{len(steps)} steps** · **{elapsed}s**
- **Summary:** {AGENT_DEMO.get('summary', '')}

#### Agent Step Trace
{chr(10).join(step_lines)}

#### Generated Sandbox Files
{chr(10).join(file_blocks)}
"""


def build_lora_markdown() -> str:
    items = LORA_COMP.get("comparisons") or []
    parts = []
    for i, c in enumerate(items, 1):
        parts.append(
            f"### Example {i}\n"
            f"**Prompt:** `{c['prompt']}`\n\n"
            f"**Base Qwen2.5-0.5B (Untuned):**\n> {c['base_output'].replace(chr(10), chr(10) + '> ')}\n\n"
            f"**My Fine-Tuned LoRA (`0.445%` trainable):**\n> {c['lora_output'].replace(chr(10), chr(10) + '> ')}\n"
        )
    return "\n---\n\n".join(parts) or "No comparison data available."


with gr.Blocks(title="StoryLLM — Chat & Portfolio Lab") as demo:
    gr.Markdown(
        "# StoryLLM — 3-Phase AI Engineering Portfolio\n"
        "Chat live with a **mini-GPT trained from scratch** (`1.33M` params, PyTorch), "
        "explore **Apple MLX LoRA fine-tuning** (`Qwen2.5-0.5B`), and inspect the "
        "**Phase 3 Sandboxed Coding Agent** (`Qwen2.5-Coder-3B` + `pytest`)."
    )

    with gr.Tabs():
        with gr.Tab("Chat"):
            mode = gr.Radio(
                choices=[
                    "From Scratch (StoryGPT — Live)",
                    "Compare: Base vs. My LoRA (M4 Snapshot)",
                    "My Fine-Tuned LoRA (M4 Snapshot)",
                ],
                value="From Scratch (StoryGPT — Live)",
                label="Model Mode",
            )
            temperature = gr.Slider(
                minimum=0.0,
                maximum=1.4,
                value=0.75,
                step=0.05,
                label="Temperature",
            )
            gr.ChatInterface(
                fn=respond,
                additional_inputs=[mode, temperature],
                examples=[
                    ["Once upon a time, a tiny kitten named Luna"],
                    ["One sunny morning, Tom found a shiny blue box"],
                    ["The little robot walked into the forest and saw"],
                    ['Write a short bedtime story that begins with: "Once upon a time, a tiny fox..."'],
                ],
            )

        with gr.Tab("Coding Agent (Phase 3)"):
            gr.Markdown(build_agent_markdown())

        with gr.Tab("What I Learned"):
            gr.Markdown(build_summary_markdown())

        with gr.Tab("LoRA Before vs After"):
            gr.Markdown(build_lora_markdown())


if __name__ == "__main__":
    demo.launch()
