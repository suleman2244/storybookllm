"""CLI wrapper to run Phase 2 MLX LoRA training and side-by-side comparison.

Usage:
    uv run python phase2_mlx_lora/run_lora.py --mode train
    uv run python phase2_mlx_lora/run_lora.py --mode compare
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import yaml

TEST_PROMPTS = [
    'Write a short bedtime story that begins with: "Once upon a time, a tiny fox..."',
    'Write a short bedtime story that begins with: "One rainy afternoon, Maya discovered a talking..."',
    'Write a short bedtime story that begins with: "Leo wanted to share his last cookie..."',
]


def load_config(config_path: Path) -> dict:
    return yaml.safe_load(config_path.read_text(encoding="utf-8"))


def run_train(config_path: Path) -> None:
    cmd = [sys.executable, "-m", "mlx_lm", "lora", "--config", str(config_path)]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)


def run_compare(config_path: Path, out_json: Path, max_tokens: int = 200) -> None:
    from mlx_lm import generate, load

    cfg = load_config(config_path)
    model_id = cfg["model"]
    adapter_path = Path(cfg["adapter_path"])
    if not adapter_path.exists():
        raise FileNotFoundError(
            f"Adapter not found at {adapter_path}. Run `--mode train` first."
        )

    print(f"Loading base model: {model_id}")
    base_model, tokenizer = load(model_id)

    base_outputs = []
    for prompt in TEST_PROMPTS:
        messages = [{"role": "user", "content": prompt}]
        formatted = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        reply = generate(base_model, tokenizer, prompt=formatted, max_tokens=max_tokens)
        base_outputs.append(reply.strip())

    print(f"Loading LoRA-tuned model with adapter: {adapter_path}")
    tuned_model, tuned_tok = load(model_id, adapter_path=str(adapter_path))

    comparisons = []
    for prompt, base_reply in zip(TEST_PROMPTS, base_outputs):
        messages = [
            {
                "role": "system",
                "content": (
                    "You are StorySpark, a warm children's storyteller. Always respond with a short, "
                    "imaginative story featuring a clear title line ('Title: ...') and a gentle closing "
                    "line starting with 'Moral: '."
                ),
            },
            {"role": "user", "content": prompt},
        ]
        formatted = tuned_tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        tuned_reply = generate(tuned_model, tuned_tok, prompt=formatted, max_tokens=max_tokens)
        comparisons.append(
            {
                "prompt": prompt,
                "base_output": base_reply,
                "lora_output": tuned_reply.strip(),
            }
        )

    payload = {
        "model": model_id,
        "adapter_path": str(adapter_path),
        "lora_rank": cfg.get("lora_parameters", {}).get("rank"),
        "num_layers": cfg.get("num_layers"),
        "iters": cfg.get("iters"),
        "comparisons": comparisons,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved comparison to {out_json}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MLX LoRA fine-tuning or comparison.")
    parser.add_argument("--mode", choices=["train", "compare"], required=True)
    parser.add_argument(
        "--config", type=Path, default=Path("phase2_mlx_lora/lora_config.yaml")
    )
    parser.add_argument(
        "--out", type=Path, default=Path("artifacts/lora_comparison.json")
    )
    parser.add_argument("--max-tokens", type=int, default=200)
    args = parser.parse_args()

    if args.mode == "train":
        run_train(args.config)
    else:
        run_compare(args.config, args.out, max_tokens=args.max_tokens)


if __name__ == "__main__":
    main()
