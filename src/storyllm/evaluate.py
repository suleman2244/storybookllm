"""Evaluate a StoryGPT checkpoint: perplexity + qualitative prompt benchmark.

Run:
    uv run python -m storyllm.evaluate --checkpoint checkpoints/small/best.pt
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from .data import MemmapDataset
from .generate import generate_with_trace, load_model_and_tokenizer

DEFAULT_PROMPTS = [
    "Once upon a time, a tiny kitten named Luna",
    "One sunny morning, Tom found a shiny blue box",
    "Lily wanted to bake a cake for her mom, so",
    "The little robot walked into the forest and saw",
]


@torch.no_grad()
def evaluate_checkpoint(
    checkpoint_path: str | Path,
    tokenizer_path: str | Path = "data/processed/tokenizer.json",
    data_dir: str | Path = "data/processed",
    eval_batches: int = 40,
    batch_size: int = 16,
    out_json: str | Path | None = None,
) -> dict:
    model, tokenizer, meta, device = load_model_and_tokenizer(checkpoint_path, tokenizer_path)
    data_meta = json.loads((Path(data_dir) / "meta.json").read_text(encoding="utf-8"))
    val_ds = MemmapDataset(
        Path(data_dir) / "val.bin",
        model.config.max_seq_len,
        dtype=data_meta.get("dtype", "uint16"),
    )

    losses = []
    for _ in range(eval_batches):
        x, y = val_ds.get_batch(batch_size, device)
        _, loss, _ = model(x, targets=y)
        assert loss is not None
        losses.append(loss.item())

    val_loss = sum(losses) / len(losses)
    ppl = math.exp(min(val_loss, 20.0))

    samples = []
    for prompt in DEFAULT_PROMPTS:
        gen = generate_with_trace(
            model,
            tokenizer,
            prompt=prompt,
            max_new_tokens=90,
            temperature=0.75,
            top_k=40,
            top_p=0.92,
            device=device,
        )
        samples.append({"prompt": prompt, "output": gen["full_text"]})

    report = {
        "checkpoint": str(checkpoint_path),
        "step": meta["step"],
        "params": model.num_parameters(),
        "val_loss": round(val_loss, 4),
        "perplexity": round(ppl, 2),
        "samples": samples,
    }
    if out_json:
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a StoryGPT checkpoint.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--tokenizer", type=str, default="data/processed/tokenizer.json")
    parser.add_argument("--data-dir", type=str, default="data/processed")
    parser.add_argument("--eval-batches", type=int, default=40)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    report = evaluate_checkpoint(
        args.checkpoint,
        tokenizer_path=args.tokenizer,
        data_dir=args.data_dir,
        eval_batches=args.eval_batches,
        out_json=args.out,
    )
    print(f"Checkpoint: {report['checkpoint']} (step {report['step']})")
    print(f"Params: {report['params']:,} | Val loss: {report['val_loss']} | PPL: {report['perplexity']}\n")
    for s in report["samples"]:
        print(f"Prompt: {s['prompt']}")
        print(f"  -> {s['output']}\n")


if __name__ == "__main__":
    main()
