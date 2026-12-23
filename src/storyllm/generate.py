"""Autoregressive text generation + probability & attention inspection utilities.

Run from CLI:
    uv run python -m storyllm.generate --checkpoint checkpoints/small/best.pt \
        --prompt "Once upon a time, a tiny robot"
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from .config import ModelConfig
from .model import StoryGPT
from .tokenizer import StoryTokenizer
from .train import select_device


def load_model_and_tokenizer(
    checkpoint_path: str | Path,
    tokenizer_path: str | Path = "data/processed/tokenizer.json",
    device: Optional[torch.device] = None,
) -> Tuple[StoryGPT, StoryTokenizer, dict, torch.device]:
    dev = device or select_device("auto")
    ckpt = torch.load(checkpoint_path, map_location=dev, weights_only=False)
    model_cfg = ModelConfig.from_dict(ckpt["model_config"])
    model = StoryGPT(model_cfg).to(dev)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    tokenizer = StoryTokenizer.load(tokenizer_path)
    meta = {
        "step": ckpt.get("step", 0),
        "val_loss": ckpt.get("val_loss"),
        "model_config": model_cfg.to_dict(),
        "param_breakdown": model.parameter_breakdown(),
    }
    return model, tokenizer, meta, dev


def filter_top_k_top_p(
    logits: torch.Tensor, top_k: int = 40, top_p: float = 0.92
) -> torch.Tensor:
    """Apply top-k and nucleus (top-p) filtering to next-token logits."""
    filtered = logits.clone()
    if top_k > 0:
        top_k = min(top_k, filtered.size(-1))
        threshold = torch.topk(filtered, top_k).values[..., -1, None]
        filtered[filtered < threshold] = float("-inf")

    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(filtered, descending=True)
        sorted_probs = F.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

        sorted_remove = cumulative_probs > top_p
        # Shift right so the first token crossing top_p is always kept
        sorted_remove[..., 1:] = sorted_remove[..., :-1].clone()
        sorted_remove[..., 0] = False

        remove_mask = sorted_remove.scatter(dim=-1, index=sorted_indices, src=sorted_remove)
        filtered[remove_mask] = float("-inf")

    return filtered


@torch.no_grad()
def generate_with_trace(
    model: StoryGPT,
    tokenizer: StoryTokenizer,
    prompt: str,
    max_new_tokens: int = 120,
    temperature: float = 0.8,
    top_k: int = 40,
    top_p: float = 0.92,
    inspect_top_n: int = 6,
    device: Optional[torch.device] = None,
) -> dict:
    """Generate tokens while recording top-N next-token probability candidates per step."""
    model.eval()
    dev = device or next(model.parameters()).device
    prompt_ids = tokenizer.encode(prompt, add_bos=True)
    x = torch.tensor([prompt_ids], dtype=torch.long, device=dev)

    trace: List[Dict] = []
    generated_ids: List[int] = []

    for _ in range(max_new_tokens):
        x_cond = x[:, -model.config.max_seq_len :]
        logits, _, _ = model(x_cond)
        raw_logits = logits[0, -1, :].float()

        if temperature <= 1e-4:
            probs_all = F.softmax(raw_logits, dim=-1)
            next_id = int(torch.argmax(raw_logits).item())
        else:
            scaled = raw_logits / temperature
            probs_all = F.softmax(scaled, dim=-1)
            filtered = filter_top_k_top_p(scaled.unsqueeze(0), top_k=top_k, top_p=top_p)[0]
            sample_probs = F.softmax(filtered, dim=-1)
            next_id = int(torch.multinomial(sample_probs, num_samples=1).item())

        if tokenizer.eos_id is not None and next_id == tokenizer.eos_id:
            break

        top_probs, top_ids = torch.topk(probs_all, k=min(inspect_top_n, probs_all.size(-1)))
        candidates = [
            {
                "id": int(tid),
                "text": tokenizer.decode_token(int(tid)),
                "prob": round(float(prob), 4),
            }
            for prob, tid in zip(top_probs.tolist(), top_ids.tolist())
        ]

        chosen_prob = float(probs_all[next_id].item())
        generated_ids.append(next_id)
        trace.append(
            {
                "id": next_id,
                "text": tokenizer.decode_token(next_id),
                "prob": round(chosen_prob, 4),
                "candidates": candidates,
            }
        )

        x = torch.cat([x, torch.tensor([[next_id]], dtype=torch.long, device=dev)], dim=1)

    return {
        "prompt": prompt,
        "generated_text": tokenizer.decode(generated_ids, skip_special=True),
        "full_text": prompt + tokenizer.decode(generated_ids, skip_special=True),
        "prompt_tokens": len(prompt_ids),
        "generated_tokens": len(generated_ids),
        "trace": trace,
    }


@torch.no_grad()
def inspect_attention(
    model: StoryGPT,
    tokenizer: StoryTokenizer,
    text: str,
    device: Optional[torch.device] = None,
) -> dict:
    """Compute causal self-attention matrices for every layer and head on `text`."""
    model.eval()
    dev = device or next(model.parameters()).device
    ids = tokenizer.encode(text, add_bos=True)[: model.config.max_seq_len]
    x = torch.tensor([ids], dtype=torch.long, device=dev)
    _, _, attentions = model(x, return_attn=True)
    assert attentions is not None

    tokens = [
        {"id": tid, "text": tokenizer.decode_token(tid) if tid != tokenizer.bos_id else "<BOS>"}
        for tid in ids
    ]
    layers = []
    for layer_idx, attn in enumerate(attentions):
        # attn shape: (1, n_heads, T, T)
        heads = attn[0].float().cpu().tolist()
        # Round nicely to keep JSON compact
        rounded_heads = [
            [[round(val, 4) for val in row] for row in head]
            for head in heads
        ]
        layers.append({"layer": layer_idx, "heads": rounded_heads})

    return {
        "text": text,
        "tokens": tokens,
        "n_layers": model.config.n_layers,
        "n_heads": model.config.n_heads,
        "layers": layers,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate text from a trained StoryGPT.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--tokenizer", type=str, default="data/processed/tokenizer.json")
    parser.add_argument("--prompt", type=str, default="Once upon a time, a little dog")
    parser.add_argument("--max-tokens", type=int, default=120)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.92)
    args = parser.parse_args()

    model, tokenizer, meta, dev = load_model_and_tokenizer(args.checkpoint, args.tokenizer)
    result = generate_with_trace(
        model,
        tokenizer,
        prompt=args.prompt,
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        device=dev,
    )
    print(f"[step {meta['step']} | val_loss {meta['val_loss']}]\n")
    print(result["full_text"])


if __name__ == "__main__":
    main()
