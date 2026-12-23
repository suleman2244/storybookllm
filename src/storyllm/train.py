"""Clean, educational PyTorch training loop for StoryGPT (Apple MPS / CUDA / CPU).

Features:
- Automatic device detection (Apple Silicon MPS -> CUDA -> CPU)
- Cosine learning-rate decay with linear warmup
- Decoupled weight decay (AdamW) applied only to 2D weight tensors (not norms)
- Gradient accumulation & gradient clipping
- Live JSON metrics log (powers the loss-curve chart in the portfolio web lab)
- Best + latest checkpoint saving

Run:
    uv run python -m storyllm.train --preset small
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from .config import ModelConfig, TrainConfig, get_preset
from .data import MemmapDataset
from .model import StoryGPT
from .tokenizer import StoryTokenizer


def select_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_lr(step: int, cfg: TrainConfig) -> float:
    """Linear warmup followed by cosine decay down to min_lr."""
    if step < cfg.warmup_steps:
        return cfg.learning_rate * (step + 1) / max(1, cfg.warmup_steps)
    if step >= cfg.max_steps:
        return cfg.min_lr
    progress = (step - cfg.warmup_steps) / max(1, cfg.max_steps - cfg.warmup_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return cfg.min_lr + cosine * (cfg.learning_rate - cfg.min_lr)


def configure_optimizer(model: StoryGPT, cfg: TrainConfig) -> torch.optim.AdamW:
    """Apply weight decay to matrices (Linear/Embedding), skip 1D params (RMSNorm)."""
    decay_params = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    no_decay_params = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    groups = [
        {"params": decay_params, "weight_decay": cfg.weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=cfg.learning_rate, betas=(cfg.beta1, cfg.beta2))


@torch.no_grad()
def estimate_loss(
    model: StoryGPT,
    train_ds: MemmapDataset,
    val_ds: MemmapDataset,
    cfg: TrainConfig,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    results = {}
    for name, ds in (("train", train_ds), ("val", val_ds)):
        losses = []
        for _ in range(cfg.eval_iters):
            x, y = ds.get_batch(cfg.batch_size, device)
            _, loss, _ = model(x, targets=y)
            assert loss is not None
            losses.append(loss.item())
        results[name] = float(sum(losses) / len(losses))
    model.train()
    return results


@torch.no_grad()
def sample_preview(
    model: StoryGPT,
    tokenizer: StoryTokenizer | None,
    device: torch.device,
    prompt: str = "Once upon a time",
    max_new_tokens: int = 50,
) -> str:
    if tokenizer is None:
        return ""
    model.eval()
    ids = tokenizer.encode(prompt, add_bos=True)
    x = torch.tensor([ids], dtype=torch.long, device=device)
    for _ in range(max_new_tokens):
        x_cond = x[:, -model.config.max_seq_len :]
        logits, _, _ = model(x_cond)
        next_logits = logits[:, -1, :] / 0.8
        probs = torch.softmax(next_logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)
        x = torch.cat([x, next_id], dim=1)
        if tokenizer.eos_id is not None and next_id.item() == tokenizer.eos_id:
            break
    model.train()
    return tokenizer.decode(x[0].tolist(), skip_special=True)


def save_checkpoint(
    path: Path,
    model: StoryGPT,
    optimizer: torch.optim.AdamW,
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    step: int,
    val_loss: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "model_config": model_cfg.to_dict(),
            "train_config": train_cfg.to_dict(),
            "step": step,
            "val_loss": val_loss,
        },
        path,
    )


def train(model_cfg: ModelConfig, train_cfg: TrainConfig, preset_name: str = "custom") -> dict:
    set_seed(train_cfg.seed)
    device = select_device(train_cfg.device)
    data_dir = Path(train_cfg.data_dir)
    out_dir = Path(train_cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
    model_cfg.vocab_size = int(meta["vocab_size"])
    dtype = meta.get("dtype", "uint16")

    train_ds = MemmapDataset(data_dir / "train.bin", model_cfg.max_seq_len, dtype=dtype)
    val_ds = MemmapDataset(data_dir / "val.bin", model_cfg.max_seq_len, dtype=dtype)

    tok_path = data_dir / "tokenizer.json"
    tokenizer = StoryTokenizer.load(tok_path) if tok_path.exists() else None

    model = StoryGPT(model_cfg).to(device)
    optimizer = configure_optimizer(model, train_cfg)

    n_params = model.num_parameters()
    breakdown = model.parameter_breakdown()
    tokens_per_step = train_cfg.batch_size * train_cfg.grad_accum_steps * model_cfg.max_seq_len

    print(f"Device: {device} | Preset: {preset_name}")
    print(f"Model params: {n_params:,} ({n_params / 1e6:.2f}M) | Breakdown: {breakdown}")
    print(f"Dataset: {len(train_ds):,} train tokens | {len(val_ds):,} val tokens")
    print(f"Effective batch: {tokens_per_step:,} tokens/step | Max steps: {train_cfg.max_steps}")

    history: List[dict] = []
    best_val = float("inf")
    t_start = time.time()
    t_log = t_start
    log_tokens = 0
    running_loss = 0.0
    running_count = 0

    metrics_path = out_dir / "metrics.json"
    summary_payload = {
        "preset": preset_name,
        "device": str(device),
        "model_config": model_cfg.to_dict(),
        "train_config": train_cfg.to_dict(),
        "param_breakdown": breakdown,
        "dataset": meta,
        "history": history,
        "samples": [],
        "best_val_loss": None,
        "best_perplexity": None,
        "elapsed_seconds": 0.0,
    }

    for step in range(train_cfg.max_steps + 1):
        # Periodic evaluation & checkpointing
        if step % train_cfg.eval_interval == 0 or step == train_cfg.max_steps:
            losses = estimate_loss(model, train_ds, val_ds, train_cfg, device)
            val_loss = losses["val"]
            ppl = math.exp(min(val_loss, 20.0))
            lr = get_lr(step, train_cfg)
            elapsed = time.time() - t_start

            print(
                f"[eval] step {step:4d}/{train_cfg.max_steps} | "
                f"train {losses['train']:.4f} | val {val_loss:.4f} | ppl {ppl:.2f} | "
                f"lr {lr:.2e} | {elapsed:.1f}s"
            )
            entry = {
                "step": step,
                "train_loss": round(losses["train"], 4),
                "val_loss": round(val_loss, 4),
                "val_ppl": round(ppl, 2),
                "lr": lr,
                "elapsed": round(elapsed, 2),
            }
            history.append(entry)

            if val_loss < best_val:
                best_val = val_loss
                save_checkpoint(
                    out_dir / "best.pt", model, optimizer, model_cfg, train_cfg, step, val_loss
                )
                summary_payload["best_val_loss"] = round(best_val, 4)
                summary_payload["best_perplexity"] = round(ppl, 2)

            if step > 0 and tokenizer is not None:
                preview = sample_preview(model, tokenizer, device, max_new_tokens=45)
                print(f"  sample: {preview!r}")
                summary_payload["samples"].append({"step": step, "text": preview})

            summary_payload["elapsed_seconds"] = round(elapsed, 2)
            metrics_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

        if step == train_cfg.max_steps:
            break

        # Update LR
        lr = get_lr(step, train_cfg)
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(train_cfg.grad_accum_steps):
            x, y = train_ds.get_batch(train_cfg.batch_size, device)
            _, loss, _ = model(x, targets=y)
            assert loss is not None
            scaled_loss = loss / train_cfg.grad_accum_steps
            scaled_loss.backward()
            step_loss += loss.item() / train_cfg.grad_accum_steps

        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
        optimizer.step()

        running_loss += step_loss
        running_count += 1
        log_tokens += tokens_per_step

        if (step + 1) % train_cfg.log_interval == 0:
            now = time.time()
            dt = max(now - t_log, 1e-6)
            tok_per_s = log_tokens / dt
            avg_loss = running_loss / max(1, running_count)
            print(
                f"step {step + 1:4d}/{train_cfg.max_steps} | "
                f"loss {avg_loss:.4f} | lr {lr:.2e} | grad {float(grad_norm):.2f} | "
                f"{tok_per_s:,.0f} tok/s"
            )
            running_loss = 0.0
            running_count = 0
            log_tokens = 0
            t_log = now

        if (step + 1) % train_cfg.save_interval == 0:
            save_checkpoint(
                out_dir / "latest.pt", model, optimizer, model_cfg, train_cfg, step + 1, best_val
            )

    save_checkpoint(
        out_dir / "latest.pt", model, optimizer, model_cfg, train_cfg, train_cfg.max_steps, best_val
    )
    total_time = time.time() - t_start
    summary_payload["elapsed_seconds"] = round(total_time, 2)
    metrics_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    print(f"Training complete in {total_time:.1f}s | Best val loss: {best_val:.4f}")
    return summary_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Train StoryGPT from scratch.")
    parser.add_argument("--preset", choices=["nano", "small", "medium"], default="small")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--eval-interval", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--data-dir", type=str, default="data/processed")
    parser.add_argument("--out-dir", type=str, default=None)
    args = parser.parse_args()

    model_cfg, train_cfg = get_preset(args.preset)
    if args.max_steps is not None:
        train_cfg.max_steps = args.max_steps
    if args.batch_size is not None:
        train_cfg.batch_size = args.batch_size
    if args.eval_interval is not None:
        train_cfg.eval_interval = args.eval_interval
    if args.lr is not None:
        train_cfg.learning_rate = args.lr
        train_cfg.min_lr = args.lr * 0.1
    train_cfg.device = args.device
    train_cfg.data_dir = args.data_dir
    train_cfg.out_dir = args.out_dir or f"checkpoints/{args.preset}"

    train(model_cfg, train_cfg, preset_name=args.preset)


if __name__ == "__main__":
    main()
