"""Dataset download, tokenization to binary shards, and fast batch sampling.

By default this downloads TinyStoriesV2-GPT4 from Hugging Face using streaming HTTP
so you can pull a compact shard (e.g. 50 MB train + 22 MB val) in seconds on a laptop,
or pass `--train-mb 0` to download the entire ~2.1 GB corpus later.

Run directly:
    uv run python -m storyllm.data --preset small --train-mb 60
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Tuple

import numpy as np
import requests
import torch
from tqdm import tqdm

from .config import get_preset
from .tokenizer import StoryTokenizer

HF_BASE = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main"
TRAIN_URL = f"{HF_BASE}/TinyStoriesV2-GPT4-train.txt"
VAL_URL = f"{HF_BASE}/TinyStoriesV2-GPT4-valid.txt"
EOT_MARKER = "<|endoftext|>"


def download_file_partial(url: str, dest: Path, max_mb: float = 0.0) -> Path:
    """Stream-download a file, optionally stopping after `max_mb` megabytes."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1024:
        print(f"Using cached file: {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
        return dest

    headers = {}
    max_bytes = int(max_mb * 1024 * 1024) if max_mb and max_mb > 0 else 0
    if max_bytes > 0:
        headers["Range"] = f"bytes=0-{max_bytes - 1}"

    print(f"Downloading {url} -> {dest}" + (f" (first {max_mb:.0f} MB)" if max_bytes else ""))
    with requests.get(url, headers=headers, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0)) or (max_bytes or None)
        written = 0
        with open(dest, "wb") as f, tqdm(
            total=total, unit="B", unit_scale=True, desc=dest.name
        ) as pbar:
            for chunk in resp.iter_content(chunk_size=1 << 20):
                if not chunk:
                    continue
                if max_bytes > 0 and written + len(chunk) > max_bytes:
                    chunk = chunk[: max_bytes - written]
                f.write(chunk)
                written += len(chunk)
                pbar.update(len(chunk))
                if max_bytes > 0 and written >= max_bytes:
                    break

    # If we truncated a partial download, trim cleanly to the last complete story
    if max_bytes > 0:
        raw = dest.read_bytes()
        marker = EOT_MARKER.encode("utf-8")
        last_idx = raw.rfind(marker)
        if last_idx > 0:
            dest.write_bytes(raw[: last_idx + len(marker)])

    return dest


def tokenize_to_bin(
    src_path: Path,
    dest_bin: Path,
    tokenizer: StoryTokenizer,
    dtype: np.dtype = np.uint16,
) -> int:
    """Split text on <|endoftext|>, encode each story with BOS/EOS, save flat .bin array."""
    text = src_path.read_text(encoding="utf-8", errors="replace")
    stories = [s.strip() for s in text.split(EOT_MARKER) if s.strip()]
    all_ids = []
    for story in tqdm(stories, desc=f"Tokenizing {src_path.name}"):
        all_ids.extend(tokenizer.encode(story, add_bos=True, add_eos=True))

    arr = np.asarray(all_ids, dtype=dtype)
    dest_bin.parent.mkdir(parents=True, exist_ok=True)
    arr.tofile(dest_bin)
    return int(arr.size)


def prepare_dataset(
    raw_dir: Path,
    processed_dir: Path,
    vocab_size: int = 4096,
    train_mb: float = 40.0,
    val_mb: float = 5.0,
) -> dict:
    """Download TinyStories shards, train BPE tokenizer, and write train/val .bin files."""
    raw_train = download_file_partial(TRAIN_URL, raw_dir / f"train_{int(train_mb)}mb.txt", train_mb)
    raw_val = download_file_partial(VAL_URL, raw_dir / f"val_{int(val_mb)}mb.txt", val_mb)

    print(f"Training byte-level BPE tokenizer (vocab_size={vocab_size})...")
    tokenizer = StoryTokenizer.train([raw_train], vocab_size=vocab_size)
    tok_path = processed_dir / "tokenizer.json"
    tokenizer.save(tok_path)

    dtype = np.uint16 if tokenizer.vocab_size < 65535 else np.uint32
    train_tokens = tokenize_to_bin(raw_train, processed_dir / "train.bin", tokenizer, dtype=dtype)
    val_tokens = tokenize_to_bin(raw_val, processed_dir / "val.bin", tokenizer, dtype=dtype)

    meta = {
        "dataset": "roneneldan/TinyStories (V2-GPT4)",
        "vocab_size": tokenizer.vocab_size,
        "dtype": str(np.dtype(dtype)),
        "train_tokens": train_tokens,
        "val_tokens": val_tokens,
        "train_mb": train_mb,
        "val_mb": val_mb,
        "tokenizer_path": str(tok_path),
    }
    (processed_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Prepared dataset: {train_tokens:,} train tokens, {val_tokens:,} val tokens.")
    print(f"Saved metadata to {processed_dir / 'meta.json'}")
    return meta


class MemmapDataset:
    """Memory-mapped token stream that samples random fixed-length LM windows."""

    def __init__(self, bin_path: str | Path, seq_len: int, dtype: str = "uint16") -> None:
        self.path = Path(bin_path)
        self.seq_len = seq_len
        self.tokens = np.memmap(self.path, dtype=np.dtype(dtype), mode="r")
        if len(self.tokens) <= seq_len + 1:
            raise ValueError(
                f"Dataset {self.path} too small ({len(self.tokens)} tokens) for seq_len={seq_len}"
            )

    def __len__(self) -> int:
        return len(self.tokens)

    def get_batch(self, batch_size: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        max_start = len(self.tokens) - self.seq_len - 1
        starts = np.random.randint(0, max_start, size=batch_size)
        x = np.stack([self.tokens[i : i + self.seq_len] for i in starts]).astype(np.int64)
        y = np.stack([self.tokens[i + 1 : i + 1 + self.seq_len] for i in starts]).astype(np.int64)
        return (
            torch.from_numpy(x).to(device),
            torch.from_numpy(y).to(device),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and tokenize TinyStories.")
    parser.add_argument("--preset", choices=["nano", "small", "medium"], default="small")
    parser.add_argument("--vocab-size", type=int, default=None, help="Override preset vocab size")
    parser.add_argument("--train-mb", type=float, default=40.0, help="MB of train split (0 = full)")
    parser.add_argument("--val-mb", type=float, default=5.0, help="MB of val split (0 = full)")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    args = parser.parse_args()

    model_cfg, _ = get_preset(args.preset)
    vocab_size = args.vocab_size or model_cfg.vocab_size
    prepare_dataset(
        raw_dir=args.raw_dir,
        processed_dir=args.out_dir,
        vocab_size=vocab_size,
        train_mb=args.train_mb,
        val_mb=args.val_mb,
    )


if __name__ == "__main__":
    main()
