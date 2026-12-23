"""Prepare chat-formatted JSONL datasets for Phase 2 Apple MLX LoRA fine-tuning.

Creates `phase2_mlx_lora/data/{train,valid,test}.jsonl` in the exact `messages`
format expected by `mlx_lm.lora`.

By default, transforms stories from your downloaded `data/raw/*.txt` shard into
instruction-following examples (e.g. "Write a short, heartwarming children's story
starting with: ...") so your LoRA adapter learns consistent structured storytelling
with a title and gentle closing moral.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import List

EOT_MARKER = "<|endoftext|>"

SYSTEM_PROMPT = (
    "You are StorySpark, a warm children's storyteller. Always respond with a short, "
    "imaginative story featuring a clear title line ('Title: ...') and a gentle closing "
    "line starting with 'Moral: '."
)

MORAL_TEMPLATES = [
    "Kindness and curiosity make every adventure brighter.",
    "Helping others brings the happiest surprises.",
    "Even small friends can solve big problems together.",
    "Trying again with patience helps you grow stronger.",
    "Sharing what you have makes the joy grow twice as big.",
]


def load_stories(raw_dir: Path, limit: int) -> List[str]:
    candidates = sorted(raw_dir.glob("*.txt"))
    if not candidates:
        raise FileNotFoundError(
            f"No raw .txt files found in {raw_dir}. Run `uv run python -m storyllm.data` first."
        )
    stories: List[str] = []
    for path in candidates:
        text = path.read_text(encoding="utf-8", errors="replace")
        for chunk in text.split(EOT_MARKER):
            s = chunk.strip()
            if 120 <= len(s) <= 900:
                stories.append(s)
            if len(stories) >= limit:
                return stories
    return stories


def make_example(story: str, rng: random.Random) -> dict:
    words = story.split()
    opening = " ".join(words[: min(7, len(words))]).rstrip(",.")
    title_seed = " ".join(w.strip(".,!?;:\"'") for w in words[3:6]).title() or "A Little Adventure"
    moral = rng.choice(MORAL_TEMPLATES)

    user_prompt = f"Write a short bedtime story that begins with: \"{opening}...\""
    assistant_reply = f"Title: {title_seed}\n\n{story}\n\nMoral: {moral}"

    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": assistant_reply},
        ]
    }


def write_jsonl(path: Path, rows: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare MLX LoRA JSONL data.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("phase2_mlx_lora/data"))
    parser.add_argument("--num-train", type=int, default=400)
    parser.add_argument("--num-valid", type=int, default=80)
    parser.add_argument("--num-test", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    total = args.num_train + args.num_valid + args.num_test
    rng = random.Random(args.seed)
    stories = load_stories(args.raw_dir, limit=total * 2)
    rng.shuffle(stories)
    stories = stories[:total]

    if len(stories) < total:
        print(f"Warning: only found {len(stories)} suitable stories (requested {total}).")

    n_train = min(args.num_train, int(len(stories) * 0.8))
    n_valid = min(args.num_valid, int(len(stories) * 0.12))
    train_rows = [make_example(s, rng) for s in stories[:n_train]]
    valid_rows = [make_example(s, rng) for s in stories[n_train : n_train + n_valid]]
    test_rows = [make_example(s, rng) for s in stories[n_train + n_valid :]]

    write_jsonl(args.out_dir / "train.jsonl", train_rows)
    write_jsonl(args.out_dir / "valid.jsonl", valid_rows)
    write_jsonl(args.out_dir / "test.jsonl", test_rows)
    print(
        f"Wrote MLX LoRA splits to {args.out_dir}: "
        f"{len(train_rows)} train, {len(valid_rows)} valid, {len(test_rows)} test."
    )


if __name__ == "__main__":
    main()
