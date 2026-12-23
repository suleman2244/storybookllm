"""Tokenization utilities: educational pure-Python BPE + fast Byte-Level BPE trainer.

Why include BOTH?
1. `SimpleBPE`: ~70 lines of pure Python with zero black boxes so you can read and
   step through every single merge step of Byte-Pair Encoding.
2. `train_fast_bpe` / `StoryTokenizer`: wraps Rust-backed `tokenizers` library for
   training a real 2k-8k vocab on tens of MB of TinyStories in ~2 seconds.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

SPECIAL_TOKENS = ["<|pad|>", "<|bos|>", "<|eos|>", "<|unk|>"]
PAD_TOKEN = "<|pad|>"
BOS_TOKEN = "<|bos|>"
EOS_TOKEN = "<|eos|>"
UNK_TOKEN = "<|unk|>"


class SimpleBPE:
    """Educational byte-level BPE tokenizer written from scratch in pure Python.

    Great for learning & unit tests. For training on >1 MB of text, use `StoryTokenizer`.
    """

    def __init__(self, merges: Optional[Dict[Tuple[int, int], int]] = None) -> None:
        self.merges: Dict[Tuple[int, int], int] = merges or {}
        self.vocab: Dict[int, bytes] = self._build_vocab()

    def _build_vocab(self) -> Dict[int, bytes]:
        vocab = {idx: bytes([idx]) for idx in range(256)}
        for (p0, p1), idx in sorted(self.merges.items(), key=lambda kv: kv[1]):
            vocab[idx] = vocab[p0] + vocab[p1]
        return vocab

    @staticmethod
    def _pair_counts(ids: List[int]) -> Counter:
        return Counter(zip(ids, ids[1:]))

    @staticmethod
    def _merge(ids: List[int], pair: Tuple[int, int], new_id: int) -> List[int]:
        out: List[int] = []
        i = 0
        n = len(ids)
        while i < n:
            if i < n - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
                out.append(new_id)
                i += 2
            else:
                out.append(ids[i])
                i += 1
        return out

    def train(self, text: str, vocab_size: int = 384) -> List[dict]:
        """Train BPE merges on `text` and return a trace of merge steps."""
        if vocab_size < 256:
            raise ValueError("vocab_size must be >= 256 for byte-level BPE")
        num_merges = vocab_size - 256
        ids = list(text.encode("utf-8"))
        self.merges = {}
        self.vocab = {idx: bytes([idx]) for idx in range(256)}
        trace: List[dict] = []

        for step in range(num_merges):
            counts = self._pair_counts(ids)
            if not counts:
                break
            pair, freq = counts.most_common(1)[0]
            if freq < 2:
                break
            new_id = 256 + step
            ids = self._merge(ids, pair, new_id)
            self.merges[pair] = new_id
            self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]
            trace.append(
                {
                    "step": step + 1,
                    "pair": [pair[0], pair[1]],
                    "new_id": new_id,
                    "token": self.vocab[new_id].decode("utf-8", errors="replace"),
                    "count": freq,
                }
            )
        return trace

    def encode(self, text: str) -> List[int]:
        ids = list(text.encode("utf-8"))
        while len(ids) >= 2:
            counts = self._pair_counts(ids)
            # Merge the pair with the lowest learned rank (earliest merge)
            best_pair = min(counts, key=lambda p: self.merges.get(p, float("inf")))
            if best_pair not in self.merges:
                break
            ids = self._merge(ids, best_pair, self.merges[best_pair])
        return ids

    def decode(self, ids: List[int]) -> str:
        raw = b"".join(self.vocab[i] for i in ids if i in self.vocab)
        return raw.decode("utf-8", errors="replace")

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {"merges": [[p0, p1, idx] for (p0, p1), idx in self.merges.items()]}
        p.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "SimpleBPE":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        merges = {(p0, p1): idx for p0, p1, idx in payload["merges"]}
        return cls(merges=merges)


class StoryTokenizer:
    """Fast byte-level BPE tokenizer used for training and serving StoryGPT."""

    def __init__(self, tokenizer: Tokenizer) -> None:
        self._tok = tokenizer
        self.pad_id = tokenizer.token_to_id(PAD_TOKEN)
        self.bos_id = tokenizer.token_to_id(BOS_TOKEN)
        self.eos_id = tokenizer.token_to_id(EOS_TOKEN)
        self.unk_id = tokenizer.token_to_id(UNK_TOKEN)

    @property
    def vocab_size(self) -> int:
        return self._tok.get_vocab_size()

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> List[int]:
        ids = self._tok.encode(text).ids
        if add_bos and self.bos_id is not None:
            ids = [self.bos_id] + ids
        if add_eos and self.eos_id is not None:
            ids = ids + [self.eos_id]
        return ids

    def decode(self, ids: List[int], skip_special: bool = True) -> str:
        return self._tok.decode(ids, skip_special_tokens=skip_special)

    def decode_token(self, token_id: int) -> str:
        """Decode a single token ID to its human-readable string piece."""
        return self._tok.decode([token_id], skip_special_tokens=False)

    def inspect(self, text: str) -> List[dict]:
        """Return per-token breakdown for the interactive Tokenizer Lab UI."""
        enc = self._tok.encode(text)
        result = []
        for idx, (tid, raw_tok) in enumerate(zip(enc.ids, enc.tokens)):
            result.append(
                {
                    "index": idx,
                    "id": tid,
                    "raw": raw_tok,
                    "text": self.decode_token(tid),
                }
            )
        return result

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        self._tok.save(str(p))

    @classmethod
    def load(cls, path: str | Path) -> "StoryTokenizer":
        return cls(Tokenizer.from_file(str(path)))

    @classmethod
    def train(
        cls,
        files: List[str | Path],
        vocab_size: int = 4096,
        min_frequency: int = 2,
    ) -> "StoryTokenizer":
        """Train a byte-level BPE tokenizer from text files."""
        tok = Tokenizer(models.BPE(unk_token=UNK_TOKEN))
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=SPECIAL_TOKENS,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=True,
        )
        tok.train([str(f) for f in files], trainer=trainer)
        return cls(tok)
