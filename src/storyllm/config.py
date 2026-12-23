"""Configuration dataclasses and size presets for StoryGPT."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Tuple


@dataclass
class ModelConfig:
    """Architecture hyperparameters for a modern decoder-only Transformer.

    Uses Llama-style upgrades over original GPT-2:
    - RMSNorm instead of LayerNorm (simpler, faster, no mean-centering)
    - Rotary Positional Embeddings (RoPE) instead of learned abs pos embeddings
    - SwiGLU feed-forward network instead of GELU MLP
    - Optional tied input/output embeddings
    """

    vocab_size: int = 4096
    max_seq_len: int = 256
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 8
    d_ff: int = 688  # ~8/3 * d_model rounded to multiple of 16
    dropout: float = 0.1
    rope_theta: float = 10000.0
    tie_weights: bool = True
    norm_eps: float = 1e-5

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "ModelConfig":
        return cls(**data)


@dataclass
class TrainConfig:
    """Training hyperparameters optimized for Apple Silicon (MPS) or CPU."""

    batch_size: int = 32
    grad_accum_steps: int = 2
    max_steps: int = 2000
    eval_interval: int = 100
    eval_iters: int = 25
    log_interval: int = 20
    save_interval: int = 500

    learning_rate: float = 6e-4
    min_lr: float = 6e-5
    warmup_steps: int = 150
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0

    seed: int = 42
    device: str = "auto"  # "auto", "mps", "cuda", "cpu"
    out_dir: str = "checkpoints/run"
    data_dir: str = "data/processed"

    def to_dict(self) -> dict:
        return asdict(self)


PRESETS: Dict[str, Tuple[ModelConfig, TrainConfig]] = {
    # Ultra-fast smoke test / learning preset (~1.5M params, trains in ~1 min on M4)
    "nano": (
        ModelConfig(
            vocab_size=2048,
            max_seq_len=128,
            d_model=128,
            n_layers=4,
            n_heads=4,
            d_ff=352,
            dropout=0.1,
        ),
        TrainConfig(
            batch_size=32,
            grad_accum_steps=1,
            max_steps=400,
            eval_interval=50,
            eval_iters=15,
            log_interval=20,
            save_interval=200,
            learning_rate=1e-3,
            min_lr=1e-4,
            warmup_steps=40,
        ),
    ),
    # Sweet spot for M4 16GB portfolio run (~8M params, coherent TinyStories)
    "small": (
        ModelConfig(
            vocab_size=4096,
            max_seq_len=256,
            d_model=256,
            n_layers=6,
            n_heads=8,
            d_ff=688,
            dropout=0.1,
        ),
        TrainConfig(
            batch_size=32,
            grad_accum_steps=2,
            max_steps=2000,
            eval_interval=100,
            eval_iters=25,
            log_interval=20,
            save_interval=500,
            learning_rate=6e-4,
            min_lr=6e-5,
            warmup_steps=150,
        ),
    ),
    # Larger flagship run (~25M params, very fluent TinyStories in ~15-25 min on M4)
    "medium": (
        ModelConfig(
            vocab_size=8192,
            max_seq_len=256,
            d_model=384,
            n_layers=8,
            n_heads=8,
            d_ff=1024,
            dropout=0.1,
        ),
        TrainConfig(
            batch_size=24,
            grad_accum_steps=4,
            max_steps=4000,
            eval_interval=200,
            eval_iters=30,
            log_interval=25,
            save_interval=1000,
            learning_rate=5e-4,
            min_lr=5e-5,
            warmup_steps=250,
        ),
    ),
}


def get_preset(name: str) -> Tuple[ModelConfig, TrainConfig]:
    """Return fresh copies of (ModelConfig, TrainConfig) for a named preset."""
    if name not in PRESETS:
        raise ValueError(f"Unknown preset '{name}'. Available: {sorted(PRESETS)}")
    mc, tc = PRESETS[name]
    return ModelConfig(**mc.to_dict()), TrainConfig(**tc.to_dict())
