"""Modern decoder-only Transformer (StoryGPT) implemented from scratch in PyTorch.

Every building block is written explicitly (no black-box nn.Transformer) so you can
read, inspect, and visualize how an LLM computes next-token probabilities:

    Token IDs
       │
       ▼
    Token Embeddings
       │
       ▼
    ┌─────────────────────────┐
    │  TransformerBlock × N   │
    │   ├─ RMSNorm            │
    │   ├─ Causal Self-Attn   │  ◄── RoPE applied to Q, K
    │   ├─ Residual Add       │
    │   ├─ RMSNorm            │
    │   ├─ SwiGLU FFN         │
    │   └─ Residual Add       │
    └─────────────────────────┘
       │
       ▼
    Final RMSNorm
       │
       ▼
    LM Head (linear projection → vocab logits, optionally tied to embeddings)
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (Zhang & Sennrich, 2019).

    Unlike LayerNorm, RMSNorm skips mean-centering and has no bias parameter.
    Used in Llama, Mistral, Gemma, and Qwen for better efficiency and stability.
    """

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).type_as(x) * self.weight


def precompute_rope_cache(
    seq_len: int,
    head_dim: int,
    theta: float = 10000.0,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Precompute cosine and sine tables for Rotary Positional Embeddings (RoPE).

    RoPE encodes position by rotating pairs of dimensions in Q and K by an angle
    proportional to token position. Their dot product then naturally depends on
    the *relative* distance (m - n) between tokens.
    """
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")

    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    positions = torch.arange(seq_len, device=device).float()
    freqs = torch.outer(positions, inv_freq)  # (seq_len, head_dim // 2)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary position embeddings to query or key tensor.

    Args:
        x: shape (batch, n_heads, seq_len, head_dim)
        cos, sin: shape (seq_len, head_dim // 2)
    """
    seq_len = x.size(2)
    cos = cos[:seq_len].unsqueeze(0).unsqueeze(0).to(x.dtype)  # (1, 1, T, D/2)
    sin = sin[:seq_len].unsqueeze(0).unsqueeze(0).to(x.dtype)

    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    rotated_1 = x1 * cos - x2 * sin
    rotated_2 = x1 * sin + x2 * cos
    return torch.stack((rotated_1, rotated_2), dim=-1).flatten(-2)


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with RoPE.

    Can optionally return the raw post-softmax attention matrix (B, H, T, T)
    for visualization in the interactive portfolio web lab.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.head_dim
        self.dropout = config.dropout

        # Fuse Q, K, V projections into one matmul for speed
        self.qkv = nn.Linear(config.d_model, 3 * config.d_model, bias=False)
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        return_attn: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        bsz, seq_len, d_model = x.shape

        qkv = self.qkv(x)
        q, k, v = qkv.split(d_model, dim=-1)

        # Reshape to (batch, n_heads, seq_len, head_dim)
        q = q.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        # Inject relative positional information via RoPE
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        attn_weights: Optional[torch.Tensor] = None
        if return_attn:
            # Explicit attention math so we can inspect weights directly
            scale = 1.0 / math.sqrt(self.head_dim)
            scores = torch.matmul(q, k.transpose(-2, -1)) * scale
            mask = torch.triu(
                torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool),
                diagonal=1,
            )
            scores = scores.masked_fill(mask, float("-inf"))
            attn_weights = F.softmax(scores.float(), dim=-1).type_as(q)
            out = torch.matmul(attn_weights, v)
        else:
            # Fast fused scaled dot-product attention (uses Flash/MPS kernels when available)
            out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=None,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=True,
            )

        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
        out = self.resid_dropout(self.out_proj(out))
        return out, attn_weights


class SwiGLU(nn.Module):
    """SwiGLU gated feed-forward network (Shazeer, 2020).

    Formula: down( SiLU(gate(x)) * up(x) )
    Outperforms standard ReLU/GELU MLPs at matched parameter counts.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.up_proj = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.down_proj = nn.Linear(config.d_ff, config.d_model, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x)))


class TransformerBlock(nn.Module):
    """Single pre-norm Transformer block: Attention + SwiGLU with residual connections."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.attn = CausalSelfAttention(config)
        self.ffn_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.ffn = SwiGLU(config)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        return_attn: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        attn_out, attn_weights = self.attn(self.attn_norm(x), cos, sin, return_attn=return_attn)
        x = x + attn_out
        x = x + self.ffn(self.ffn_norm(x))
        return x, attn_weights


class StoryGPT(nn.Module):
    """Decoder-only language model trained from scratch on TinyStories."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config

        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.emb_dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layers)])
        self.final_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        if config.tie_weights:
            self.lm_head.weight = self.tok_emb.weight

        # Precompute RoPE buffers (not trainable parameters)
        cos, sin = precompute_rope_cache(
            config.max_seq_len, config.head_dim, theta=config.rope_theta
        )
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        # GPT-2 scaled initialization for residual projections to stabilize deep stacks
        resid_std = 0.02 / math.sqrt(2 * config.n_layers)
        for name, param in self.named_parameters():
            if name.endswith("out_proj.weight") or name.endswith("down_proj.weight"):
                nn.init.normal_(param, mean=0.0, std=resid_std)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_parameters(self, non_embedding: bool = False) -> int:
        total = sum(p.numel() for p in self.parameters())
        if non_embedding:
            total -= self.tok_emb.weight.numel()
        return total

    def parameter_breakdown(self) -> Dict[str, int]:
        """Return parameter counts grouped by component (useful for learning & UI)."""
        emb = self.tok_emb.weight.numel()
        attn = sum(p.numel() for b in self.blocks for p in b.attn.parameters())
        ffn = sum(p.numel() for b in self.blocks for p in b.ffn.parameters())
        norms = sum(p.numel() for b in self.blocks for p in b.attn_norm.parameters())
        norms += sum(p.numel() for b in self.blocks for p in b.ffn_norm.parameters())
        norms += sum(p.numel() for p in self.final_norm.parameters())
        lm_head = 0 if self.config.tie_weights else self.lm_head.weight.numel()
        return {
            "embeddings": emb,
            "attention": attn,
            "swiglu_ffn": ffn,
            "rmsnorm": norms,
            "lm_head": lm_head,
            "total": self.num_parameters(),
        }

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        return_attn: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[List[torch.Tensor]]]:
        _, seq_len = input_ids.shape
        if seq_len > self.config.max_seq_len:
            raise ValueError(
                f"Sequence length {seq_len} exceeds model max_seq_len {self.config.max_seq_len}"
            )

        x = self.emb_dropout(self.tok_emb(input_ids))
        attentions: Optional[List[torch.Tensor]] = [] if return_attn else None

        for block in self.blocks:
            x, attn_w = block(x, self.rope_cos, self.rope_sin, return_attn=return_attn)
            if return_attn and attn_w is not None and attentions is not None:
                attentions.append(attn_w)

        x = self.final_norm(x)
        logits = self.lm_head(x)

        loss: Optional[torch.Tensor] = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-100,
            )

        return logits, loss, attentions
