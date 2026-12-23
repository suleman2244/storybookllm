"""Unit tests for StoryLLM core components."""

import pytest
import torch

from storyllm.config import ModelConfig, get_preset
from storyllm.generate import filter_top_k_top_p
from storyllm.model import RMSNorm, StoryGPT, apply_rope, precompute_rope_cache
from storyllm.tokenizer import SimpleBPE


def test_simple_bpe_roundtrip():
    text = "Once upon a time, a little cat sat on a little mat. Once upon a time!"
    bpe = SimpleBPE()
    trace = bpe.train(text, vocab_size=280)
    assert len(trace) > 0
    ids = bpe.encode(text)
    assert len(ids) < len(text.encode("utf-8"))
    assert bpe.decode(ids) == text


def test_rmsnorm_shape_and_unit_rms():
    norm = RMSNorm(dim=64)
    x = torch.randn(2, 10, 64) * 5.0
    out = norm(x)
    assert out.shape == x.shape
    rms = out.pow(2).mean(dim=-1).sqrt()
    assert torch.allclose(rms, torch.ones_like(rms), atol=1e-2)


def test_rope_preserves_norm_and_shape():
    cos, sin = precompute_rope_cache(seq_len=16, head_dim=32)
    q = torch.randn(2, 4, 16, 32)
    q_rot = apply_rope(q, cos, sin)
    assert q_rot.shape == q.shape
    assert torch.allclose(q.norm(dim=-1), q_rot.norm(dim=-1), atol=1e-4)


def test_storygpt_forward_and_loss():
    cfg = ModelConfig(
        vocab_size=128, max_seq_len=32, d_model=64, n_layers=2, n_heads=4, d_ff=160
    )
    model = StoryGPT(cfg)
    x = torch.randint(0, cfg.vocab_size, (3, 16))
    y = torch.randint(0, cfg.vocab_size, (3, 16))
    logits, loss, attentions = model(x, targets=y, return_attn=True)
    assert logits.shape == (3, 16, 128)
    assert loss is not None and loss.item() > 0
    assert attentions is not None and len(attentions) == 2
    assert attentions[0].shape == (3, 4, 16, 16)
    # Causal mask check: upper triangle must be strictly 0
    upper = torch.triu(attentions[0][0, 0], diagonal=1)
    assert torch.all(upper == 0.0)
    # Backward pass check
    loss.backward()
    assert model.tok_emb.weight.grad is not None


def test_storygpt_causal_invariance():
    """Changing future tokens must NOT alter logits at earlier positions."""
    cfg = ModelConfig(
        vocab_size=64, max_seq_len=16, d_model=32, n_layers=2, n_heads=4, d_ff=80, dropout=0.0
    )
    model = StoryGPT(cfg)
    model.eval()
    x1 = torch.randint(0, 64, (1, 10))
    x2 = x1.clone()
    x2[0, 6:] = (x2[0, 6:] + 7) % 64
    with torch.no_grad():
        l1, _, _ = model(x1)
        l2, _, _ = model(x2)
    assert torch.allclose(l1[:, :6, :], l2[:, :6, :], atol=1e-5)


def test_top_k_top_p_filtering():
    logits = torch.tensor([[10.0, 9.0, 5.0, 1.0, -5.0]])
    filtered = filter_top_k_top_p(logits, top_k=2, top_p=1.0)
    assert torch.isfinite(filtered[0, 0]) and torch.isfinite(filtered[0, 1])
    assert torch.isinf(filtered[0, 2])


def test_presets_valid():
    for name in ("nano", "small", "medium"):
        mc, tc = get_preset(name)
        assert mc.d_model % mc.n_heads == 0
        assert tc.max_steps > 0
