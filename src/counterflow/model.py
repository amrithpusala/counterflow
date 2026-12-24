"""Decoder-only transformer over event tokens.

Pre-norm GPT blocks with rotary position embeddings (RoPE), plus a learned embedding of the
field position (0-5 within an event) so the model always knows which field comes next.
Generation uses a sliding-window KV cache: keys are cached *before* rotation and re-rotated
by their position inside the window each step, so a stream can run far past the training
context length.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from counterflow.tokenizer import Layout


@dataclass
class ModelConfig:
    vocab_size: int = 864  # defaults are Phase 1's mid_block layout, so its checkpoint loads
    tokens_per_event: int = 6
    ctx: int = 1020  # tokens, a multiple of tokens_per_event
    d_model: int = 256
    n_layers: int = 4
    n_heads: int = 4
    d_ff: int = 1024
    dropout: float = 0.1
    n_spread: int = 0  # > 0: add an embedding of the reference spread bucket to every token
    n_activity: int = 0  # > 0: same for the trailing events-per-message bucket

    def to_dict(self) -> dict[str, int | float]:
        return asdict(self)


def rope_cache(n: int, head_dim: int, device: torch.device) -> tuple[Tensor, Tensor]:
    inv = 1.0 / (10000 ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    ang = torch.outer(torch.arange(n, device=device).float(), inv)
    return ang.cos(), ang.sin()


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """x: (B, H, T, D); cos/sin: (T, D/2)."""
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
    return out.flatten(-2)


class Block(nn.Module):
    def __init__(self, c: ModelConfig) -> None:
        super().__init__()
        self.n_heads = c.n_heads
        self.ln1 = nn.LayerNorm(c.d_model)
        self.qkv = nn.Linear(c.d_model, 3 * c.d_model, bias=False)
        self.proj = nn.Linear(c.d_model, c.d_model, bias=False)
        self.ln2 = nn.LayerNorm(c.d_model)
        self.ff = nn.Sequential(nn.Linear(c.d_model, c.d_ff), nn.GELU(),
                                nn.Linear(c.d_ff, c.d_model), nn.Dropout(c.dropout))
        self.drop = c.dropout

    def _split(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        b, t, d = x.shape
        q, k, v = self.qkv(x).split(d, dim=-1)
        shape = (b, t, self.n_heads, d // self.n_heads)
        return (q.view(shape).transpose(1, 2), k.view(shape).transpose(1, 2),
                v.view(shape).transpose(1, 2))

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        q, k, v = self._split(self.ln1(x))
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                           dropout_p=self.drop if self.training else 0.0)
        x = x + self.proj(a.transpose(1, 2).flatten(2))
        return x + self.ff(self.ln2(x))

    def step(self, x: Tensor, cache: dict[str, Any], window: int, cos: Tensor,
             sin: Tensor) -> Tensor:
        """One new token per stream. x: (B, 1, D); cos/sin: (1, D/2) for the token's absolute
        position. RoPE scores depend only on relative position, so keys are cached already
        rotated, in a ring buffer of `window` slots: a step writes one slot and attends to
        the filled ones (all in the past, so slot order does not matter)."""
        q, k, v = self._split(self.ln1(x))
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if "k" not in cache:
            b, h, _, d = k.shape
            cache["k"] = k.new_zeros(b, h, window, d)
            cache["v"] = v.new_zeros(b, h, window, d)
            cache["n"] = 0
        n = cache["n"]
        cache["k"][:, :, n % window] = k[:, :, 0]
        cache["v"][:, :, n % window] = v[:, :, 0]
        cache["n"] = n + 1
        m = min(n + 1, window)
        a = F.scaled_dot_product_attention(q, cache["k"][:, :, :m], cache["v"][:, :, :m])
        x = x + self.proj(a.transpose(1, 2).flatten(2))
        return x + self.ff(self.ln2(x))


class EventGPT(nn.Module):
    def __init__(self, c: ModelConfig) -> None:
        super().__init__()
        self.c = c
        self.tok = nn.Embedding(c.vocab_size, c.d_model)
        assert c.ctx % c.tokens_per_event == 0
        self.field = nn.Embedding(c.tokens_per_event, c.d_model)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.n_layers))
        self.ln = nn.LayerNorm(c.d_model)
        self.head = nn.Linear(c.d_model, c.vocab_size, bias=False)
        self.head.weight = self.tok.weight  # tied
        self.spread = nn.Embedding(c.n_spread, c.d_model) if c.n_spread else None
        self.activity = nn.Embedding(c.n_activity, c.d_model) if c.n_activity else None
        self.apply(self._init)
        for e in (self.spread, self.activity):  # zero: a warm start is the same function
            if e is not None:
                nn.init.zeros_(e.weight)
        for b in self.blocks:  # GPT-2 style scaled init of residual projections
            assert isinstance(b, Block)
            nn.init.normal_(b.proj.weight, std=0.02 / math.sqrt(2 * c.n_layers))
        hd = c.d_model // c.n_heads
        self.inv_freq = 1.0 / (10000 ** (np.arange(0, hd, 2, dtype=np.float64) / hd))
        cos, sin = rope_cache(c.ctx, hd, torch.device("cpu"))
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _features(self, x: Tensor, spread: Tensor | None, activity: Tensor | None) -> Tensor:
        for e, v, name in ((self.spread, spread, "spread"), (self.activity, activity, "activity")):
            if e is not None:
                assert v is not None, f"this model needs the {name} feature"
                x = x + (e(v) if v.dim() == 2 else e(v)[:, None])
        return x

    def forward(self, idx: Tensor, field0: int = 0, spread: Tensor | None = None,
                activity: Tensor | None = None) -> Tensor:
        """idx: (B, T) tokens whose first token is field `field0`; spread, activity: (B, T)
        buckets when the model has those features. Returns logits (B, T, V)."""
        t = idx.shape[1]
        fields = (torch.arange(t, device=idx.device) + field0) % self.c.tokens_per_event
        x = self._features(self.tok(idx) + self.field(fields), spread, activity)
        cos, sin = self.cos[:t], self.sin[:t]  # type: ignore[index]
        for b in self.blocks:
            x = b(x, cos, sin)
        return self.head(self.ln(x))

    @torch.no_grad()
    def step(self, tok: Tensor, field: int, caches: list[dict[str, Any]],
             spread: Tensor | None = None, activity: Tensor | None = None) -> Tensor:
        """Feed one token per stream (B,) (and its feature buckets (B,)), return next-token
        logits (B, V)."""
        x = self._features(self.tok(tok)[:, None] + self.field.weight[field], spread, activity)
        pos = caches[0].get("n", 0)  # absolute position of this token
        ang = pos * self.inv_freq[None, :]  # float64: exact for positions in the millions
        cos = torch.from_numpy(np.cos(ang)).float().to(x.device)
        sin = torch.from_numpy(np.sin(ang)).float().to(x.device)
        for b, cache in zip(self.blocks, caches, strict=True):
            assert isinstance(b, Block)
            x = b.step(x, cache, self.c.ctx, cos, sin)
        return self.head(self.ln(x))[:, 0]


def field_mask(layout: Layout, device: torch.device) -> Tensor:
    """(tokens_per_event, V) additive mask: 0 where a token can appear at that position."""
    m = torch.full((layout.tokens_per_event, layout.vocab_size), float("-inf"), device=device)
    for i, (lo, hi) in enumerate(layout.ranges()):
        m[i, lo:hi] = 0.0
    return m


def conditional_masks(layout: Layout, device: torch.device) -> dict[int, tuple[Tensor, Tensor]]:
    """position -> (class of every token id (V,), additive mask per class (C, V)).
    At such a position the valid range depends on the token just before it."""
    out = {}
    for pos, (classify, ranges) in layout.conditional().items():
        cls = torch.tensor([classify(t) for t in range(layout.vocab_size)], device=device)
        m = torch.full((len(ranges), layout.vocab_size), float("-inf"), device=device)
        for c, (lo, hi) in enumerate(ranges):
            m[c, lo:hi] = 0.0
        out[pos] = (cls, m)
    return out


def config_for(layout: Layout, **kw: int | float) -> ModelConfig:
    tpe = layout.tokens_per_event
    ctx = int(kw.pop("ctx", 170 * tpe))
    return ModelConfig(vocab_size=layout.vocab_size, tokens_per_event=tpe,
                       ctx=ctx - ctx % tpe, **kw)  # type: ignore[arg-type]
