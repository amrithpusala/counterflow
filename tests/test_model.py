import copy
from typing import Any

import numpy as np
import pytest
import torch
from synth import random_stream

from counterflow.book import book_at, replay
from counterflow.generate import generate
from counterflow.model import EventGPT, ModelConfig, conditional_masks, config_for, field_mask
from counterflow.tokenizer import (
    LAYOUTS,
    N_ACTIVITY,
    N_SPREAD,
    Tokenizer,
    Touch,
    activity_per_event,
)


def test_phase1_size_is_2_to_5m_params() -> None:
    n = EventGPT(ModelConfig()).n_params()
    assert 2_000_000 <= n <= 5_000_000


def test_phase2_size_is_5_to_10m_params() -> None:
    c = config_for(Touch(), d_model=384, n_layers=5, n_heads=6, d_ff=4 * 384)
    assert c.ctx % 5 == 0 and c.vocab_size == Touch().vocab_size
    assert 5_000_000 <= EventGPT(c).n_params() <= 10_000_000


def test_cached_step_matches_full_forward() -> None:
    torch.manual_seed(0)
    m = EventGPT(ModelConfig(ctx=60, d_model=64, n_layers=2, n_heads=2, d_ff=128)).eval()
    x = torch.randint(2, 864, (3, 40))
    full = m(x)
    caches: list[dict[str, Any]] = [{} for _ in m.blocks]
    steps = torch.stack([m.step(x[:, i], i % 6, caches) for i in range(40)], dim=1)
    assert torch.allclose(full, steps, atol=1e-4)


def test_cached_step_slides_past_the_window() -> None:
    """After the ring buffer wraps, each step equals a full forward over the last ctx tokens
    (RoPE is relative, so absolute positions beyond ctx change nothing). One layer: deeper
    layers cache keys computed with context older than the window, as any sliding cache."""
    torch.manual_seed(0)
    w = 30
    m = EventGPT(ModelConfig(ctx=w, d_model=64, n_layers=1, n_heads=2, d_ff=128)).eval()
    x = torch.randint(2, 864, (2, 100))
    caches: list[dict[str, Any]] = [{} for _ in m.blocks]
    for i in range(100):
        got = m.step(x[:, i], i % 6, caches)
        if i >= w - 1 and i % 7 == 0:
            ref = m(x[:, i - w + 1 : i + 1], field0=(i - w + 1) % 6)[:, -1]
            assert torch.allclose(got, ref, atol=1e-4), i


def test_spread_feature_starts_as_identity() -> None:
    """The spread embedding starts at zero, so a warm start from a checkpoint without it
    computes the same logits."""
    torch.manual_seed(0)
    c = ModelConfig(ctx=60, d_model=64, n_layers=2, n_heads=2, d_ff=128)
    base = EventGPT(c).eval()
    m = EventGPT(ModelConfig(**(c.to_dict() | {"n_spread": 12}))).eval()
    missing, _ = m.load_state_dict(base.state_dict(), strict=False)
    assert missing == ["spread.weight"]
    x = torch.randint(2, 864, (2, 30))
    sp = torch.randint(0, 12, (2, 30))
    assert torch.allclose(base(x), m(x, spread=sp), atol=1e-6)


@pytest.mark.parametrize("layout", sorted(LAYOUTS))
def test_field_mask_partitions_vocab(layout: str) -> None:
    lay = LAYOUTS[layout]
    valid = torch.isfinite(field_mask(lay, torch.device("cpu")))
    assert valid.sum(0)[2:].eq(1).all()  # every non-special token belongs to one field
    assert not valid[:, :2].any()  # PAD/BOS are never generated
    for pos, (_cls, m) in conditional_masks(lay, torch.device("cpu")).items():
        for c in range(m.shape[0]):  # conditional ranges stay inside the position's range
            assert not (torch.isfinite(m[c]) & ~valid[pos]).any()


@pytest.mark.parametrize("layout", sorted(LAYOUTS))
def test_generate_produces_grammatical_stream(layout: str) -> None:
    ev = random_stream(n_msgs=200, seed=6)
    f = replay(ev).frame
    tok = Tokenizer.fit(f, layout)
    lay = tok.layout
    torch.manual_seed(0)
    m = EventGPT(config_for(lay, ctx=60, d_model=32, n_layers=1, n_heads=2, d_ff=64))
    cut = int(f["ts_ns"][-1]) + 1
    prompt = tok.encode(f)[-m.c.ctx :]
    g = generate(m, tok, prompt, book_at(ev, cut), int(f["ts_ns"][-1]), horizon_ns=2 * 10**9,
                 n_streams=2, seed=0, max_tokens=6 * 3000)
    for toks in g.tokens:
        x = toks.reshape(-1, lay.tokens_per_event)
        assert len(x) > 0
        for pos, (lo, hi) in enumerate(lay.ranges()):
            assert np.all((x[:, pos] >= lo) & (x[:, pos] < hi))
        for pos, (classify, ranges) in lay.conditional().items():
            for prev, t in zip(x[:, pos - 1], x[:, pos], strict=True):
                lo, hi = ranges[classify(int(prev))]
                assert lo <= t < hi
    for sim in g.sims:  # decoded stream replays without crossed message ends
        assert replay(sim.events()).crossed_states == 0


def test_generation_does_not_mutate_input_book() -> None:
    ev = random_stream(n_msgs=50, seed=7)
    f = replay(ev).frame
    tok = Tokenizer.fit(f, "touch")
    b = book_at(ev, int(f["ts_ns"][-1]) + 1)
    before = copy.deepcopy(dict(b.sides[0])), copy.deepcopy(dict(b.sides[1]))
    m = EventGPT(config_for(tok.layout, ctx=60, d_model=32, n_layers=1, n_heads=2, d_ff=64))
    generate(m, tok, tok.encode(f)[-60:], b, int(f["ts_ns"][-1]), 10**8, 1, 0, max_tokens=600)
    assert (dict(b.sides[0]), dict(b.sides[1])) == before


def _gen(layout: str, mask: str, n_streams: int = 2):
    ev = random_stream(n_msgs=300, seed=9)
    f = replay(ev).frame
    tok = Tokenizer.fit(f, layout)
    torch.manual_seed(0)
    m = EventGPT(config_for(tok.layout, ctx=60, d_model=32, n_layers=1, n_heads=2, d_ff=64))
    start = int(f["ts_ns"][-1])
    return generate(m, tok, tok.encode(f)[-m.c.ctx :], book_at(ev, start + 1), start,
                    horizon_ns=10**15, n_streams=n_streams, seed=1, max_tokens=6 * 1500,
                    mask=mask)


@pytest.mark.parametrize("layout", sorted(LAYOUTS))
def test_level_mask_never_misses_a_level(layout: str) -> None:
    """INC/DEC/DEL masked to existing levels: even an untrained model snaps nothing."""
    g = _gen(layout, "levels")
    assert g.constraint is not None
    for sim, cs in zip(g.sims, g.constraint, strict=True):
        assert sim.stats.events > 0 and cs.constrained_events > 0
        assert sim.stats.snapped == 0 and sim.stats.unmatched == 0
    assert _gen(layout, "none", 1).sims[0].stats.snapped > 0  # unmasked, it misses constantly


@pytest.mark.parametrize("layout", sorted(LAYOUTS))
def test_full_mask_gives_zero_invalid_book_states(layout: str) -> None:
    """With ADDs masked too, an untrained model (random logits) can't produce one invalid
    event or book state: no snapped/unmatched op, no ADD on a level or through the opposite
    best, no crossed message end, no empty side. Replay of the output agrees."""
    g = _gen(layout, "full")
    assert g.constraint is not None
    for sim, cs in zip(g.sims, g.constraint, strict=True):
        assert sim.stats.events > 200 and cs.fallback == 0
        assert sim.stats.invalid() == 0, sim.stats
        assert sim.stats.uncrossed == 0
        r = replay(sim.events())
        assert r.crossed_states == 0 and r.one_sided_skipped == 0
    unmasked = _gen(layout, "none", 1).sims[0].stats
    assert unmasked.invalid() > 0


def test_spread_feature_at_generation_matches_replay(monkeypatch: pytest.MonkeyPatch) -> None:
    """The spread bucket fed to the model for each generated event equals the bucket training
    would compute from the replayed stream (Tokenizer.encode_spread), and the output stays
    valid."""
    import counterflow.generate as G

    fed: dict[int, list[int]] = {}
    orig = G._ref_spread_bucket

    def record(sim, new_group):  # type: ignore[no-untyped-def]
        v = orig(sim, new_group)
        fed.setdefault(id(sim), []).append(v)
        return v

    monkeypatch.setattr(G, "_ref_spread_bucket", record)
    ev = random_stream(n_msgs=300, seed=9)
    f = replay(ev).frame
    tok = Tokenizer.fit(f, "touch_dt")
    torch.manual_seed(0)
    m = EventGPT(config_for(tok.layout, ctx=60, d_model=32, n_layers=1, n_heads=2, d_ff=64,
                            n_spread=N_SPREAD))
    torch.nn.init.normal_(m.spread.weight)  # type: ignore[union-attr]
    start = int(f["ts_ns"][-1])
    g = generate(m, tok, tok.encode(f)[-m.c.ctx :], book_at(ev, start + 1), start,
                 horizon_ns=10**15, n_streams=2, seed=1, max_tokens=5 * 800, mask="full",
                 prompt_spread=tok.encode_spread(f)[-m.c.ctx :])
    for sim in g.sims:
        assert sim.stats.invalid() == 0
        assert replay(sim.events()).noop_count == 0  # full mask: no DEC of a 1-unit level
        want = tok.encode_spread(replay(sim.events()).frame)[:: tok.tokens_per_event]
        got = np.asarray(fed[id(sim)][: len(want)])
        assert len(want) > 200 and (got == want).all()


def test_activity_feature_starts_as_identity() -> None:
    torch.manual_seed(0)
    c = ModelConfig(ctx=60, d_model=64, n_layers=2, n_heads=2, d_ff=128, n_spread=12)
    base = EventGPT(c).eval()
    m = EventGPT(ModelConfig(**(c.to_dict() | {"n_activity": N_ACTIVITY}))).eval()
    missing, _ = m.load_state_dict(base.state_dict(), strict=False)
    assert missing == ["activity.weight"]
    x = torch.randint(2, 864, (2, 30))
    sp = torch.randint(0, 12, (2, 30))
    ac = torch.randint(0, N_ACTIVITY, (2, 30))
    assert torch.allclose(base(x, spread=sp), m(x, spread=sp, activity=ac), atol=1e-6)


def test_activity_feature_at_generation_matches_replay(monkeypatch: pytest.MonkeyPatch) -> None:
    """The activity bucket fed for each generated event equals what training computes from
    the real history followed by the replayed stream (activity_per_event)."""
    import counterflow.generate as G
    import counterflow.tokenizer as T

    monkeypatch.setattr(T, "ACTIVITY_MSGS", 20)  # short window, so it slides in the test
    fed: list[list[int]] = []

    class Recording(T.Activity):
        def __init__(self, ts: np.ndarray) -> None:
            super().__init__(ts)
            self.log: list[int] = []
            fed.append(self.log)

        def push(self, new_message: bool) -> int:
            v = super().push(new_message)
            self.log.append(v)
            return v

    monkeypatch.setattr(G, "Activity", Recording)
    ev = random_stream(n_msgs=300, seed=9)
    f = replay(ev).frame
    tok = Tokenizer.fit(f, "touch_dt")
    torch.manual_seed(0)
    m = EventGPT(config_for(tok.layout, ctx=60, d_model=32, n_layers=1, n_heads=2, d_ff=64,
                            n_activity=N_ACTIVITY))
    torch.nn.init.normal_(m.activity.weight)  # type: ignore[union-attr]
    start = int(f["ts_ns"][-1])
    hist = f["ts_ns"].to_numpy()
    g = generate(m, tok, tok.encode(f)[-m.c.ctx :], book_at(ev, start + 1), start,
                 horizon_ns=10**15, n_streams=2, seed=1, max_tokens=5 * 800, mask="full",
                 history_ts=hist)
    for sim, got in zip(g.sims, fed, strict=True):
        assert sim.stats.invalid() == 0
        ts = replay(sim.events()).frame["ts_ns"].to_numpy()
        want = activity_per_event(np.concatenate([hist, ts]))[len(hist) :]
        assert len(want) > 200 and len(set(want.tolist())) > 1
        assert (np.asarray(got[: len(want)]) == want).all()
