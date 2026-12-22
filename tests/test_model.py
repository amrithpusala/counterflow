import copy

import numpy as np
import torch
from synth import random_stream

from counterflow.book import book_at, replay
from counterflow.generate import generate
from counterflow.model import EventGPT, ModelConfig, field_mask
from counterflow.tokenizer import TOKENS_PER_EVENT, VOCAB, Tokenizer


def test_phase1_size_is_2_to_5m_params() -> None:
    n = EventGPT(ModelConfig()).n_params()
    assert 2_000_000 <= n <= 5_000_000


def test_cached_step_matches_full_forward() -> None:
    torch.manual_seed(0)
    m = EventGPT(ModelConfig(ctx=60, d_model=64, n_layers=2, n_heads=2, d_ff=128)).eval()
    x = torch.randint(2, VOCAB.size, (3, 40))
    full = m(x)
    caches: list[dict[str, torch.Tensor]] = [{} for _ in m.blocks]
    steps = torch.stack([m.step(x[:, i], i % 6, caches) for i in range(40)], dim=1)
    assert torch.allclose(full, steps, atol=1e-4)


def test_field_mask_partitions_vocab() -> None:
    mask = field_mask(VOCAB.size, torch.device("cpu"))
    valid = torch.isfinite(mask)
    assert valid.sum(0)[2:].eq(1).all()  # every non-special token belongs to one field
    assert not valid[:, :2].any()  # PAD/BOS are never generated


def test_generate_produces_grammatical_stream() -> None:
    ev = random_stream(n_msgs=200, seed=6)
    f = replay(ev).frame
    tok = Tokenizer.fit(f)
    torch.manual_seed(0)
    m = EventGPT(ModelConfig(ctx=60, d_model=32, n_layers=1, n_heads=2, d_ff=64))
    cut = int(f["ts_ns"][-1]) + 1
    prompt = tok.encode(f)[-60:]
    g = generate(m, tok, prompt, book_at(ev, cut), int(f["ts_ns"][-1]), horizon_ns=2 * 10**9,
                 n_streams=2, seed=0, max_tokens=6 * 3000)
    for toks in g.tokens:
        x = toks.reshape(-1, TOKENS_PER_EVENT)
        assert len(x) > 0
        for pos, (lo, hi) in enumerate(VOCAB.ranges()):
            assert np.all((x[:, pos] >= lo) & (x[:, pos] < hi))
    for sim in g.sims:  # decoded stream replays without crossed message ends
        assert replay(sim.events()).crossed_states == 0


def test_generation_does_not_mutate_input_book() -> None:
    ev = random_stream(n_msgs=50, seed=7)
    f = replay(ev).frame
    tok = Tokenizer.fit(f)
    b = book_at(ev, int(f["ts_ns"][-1]) + 1)
    before = copy.deepcopy(dict(b.sides[0])), copy.deepcopy(dict(b.sides[1]))
    m = EventGPT(ModelConfig(ctx=60, d_model=32, n_layers=1, n_heads=2, d_ff=64))
    generate(m, tok, tok.encode(f)[-60:], b, int(f["ts_ns"][-1]), 10**8, 1, 0, max_tokens=600)
    assert (dict(b.sides[0]), dict(b.sides[1])) == before
