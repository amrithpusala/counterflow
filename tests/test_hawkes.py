import numpy as np
import pytest
from synth import random_stream

from counterflow import hawkes
from counterflow.book import replay
from counterflow.tokenizer import LAYOUTS, Tokenizer


def test_parameter_recovery() -> None:
    true = hawkes.HawkesParams(mu=5.0, alpha=20.0, beta=40.0)
    t = hawkes.simulate(true, 600.0, np.random.default_rng(1))
    est = hawkes.fit(t, 600.0)
    assert abs(est.mu - 5.0) / 5.0 < 0.2
    assert abs(est.branching - 0.5) < 0.1
    assert abs(est.beta - 40.0) / 40.0 < 0.3


def test_poisson_fits_to_low_branching() -> None:
    t = np.cumsum(np.random.default_rng(2).exponential(0.05, 5000))
    est = hawkes.fit(t, float(t[-1]))
    # a slow, weak kernel can absorb a little of the Poisson noise
    assert est.branching < 0.1
    assert abs(est.mu - 20.0) / 20.0 < 0.1


def test_simulated_rate_matches_stationary_rate() -> None:
    p = hawkes.HawkesParams(mu=10.0, alpha=30.0, beta=60.0)  # rate = mu / (1 - 0.5) = 20
    t = hawkes.simulate(p, 500.0, np.random.default_rng(3))
    assert abs(len(t) / 500.0 - 20.0) < 2.0


@pytest.mark.parametrize("layout", sorted(LAYOUTS))
def test_baseline_emits_valid_tokens(layout: str) -> None:
    f = replay(random_stream(seed=5)).frame
    tok = Tokenizer.fit(f, layout)
    lay = tok.layout
    hb = hawkes.HawkesBaseline.fit_tokens(tok.encode(f), f["ts_ns"].to_numpy(), tok.dt_bin,
                                          lay)
    x = hb.generate(20.0, np.random.default_rng(0)).reshape(-1, lay.tokens_per_event)
    for pos, (lo, hi) in enumerate(lay.ranges()):
        assert np.all((x[:, pos] >= lo) & (x[:, pos] < hi))
    n_msgs = int((x[:, -1] != lay.dt0).sum())
    assert n_msgs > 0
