import numpy as np
from synth import random_stream

from counterflow import metrics as M
from counterflow.book import replay


def test_identical_samples_have_zero_distance() -> None:
    x = np.random.default_rng(0).normal(size=500)
    d = M.distance(x, x)
    assert d.w1 == 0 and d.ks == 0


def test_shifted_samples() -> None:
    x = np.random.default_rng(0).normal(size=5000)
    d = M.distance(x, x + 1.0)
    assert abs(d.w1 - 1.0) < 1e-9 and abs(d.w1_norm - 1.0 / x.std()) < 1e-9
    assert d.ks > 0.3


def test_acf_detects_volatility_clustering() -> None:
    rng = np.random.default_rng(1)
    iid = rng.normal(size=3000)
    vol = np.repeat(rng.choice([0.2, 3.0], size=30), 100)  # regime-switching volatility
    clustered = rng.normal(size=3000) * vol
    assert abs(M.acf_abs_returns(iid)[:5].mean()) < 0.06
    assert M.acf_abs_returns(clustered)[:5].mean() > 0.3


def test_samples_on_synthetic_stream() -> None:
    r = replay(random_stream(n_msgs=800, seed=8))
    start, end = int(r.states["ts_ns"][0]), int(r.states["ts_ns"][-1])
    s = M.samples(r, start, end, 1_000_000)
    assert set(s) == set(M.METRICS)
    assert (s["spread"] >= 1).all()
    assert (s["inter_arrival"] > 0).all()
    assert (s["order_size"] > 0).all()
    assert len(s["returns"]) == len(np.arange(start, end, 10**9)) - 1
