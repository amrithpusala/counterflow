import numpy as np
import pytest
from tiny import tiny

from counterflow.impact import model_simulator, sweep, synthetic_simulator

V = 10**8
SIZES = [int(V * f) for f in np.geomspace(0.01, 10, 8)]


@pytest.mark.parametrize("delta", [0.5, 1.0])
def test_sweep_recovers_known_exponent(delta: float) -> None:
    sim = synthetic_simulator(0.8, delta, sigma_bp=4.0, volume=V, pairs=48, noise_bp=0.3)
    s = sweep(sim, SIZES, V, [10.0], seed=1, n_boot=200)
    f = s.fits[0]
    assert f.ok and f.n_sizes == len(SIZES)
    assert f.delta_ci[0] <= delta <= f.delta_ci[1]
    assert abs(f.delta - delta) < 0.1
    assert f.y_ci[0] <= 0.8 * 1.25 and f.y_ci[1] >= 0.8 * 0.75  # sigma is estimated too
    means = [p.mean_bp[0] for p in s.points]
    assert means[-1] > means[len(means) // 2] > means[0]  # impact grows with size


def test_null_impact_is_not_distinguishable_from_zero() -> None:
    sim = synthetic_simulator(0.0, 0.5, sigma_bp=4.0, volume=V, pairs=48, noise_bp=0.3)
    s = sweep(sim, SIZES, V, [10.0], seed=2, n_boot=50)
    for p in s.points:
        assert abs(p.mean_bp[0]) < 4 * p.se_bp[0]
    assert abs(s.fits[0].y_sqrt) < 0.1


def test_decay_shows_in_earlier_vs_later_horizons() -> None:
    sim = synthetic_simulator(1.0, 0.5, sigma_bp=4.0, volume=V, pairs=32, decay_s=2.0)
    s = sweep(sim, SIZES[-3:], V, [0.5, 10.0], seed=3, n_boot=20)
    for p in s.points:
        assert p.mean_bp[0] > 3 * p.mean_bp[1]


def test_too_few_sizes_reports_no_fit() -> None:
    sim = synthetic_simulator(1.0, 0.5, sigma_bp=4.0, volume=V, pairs=8)
    s = sweep(sim, SIZES[:2], V, [10.0], n_boot=10)
    assert not s.fits[0].ok and np.isnan(s.fits[0].delta)
    assert "fits" in s.to_dict()


def test_model_simulator_wires_through_rollout() -> None:
    """The real-model path end to end on a tiny random model (numbers are meaningless)."""
    t = tiny()
    sim = model_simulator(t.model, t.tok, t.prompt, t.book, t.start_ts, delay_ns=2 * 10**8,
                          after_ns=5 * 10**8, pairs=2)
    p = sim(0, 10**7, 0)
    assert p.impact_bp.shape == (2, len(p.t_s)) and p.t_s[0] == 0
    assert np.all(p.filled > 0)
    s = sweep(sim, [10**6, 10**7, 3 * 10**7], 10**7, [0.5], n_boot=5)
    assert len(s.points) == 3
