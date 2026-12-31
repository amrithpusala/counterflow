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


def test_model_simulator_reports_ticks_jump_and_levels() -> None:
    """A market order never moves its own mid against itself, and one that clears the best
    opposite level moves it in its direction before the model reacts. One that empties the
    opposite side has no mid after it: the jump is NaN, not a number."""
    t = tiny()
    sim = model_simulator(t.model, t.tok, t.prompt, t.book, t.start_ts, delay_ns=2 * 10**8,
                          after_ns=5 * 10**8, pairs=3)
    for side in (0, 1):
        p = sim(side, 3 * 10**6, 1)
        assert p.impact_ticks is not None and p.jump_ticks is not None
        assert p.levels_hit is not None
        assert p.impact_ticks.shape == p.impact_bp.shape
        same = ~np.isnan(p.impact_bp)
        assert np.all(np.sign(p.impact_ticks[same]) == np.sign(p.impact_bp[same]))
        assert np.all(p.jump_ticks >= 0)
        assert np.all(p.levels_hit > 1) and np.all(p.jump_ticks > 0)
    empty = sim(0, 3 * 10**7, 1)
    assert empty.jump_ticks is not None and np.all(np.isnan(empty.jump_ticks))
    s = sweep(sim, [10**6, 10**7], 10**7, [0.5], n_boot=5)
    big = s.points[-1]
    assert big.mean_ticks is not None and big.se_ticks is not None
    small = s.points[0]
    assert big.levels_hit is not None and small.levels_hit is not None
    assert big.levels_hit > small.levels_hit
    assert big.jump_ticks is not None and small.jump_ticks is not None
    assert big.jump_ticks > small.jump_ticks > 0


def test_synthetic_sweep_has_no_tick_columns() -> None:
    sim = synthetic_simulator(1.0, 0.5, sigma_bp=4.0, volume=V, pairs=8)
    p = sweep(sim, SIZES[:3], V, [10.0], n_boot=5).points[0]
    assert p.mean_ticks is None and p.jump_ticks is None and p.levels_hit is None
