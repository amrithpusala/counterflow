"""Market-impact harness: inject orders of increasing size, measure the mean price impact,
and fit the square-root law.

    I(Q) = Y * sigma * (Q / V) ** delta

I is the signed mid move in bp at a horizon after the order (positive = in the order's
direction). sigma is the no-order mid's volatility over the same horizon (bp), V a volume
scale (the caller's choice, e.g. the median touch depth or the traded volume over a window),
and the square-root law says delta ~ 0.5 with Y of order 1.

The harness only needs a `PairedSimulator`: (side, size, seed) -> paired paths with and
without the order. `model_simulator` builds one from EventGPT via counterflow.rollout. Any
other simulator (the Hawkes baseline, a synthetic one for tests) can be plugged in the same
way, so the measurement code is the same for every source.
"""

from __future__ import annotations

import copy
import warnings
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import curve_fit

from counterflow.book import ASK, BID, Book
from counterflow.hawkes import HawkesBaseline
from counterflow.model import EventGPT
from counterflow.paths import book_path, grid, paired_impact
from counterflow.rollout import Fill, Order, _Sim, rollout
from counterflow.tokenizer import Simulator, Tokenizer


@dataclass
class PairedPaths:
    t_s: np.ndarray  # (T,) seconds after the order's time
    impact_bp: np.ndarray  # (pairs, T): sign * (mid_with - mid_without), bp; NaN if unknown
    base_move_bp: np.ndarray  # (pairs, T): no-order mid change since the order's time, bp
    filled: np.ndarray  # (pairs,) size actually filled (fixed-point)
    impact_ticks: np.ndarray | None = None  # (pairs, T): impact_bp in ticks
    jump_ticks: np.ndarray | None = None  # (pairs,): sign * mid change by the order's own updates
    levels_hit: np.ndarray | None = None  # (pairs,): opposite levels the order touched


PairedSimulator = Callable[[int, int, int], PairedPaths]  # (side, size, seed) -> paths


@dataclass
class SizePoint:
    size: int
    q_over_v: float
    mean_bp: list[float]  # per horizon
    se_bp: list[float]
    n: list[int]
    fill_ratio: float  # mean filled / size (an order can exhaust the opposite side)
    mean_ticks: list[float] | None = None  # per horizon, if the simulator measures ticks
    se_ticks: list[float] | None = None
    jump_ticks: float | None = None  # mean mid jump from the order's own updates, ticks
    levels_hit: float | None = None  # mean opposite levels touched


@dataclass
class Fit:
    horizon_s: float
    sigma_bp: float
    delta: float
    delta_ci: tuple[float, float]
    y: float  # Y with delta free
    y_ci: tuple[float, float]
    y_sqrt: float  # Y with delta fixed at 0.5
    y_sqrt_ci: tuple[float, float]
    n_sizes: int
    ok: bool  # fit converged on enough sizes


@dataclass
class Sweep:
    horizons_s: list[float]
    volume: int
    points: list[SizePoint]
    fits: list[Fit]
    samples: dict[int, np.ndarray]  # size -> (pairs * sides, H) impacts, for bootstrap

    def to_dict(self) -> dict:
        return {"horizons_s": self.horizons_s, "volume": self.volume,
                "points": [asdict(p) for p in self.points],
                "fits": [asdict(f) for f in self.fits]}


def _at(t_s: np.ndarray, x: np.ndarray, h: float) -> np.ndarray:
    """Column of x at the last grid time <= h."""
    i = int(np.searchsorted(t_s, h + 1e-9, side="right")) - 1
    return x[:, max(i, 0)]


def sweep(sim: PairedSimulator, sizes: Sequence[int], volume: int, horizons_s: Sequence[float],
          *, seed: int = 0, sides: Sequence[int] = (BID, ASK), n_boot: int = 500) -> Sweep:
    """Measure impact for every size (buys and sells pooled, each signed by its direction)
    and fit the law at every horizon."""
    hs = [float(h) for h in horizons_s]
    points: list[SizePoint] = []
    samples: dict[int, np.ndarray] = {}
    base_moves: list[np.ndarray] = []
    for k, q in enumerate(sizes):
        imp, imp_t, jumps, levels, fills = [], [], [], [], []
        for j, side in enumerate(sides):
            p = sim(side, int(q), seed + 1000 * k + j)
            imp.append(np.stack([_at(p.t_s, p.impact_bp, h) for h in hs], axis=1))
            base_moves.append(np.stack([_at(p.t_s, p.base_move_bp, h) for h in hs], axis=1))
            fills.append(p.filled / q)
            if p.impact_ticks is not None:
                imp_t.append(np.stack([_at(p.t_s, p.impact_ticks, h) for h in hs], axis=1))
            if p.jump_ticks is not None:
                jumps.append(p.jump_ticks)
            if p.levels_hit is not None:
                levels.append(p.levels_hit)
        x = np.concatenate(imp)
        samples[int(q)] = x
        mean, se, n = _mean_se(x, len(hs))
        pt = SizePoint(int(q), q / volume, mean.tolist(), se.tolist(), n.tolist(),
                       float(np.mean(np.concatenate(fills))))
        if imp_t:
            mt, st, _ = _mean_se(np.concatenate(imp_t), len(hs))
            pt.mean_ticks, pt.se_ticks = mt.tolist(), st.tolist()
        if jumps:
            pt.jump_ticks = _nanmean(np.concatenate(jumps))
        if levels:
            pt.levels_hit = _nanmean(np.concatenate(levels))
        points.append(pt)
    bm = np.concatenate(base_moves)
    sigmas = np.nanstd(bm, axis=0, ddof=1)
    fits = [fit_law([p.q_over_v for p in points], [samples[p.size][:, i] for p in points],
                    float(sigmas[i]), h, n_boot=n_boot, seed=seed)
            for i, h in enumerate(hs)]
    return Sweep(hs, int(volume), points, fits, samples)


def _mean_se(x: np.ndarray, h: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean, standard error and count per column, ignoring NaN."""
    n = np.sum(~np.isnan(x), axis=0)
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(x, axis=0) if x.size else np.full(h, np.nan)
        sd = np.nanstd(x, axis=0, ddof=1) if len(x) > 1 else np.full(h, np.nan)
    return mean, sd / np.sqrt(np.maximum(n, 1)), n


def _nanmean(x: np.ndarray) -> float | None:
    x = x[~np.isnan(x)]
    return float(x.mean()) if len(x) else None


def _fit_once(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> tuple[float, float, float]:
    """(A, delta) of y = A x^delta by weighted least squares, and A with delta = 0.5."""
    sw = np.sqrt(w)
    a0 = max(float(np.median(y / np.sqrt(x))), 1e-6)
    (a, d), _ = curve_fit(lambda q, a, d: a * q**d, x, y, p0=(a0, 0.5),
                          sigma=1 / sw, absolute_sigma=False, maxfev=20_000,
                          bounds=((-np.inf, 0.0), (np.inf, 3.0)))
    s = np.sqrt(x)
    a_half = float(np.sum(w * s * y) / np.sum(w * s * s))
    return float(a), float(d), a_half


def fit_law(q_over_v: Sequence[float], samples: Sequence[np.ndarray], sigma_bp: float,
            horizon_s: float, *, n_boot: int = 500, seed: int = 0) -> Fit:
    """Fit I = Y sigma (Q/V)^delta to per-size impact samples (bp), weighting each size by
    1 / SE^2. CIs are 95% percentile bootstraps, resampling pairs within each size."""
    x = np.asarray(q_over_v, dtype=np.float64)
    clean = [s[~np.isnan(s)] for s in samples]
    use = np.array([len(s) >= 2 for s in clean]) & (x > 0)
    nan2 = (float("nan"), float("nan"))
    if use.sum() < 3 or not np.isfinite(sigma_bp) or sigma_bp <= 0:
        return Fit(horizon_s, sigma_bp, float("nan"), nan2, float("nan"), nan2, float("nan"),
                   nan2, int(use.sum()), False)
    xs = x[use]
    cs = [s for s, u in zip(clean, use, strict=True) if u]

    def stats(groups: list[np.ndarray]) -> tuple[float, float, float]:
        y = np.array([g.mean() for g in groups])
        se2 = np.array([g.var(ddof=1) / len(g) for g in groups])
        w = 1 / np.maximum(se2, 1e-12 * max(float(np.max(se2)), 1e-300))
        return _fit_once(xs, y, w)

    try:
        a, d, a_half = stats(cs)
    except (RuntimeError, ValueError):
        return Fit(horizon_s, sigma_bp, float("nan"), nan2, float("nan"), nan2, float("nan"),
                   nan2, int(use.sum()), False)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        try:
            boots.append(stats([g[rng.integers(len(g), size=len(g))] for g in cs]))
        except (RuntimeError, ValueError):
            continue
    bt = np.array(boots) if boots else np.full((1, 3), np.nan)

    def ci(col: np.ndarray, scale: float = 1.0) -> tuple[float, float]:
        lo, hi = np.nanpercentile(col, [2.5, 97.5]) if np.isfinite(col).any() else nan2
        return float(lo) * scale, float(hi) * scale

    return Fit(horizon_s, sigma_bp, d, ci(bt[:, 1]), a / sigma_bp, ci(bt[:, 0], 1 / sigma_bp),
               a_half / sigma_bp, ci(bt[:, 2], 1 / sigma_bp), int(use.sum()), True)


# --- simulators ---------------------------------------------------------------------------
def synthetic_simulator(y: float, delta: float, sigma_bp: float, volume: int, *,
                        pairs: int = 64, noise_bp: float = 0.5, horizon_s: float = 10.0,
                        step_s: float = 0.5, decay_s: float | None = None) -> PairedSimulator:
    """Known-answer simulator: the no-order mid is a random walk with volatility sigma_bp over
    `horizon_s`, and the order adds Y sigma (Q/V)^delta bp from t = 0 on (decaying with
    time constant decay_s if given), plus independent paired noise of noise_bp."""
    t = np.arange(0, horizon_s + 1e-9, step_s)

    def sim(side: int, size: int, seed: int) -> PairedPaths:
        rng = np.random.default_rng(seed)
        steps = rng.normal(0, sigma_bp * np.sqrt(step_s / horizon_s), (pairs, len(t)))
        steps[:, 0] = 0
        base = np.cumsum(steps, axis=1)
        peak = y * sigma_bp * (size / volume) ** delta
        shape = np.ones_like(t) if decay_s is None else np.exp(-t / decay_s)
        imp = peak * shape[None, :] + rng.normal(0, noise_bp, (pairs, len(t)))
        return PairedPaths(t, imp, base, np.full(pairs, size))

    return sim


def model_simulator(model: EventGPT, tok: Tokenizer, prompt: np.ndarray, book: Book,
                    start_ts: int, *, delay_ns: int, after_ns: int, pairs: int,
                    mask: str = "full", temperature: float = 1.0, step_ns: int = 100_000_000,
                    limit_ticks: int | None = None, max_tokens: int = 2_000_000,
                    prompt_spread: np.ndarray | None = None,
                    history_ts: np.ndarray | None = None) -> PairedSimulator:
    """EventGPT as a PairedSimulator: `pairs` streams from the prompt and book, the order at
    start + delay_ns, measured until after_ns past it. The order is a market order, or with
    limit_ticks a limit order that many ticks through the opposite best of the start book.
    prompt_spread and history_ts are the spread and activity inputs (see `rollout`)."""

    def sim(side: int, size: int, seed: int) -> PairedPaths:
        t_order = start_ts + delay_ns
        price = None
        if limit_ticks is not None:
            opp = book.best_ask() if side == BID else book.best_bid()
            assert opp is not None
            price = opp + limit_ticks * tok.tick * (1 if side == BID else -1)
        o = Order(side, size, t_order, price)
        r = rollout(model, tok, prompt, book, start_ts, delay_ns + after_ns, pairs, seed,
                    temperature=temperature, mask=mask, order=o, max_tokens=max_tokens,
                    prompt_spread=prompt_spread, history_ts=history_ts)
        both = [(b.sim, f.sim, f.fill) for b, f in zip(r.base, r.order, strict=True)
                if f is not None]
        return _paired_paths(both, o.sign, t_order, after_ns, step_ns, tok.tick)

    return sim


def _paired_paths(both: Sequence[tuple[Simulator, Simulator, Fill | None]], sign: int,
                  t_order: int, after_ns: int, step_ns: int, tick: int) -> PairedPaths:
    """PairedPaths from (base, order arm, fill) per pair, on a grid from the order's time."""
    g = grid(t_order, t_order + after_ns, step_ns)
    if not both:
        nan = np.full((0, len(g)), np.nan)
        return PairedPaths((g - t_order) / 1e9, nan, nan, np.zeros(0))
    bp = [book_path(b.events(), g) for b, _, _ in both]
    op = [book_path(o.events(), g) for _, o, _ in both]
    imp = paired_impact(bp, op, sign, tick)
    b = np.stack([p.mid2 for p in bp]).astype(np.float64)
    b[b < 0] = np.nan
    move = (b - b[:, :1]) / b[:, :1] * 1e4
    filled = np.array([f.filled if f else 0 for _, _, f in both], dtype=np.float64)
    jump = np.array([sign * (f.mid2_after - f.mid2_before) / 2 / tick
                     if f and f.mid2_before is not None and f.mid2_after is not None else np.nan
                     for _, _, f in both])
    levels = np.array([f.levels_hit if f else np.nan for _, _, f in both], dtype=np.float64)
    return PairedPaths((g - t_order) / 1e9, imp.bp, move, filled, imp.ticks, jump, levels)


def hawkes_simulator(hk: HawkesBaseline, tok: Tokenizer, book: Book, start_ts: int, *,
                     delay_ns: int, after_ns: int, pairs: int, mask: str = "none",
                     step_ns: int = 100_000_000) -> PairedSimulator:
    """The Hawkes baseline as a PairedSimulator. Each pair decodes one Hawkes token stream
    from the start book; the order arm forks when simulated time first reaches the order's
    time (as in `rollout`), takes the order, and then decodes the same remaining tokens.
    Arrivals and marks don't depend on the book, so any impact comes only from the order's
    own updates and from marks being placed relative to the moved best prices: the
    no-reaction reference for the model. mask: how far-bin prices are resolved (Simulator);
    with "none" both arms draw the same random numbers, so their message times match."""

    def sim(side: int, size: int, seed: int) -> PairedPaths:
        t_order = start_ts + delay_ns
        end = t_order + after_ns
        o = Order(side, size, t_order)
        rng = np.random.default_rng(seed)
        both: list[tuple[Simulator, Simulator, Fill | None]] = []
        for i in range(pairs):
            toks = hk.generate((end - start_ts) / 1e9 + 5, rng)
            base, arm, fill = hawkes_pair(toks, tok, book, start_ts, o, end,
                                          seed=seed * 7919 + i, mask=mask)
            if arm is not None:
                both.append((base, arm, fill))
        return _paired_paths(both, o.sign, t_order, after_ns, step_ns, tok.tick)

    return sim


def hawkes_pair(tokens: np.ndarray, tok: Tokenizer, book: Book, start_ts: int, order: Order,
                end_ns: int, *, seed: int, mask: str = "none"
                ) -> tuple[Simulator, Simulator | None, Fill | None]:
    """Decode one token stream twice: the base arm, and the order arm that forks when
    simulated time first reaches order.ts_ns, takes the order, then decodes the same
    remaining tokens. Both stop once past end_ns. (None, None) for the arm and fill if the
    stream never reaches the order's time."""
    base = _Sim(tok, copy.deepcopy(book), start_ts, seed=seed, mask=mask)
    arm: _Sim | None = None
    fill: Fill | None = None
    for row in tokens.reshape(-1, tok.tokens_per_event):
        base.step(row)
        if arm is not None:
            arm.step(row)
        elif base.ts >= order.ts_ns:
            arm = copy.deepcopy(base)
            _, _, fill = arm.apply_order(order, max(order.ts_ns, base.ts + 1))
        if base.ts >= end_ns:
            break
    return base, arm, fill
