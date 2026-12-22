"""Hawkes process baseline.

Coinbase stamps every event of one exchange message with the same time, so ~94% of events
have dt == 0 and event-level arrival times are degenerate. The baseline therefore models
*message* arrivals (timestamp groups) as a univariate Hawkes process with an exponential
kernel:

    lambda(t) = mu + alpha * sum_{t_i < t} exp(-beta (t - t_i))

fit by exact maximum likelihood, and simulated with Ogata thinning. Each simulated message
gets a size (events per message) drawn from the train distribution, and each event's
non-time tokens (type, side, level, size) drawn i.i.d. from the train joint distribution.
The tokens are decoded by the same Simulator as the model's, so both are scored the same way.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from counterflow.tokenizer import Layout


@dataclass
class HawkesParams:
    mu: float  # baseline intensity, 1/s
    alpha: float  # jump in intensity per event, 1/s
    beta: float  # decay rate, 1/s

    @property
    def branching(self) -> float:
        return self.alpha / self.beta


def neg_loglik(params: np.ndarray, t: np.ndarray, horizon: float) -> float:
    mu, alpha, beta = np.exp(params)
    dt = np.diff(t, prepend=t[0])
    decay = np.exp(-beta * dt)
    a = np.empty_like(t)
    acc = 0.0
    for i in range(len(t)):  # a[i] = sum_{j<i} exp(-beta (t_i - t_j))
        acc = decay[i] * acc if i else 0.0
        a[i] = acc
        acc += 1.0
    lam = mu + alpha * a
    comp = mu * horizon + (alpha / beta) * np.sum(1.0 - np.exp(-beta * (horizon - t)))
    return float(comp - np.sum(np.log(lam)))


def fit(t: np.ndarray, horizon: float | None = None) -> HawkesParams:
    """MLE on arrival times t (seconds from 0, sorted)."""
    t = np.asarray(t, dtype=np.float64)
    horizon = float(t[-1]) if horizon is None else horizon
    rate = len(t) / horizon
    best = None
    for beta0 in (1.0, 10.0, 100.0):  # multi-start: the likelihood is not convex in beta
        x0 = np.log([rate * 0.5, beta0 * 0.5, beta0])
        res = minimize(neg_loglik, x0, args=(t, horizon), method="Nelder-Mead",
                       options={"maxiter": 2000, "xatol": 1e-4, "fatol": 1e-3})
        if best is None or res.fun < best.fun:
            best = res
    assert best is not None
    mu, alpha, beta = np.exp(best.x)
    return HawkesParams(float(mu), float(alpha), float(beta))


def simulate(p: HawkesParams, horizon: float, rng: np.random.Generator) -> np.ndarray:
    """Ogata thinning. Returns arrival times in [0, horizon)."""
    out: list[float] = []
    t = 0.0
    excite = 0.0  # alpha * sum exp(-beta (t - t_i)) at time t
    while True:
        lam_bar = p.mu + excite
        w = rng.exponential(1.0 / lam_bar)
        excite *= np.exp(-p.beta * w)
        t += w
        if t >= horizon:
            break
        if rng.random() * lam_bar <= p.mu + excite:
            out.append(t)
            excite += p.alpha
    return np.asarray(out)


class HawkesBaseline:
    """Hawkes message arrivals + i.i.d. train marks, emitted as model-compatible tokens."""

    def __init__(self, params: HawkesParams, group_sizes: np.ndarray, marks: np.ndarray,
                 dt_bin_of_ns: Callable[[np.ndarray], np.ndarray], layout: Layout) -> None:
        self.params = params
        self.group_sizes = group_sizes  # events per message in train
        self.marks = marks  # (N, tokens_per_event - 1) train tokens without dt
        self.dt_bin_of_ns = dt_bin_of_ns  # ns array -> dt bin index
        self.layout = layout

    @classmethod
    def fit_tokens(cls, tokens: np.ndarray, ts_ns: np.ndarray,
                   dt_bin: Callable[[np.ndarray], np.ndarray], layout: Layout) -> HawkesBaseline:
        """tokens: (N * tokens_per_event,) train tokens; ts_ns: (N,) event exchange times."""
        ev = tokens.reshape(-1, layout.tokens_per_event)
        starts = np.flatnonzero(np.diff(ts_ns, prepend=ts_ns[0] - 1) > 0)
        group_t = (ts_ns[starts] - ts_ns[0]) / 1e9
        params = fit(group_t, horizon=(ts_ns[-1] - ts_ns[0]) / 1e9)
        sizes = np.diff(np.append(starts, len(ts_ns)))
        return cls(params, sizes, ev[:, :-1].copy(), dt_bin, layout)

    def generate(self, horizon_s: float, rng: np.random.Generator) -> np.ndarray:
        """Token stream covering horizon_s seconds, shape (M * tokens_per_event,)."""
        arrivals = simulate(self.params, horizon_s, rng)
        gaps_ns = np.diff(arrivals, prepend=0.0) * 1e9
        gaps_ns = np.maximum(gaps_ns.astype(np.int64), 1)
        n_per = rng.choice(self.group_sizes, size=len(arrivals))
        total = int(n_per.sum())
        dt0 = self.layout.dt0
        out = np.empty((total, self.layout.tokens_per_event), dtype=np.int64)
        out[:, :-1] = self.marks[rng.integers(len(self.marks), size=total)]
        dt_tok = np.full(total, dt0, dtype=np.int64)  # dt == 0 inside a message
        first = np.concatenate([[0], np.cumsum(n_per)[:-1]])
        dt_tok[first] = dt0 + self.dt_bin_of_ns(gaps_ns)
        out[:, -1] = dt_tok
        return out.reshape(-1)
