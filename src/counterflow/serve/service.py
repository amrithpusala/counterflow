"""POST /simulate without the web layer: request -> rollout -> paths -> response."""

from __future__ import annotations

from dataclasses import asdict

import numpy as np
import polars as pl
from opentelemetry import trace

from counterflow.book import ASK, BID, Book, replay
from counterflow.paths import BookPath, book_path, grid, mean_se, paired_impact
from counterflow.rollout import Order, RolloutResult, Stream, rollout, snapshot_frame
from counterflow.serve.config import Settings
from counterflow.serve.schemas import (
    ArmOut,
    Event,
    FillOut,
    ImpactOut,
    Meta,
    SimulateRequest,
    SimulateResponse,
)
from counterflow.serve.store import LoadedModel


class RequestError(ValueError):
    """A request the schema accepts but this model or these limits can't serve (HTTP 422)."""


def _side(s: str) -> int:
    return BID if s == "bid" else ASK


def _events_frame(req: SimulateRequest) -> pl.DataFrame:
    rows: dict[str, list[int]] = {k: [] for k in ("side", "flags", "price", "size",
                                                   "exchange_ts_ns")}
    first = True
    for name, levels in (("bid", req.book.bids), ("ask", req.book.asks)):
        for lv in levels:
            for k, v in zip(rows, (_side(name), 1 | (4 if first else 0), lv.price, lv.size,
                                   req.book.ts_ns), strict=True):
                rows[k].append(v)
            first = False
    for u in req.updates:
        for k, v in zip(rows, (_side(u.side), 0, u.price, u.size, u.ts_ns), strict=True):
            rows[k].append(v)
    return pl.DataFrame(rows, schema={k: pl.Int64 for k in rows})


def _check(req: SimulateRequest, lm: LoadedModel, s: Settings) -> None:
    tick = lm.tok.tick
    if req.n_streams > s.max_streams:
        raise RequestError(f"n_streams is limited to {s.max_streams}")
    if req.horizon_s > s.max_horizon_s:
        raise RequestError(f"horizon_s is limited to {s.max_horizon_s}")
    if req.horizon_s / (req.grid_ms / 1e3) > s.max_grid_points:
        raise RequestError(f"horizon_s / grid_ms is limited to {s.max_grid_points} points")
    prices = [lv.price for lv in (*req.book.bids, *req.book.asks)]
    prices += [u.price for u in req.updates]
    if req.order is not None and req.order.price is not None:
        prices.append(req.order.price)
    off = [p for p in prices if p % tick]
    if off:
        raise RequestError(f"price {off[0]} is not on the model's tick grid ({tick})")


def _arm(streams: list[Stream], paths: list[BookPath], start_mid2: int, tick: int,
         include_events: bool, max_events: int) -> ArmOut:
    mid2 = np.stack([p.mid2 for p in paths]).astype(np.float64)
    spread = np.stack([p.spread for p in paths]).astype(np.float64)
    mid2[mid2 < 0] = np.nan
    spread[spread < 0] = np.nan
    mm, _, _ = mean_se((mid2 - start_mid2) / 2 / tick)
    ms, _, _ = mean_se(spread / tick)
    stats = []
    for s in streams:
        d = asdict(s.stats) | {"invalid": s.stats.invalid()}
        if s.constraint is not None:
            d |= {f"mask_{k}": v for k, v in asdict(s.constraint).items()}
        stats.append(d)
    events = None
    truncated = False
    if include_events:
        events = []
        for s in streams:
            ev = s.sim.events()
            ev = ev.slice(s.sim.snapshot.height)  # generated events only
            if ev.height > max_events:
                truncated = True
                ev = ev.head(max_events)
            events.append([Event(side=int(r[0]), price=int(r[1]), size=int(r[2]),
                                 ts_ns=int(r[3])) for r in ev.select(
                "side", "price", "size", "exchange_ts_ns").iter_rows()])
    return ArmOut(pairs=[s.pair for s in streams],
                  mid2=[p.mid2.tolist() for p in paths],
                  spread_ticks=[np.where(p.spread < 0, -1, p.spread // tick).tolist()
                                for p in paths],
                  mean_mid_change_ticks=_opt(mm), mean_spread_ticks=_opt(ms), stats=stats,
                  events=events, events_truncated=truncated)


def _opt(x: np.ndarray) -> list[float | None]:
    return [None if not np.isfinite(v) else float(v) for v in x]


def simulate(req: SimulateRequest, lm: LoadedModel, settings: Settings,
             tracer: trace.Tracer | None = None) -> SimulateResponse:
    tr = tracer or trace.get_tracer(__name__)
    _check(req, lm, settings)
    tok, model = lm.tok, lm.model
    tick = tok.tick
    with tr.start_as_current_span("simulate.prepare") as span:
        raw = _events_frame(req)
        r = replay(raw)
        book = Book()
        for side, levels in ((BID, req.book.bids), (ASK, req.book.asks)):
            for lv in levels:
                book.apply(side, lv.price, lv.size)
        for u in req.updates:
            book.apply(_side(u.side), u.price, u.size)
        bb, ba = book.best_bid(), book.best_ask()
        if bb is None or ba is None or bb >= ba:
            raise RequestError("the book after the updates must be two-sided and uncrossed")
        start_ts = req.updates[-1].ts_ns if req.updates else req.book.ts_ns
        cold = r.frame.height == 0
        # the prompt, and the spread and activity inputs for a model that has them
        frame = (snapshot_frame(book, start_ts, model.c.ctx // tok.tokens_per_event) if cold
                 else r.frame)
        prompt = tok.encode(frame)[-model.c.ctx :]
        prompt_spread = tok.encode_spread(frame)[-model.c.ctx :]
        history_ts = frame["ts_ns"].to_numpy()
        span.set_attribute("cold_start", cold)
        span.set_attribute("prompt_tokens", len(prompt))
    horizon_ns = round(req.horizon_s * 1e9)
    order = None
    if req.order is not None:
        order = Order(BID if req.order.side == "buy" else ASK, req.order.size,
                      start_ts + round(req.order.delay_ms * 1e6), req.order.price)
    with tr.start_as_current_span("simulate.rollout") as span:
        span.set_attribute("n_streams", req.n_streams)
        span.set_attribute("mask", req.mask)
        span.set_attribute("has_order", order is not None)
        try:
            res: RolloutResult = rollout(
                model, tok, prompt, book, start_ts, horizon_ns, req.n_streams, req.seed,
                temperature=req.temperature, mask=req.mask, order=order,
                max_tokens=settings.max_tokens, prompt_spread=prompt_spread,
                history_ts=history_ts, tracer=tr)
        except ValueError as e:
            raise RequestError(str(e)) from e
        span.set_attribute("steps", res.steps)
        span.set_attribute("truncated", res.truncated)
    with tr.start_as_current_span("simulate.summarize"):
        g = grid(start_ts, res.end_ts, round(req.grid_ms * 1e6))
        base_paths = [book_path(s.sim.events(), g) for s in res.base]
        mid0 = bb + ba
        without = _arm(res.base, base_paths, mid0, tick, req.include_events,
                       settings.max_events_out)
        with_order = fills = impact = None
        if order is not None:
            pairs = [(b, f, p) for b, f, p in zip(res.base, res.order, base_paths, strict=True)
                     if f is not None]
            fork_paths = [book_path(f.sim.events(), g) for _, f, _ in pairs]
            with_order = _arm([f for _, f, _ in pairs], fork_paths, mid0, tick,
                              req.include_events, settings.max_events_out)
            fills = [FillOut(pair=f.pair, ts_ns=f.fill.ts_ns, filled=f.fill.filled,
                             avg_price=f.fill.avg_price(), levels_hit=f.fill.levels_hit,
                             rested=f.fill.rested, tokens=f.fill.tokens)
                     for _, f, _ in pairs if f.fill is not None]
            if pairs:
                imp = paired_impact([p for _, _, p in pairs], fork_paths, order.sign, tick)
                mt, st, n = mean_se(imp.ticks)
                mb, sb, _ = mean_se(imp.bp)
                at = [order.ts_ns + round(h * 1e9) for h in req.impact_horizons_s]
                ok = [int(np.searchsorted(g, t, "right")) - 1 if t <= g[-1] else -1
                      for t in at]  # last grid time at or before each horizon
                impact = ImpactOut(
                    horizons_s=list(req.impact_horizons_s),
                    mean_ticks=[_opt(mt)[i] if i >= 0 else None for i in ok],
                    se_ticks=[_opt(st)[i] if i >= 0 else None for i in ok],
                    mean_bp=[_opt(mb)[i] if i >= 0 else None for i in ok],
                    se_bp=[_opt(sb)[i] if i >= 0 else None for i in ok],
                    n_pairs=[int(n[i]) if i >= 0 else 0 for i in ok],
                    path_mean_ticks=_opt(mt))
    return SimulateResponse(
        grid_ts_ns=g.tolist(), without_order=without, with_order=with_order, fills=fills,
        impact=impact,
        meta=Meta(model=lm.info(), start_ts_ns=start_ts, end_ts_ns=res.end_ts,
                  prompt_tokens=len(prompt), cold_start=cold, steps=res.steps,
                  seconds=res.seconds, truncated=res.truncated,
                  missed_injections=res.missed))
