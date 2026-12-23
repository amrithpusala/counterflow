"""Request and response bodies of POST /simulate.

Prices and sizes are integers at TickVault's fixed-point scale (1e-8): $46,000.00 is
4_600_000_000_000 and 0.5 BTC is 50_000_000. Timestamps are exchange times in ns. Only summary
statistics are floats. Fixed-point prices fit in a JSON double up to $90M, so JavaScript
clients don't lose precision.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Side = Literal["bid", "ask"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Level(_Strict):
    price: int = Field(gt=0)
    size: int = Field(gt=0)


class BookSnapshot(_Strict):
    ts_ns: int = Field(ge=0, description="exchange time of the snapshot")
    bids: list[Level] = Field(min_length=1)
    asks: list[Level] = Field(min_length=1)

    @model_validator(mode="after")
    def _check(self) -> BookSnapshot:
        for name, lv in (("bids", self.bids), ("asks", self.asks)):
            if len({x.price for x in lv}) != len(lv):
                raise ValueError(f"{name}: duplicate prices")
        if max(x.price for x in self.bids) >= min(x.price for x in self.asks):
            raise ValueError("book is crossed: best bid >= best ask")
        return self


class BookUpdate(_Strict):
    """One L2 update as TickVault records it: the absolute size now at a level (0 deletes)."""

    side: Side
    price: int = Field(gt=0)
    size: int = Field(ge=0)
    ts_ns: int = Field(ge=0)


class OrderIn(_Strict):
    side: Literal["buy", "sell"]
    size: int = Field(gt=0)
    price: int | None = Field(default=None, gt=0,
                              description="limit price; omit for a market order")
    delay_ms: float = Field(default=0.0, ge=0, description="time after the start")


class SimulateRequest(_Strict):
    book: BookSnapshot
    updates: list[BookUpdate] = Field(
        default_factory=list,
        description="updates after the snapshot, in time order. The start book is the "
                    "snapshot with them applied, and they become the model's prompt. Without "
                    "them, the prompt is the snapshot itself (a cold start).")
    horizon_s: float = Field(gt=0)
    n_streams: int = Field(default=8, ge=1)
    seed: int = Field(default=0, ge=0)
    temperature: float = Field(default=1.0, gt=0, le=5)
    mask: Literal["none", "levels", "full"] = "full"
    order: OrderIn | None = None
    grid_ms: float = Field(default=100.0, gt=0)
    impact_horizons_s: list[float] = Field(default_factory=lambda: [0.1, 1.0, 5.0, 10.0])
    include_events: bool = False

    @model_validator(mode="after")
    def _check(self) -> SimulateRequest:
        last = self.book.ts_ns
        for u in self.updates:
            if u.ts_ns < last:
                raise ValueError("updates must be in time order, after the snapshot")
            last = u.ts_ns
        if self.order is not None and self.order.delay_ms / 1e3 >= self.horizon_s:
            raise ValueError("the order must come before the horizon")
        return self


class Event(BaseModel):
    side: int  # 0 bid, 1 ask
    price: int
    size: int  # absolute size at the level after the event
    ts_ns: int


class FillOut(BaseModel):
    pair: int
    ts_ns: int
    filled: int
    avg_price: int | None
    levels_hit: int
    rested: int
    tokens: int


class ArmOut(BaseModel):
    pairs: list[int]  # stream index of each row below
    mid2: list[list[int]]  # per stream, per grid time: best bid + best ask (-1: no state)
    spread_ticks: list[list[int]]  # per stream, per grid time (-1: no state)
    mean_mid_change_ticks: list[float | None]  # per grid time, vs the start mid
    mean_spread_ticks: list[float | None]  # per grid time
    stats: list[dict[str, int]]  # decoder repairs (SimStats) and mask stats, per stream
    events: list[list[Event]] | None = None
    events_truncated: bool = False


class ImpactOut(BaseModel):
    """sign * (mid_with - mid_without), averaged over pairs. Positive = the order's way."""

    horizons_s: list[float]
    mean_ticks: list[float | None]
    se_ticks: list[float | None]
    mean_bp: list[float | None]
    se_bp: list[float | None]
    n_pairs: list[int]
    path_mean_ticks: list[float | None]  # every grid time


class Meta(BaseModel):
    model: dict[str, object]
    start_ts_ns: int
    end_ts_ns: int
    prompt_tokens: int
    cold_start: bool
    steps: int
    seconds: float
    truncated: bool
    missed_injections: int


class SimulateResponse(BaseModel):
    grid_ts_ns: list[int]
    without_order: ArmOut
    with_order: ArmOut | None
    fills: list[FillOut] | None
    impact: ImpactOut | None
    meta: Meta
