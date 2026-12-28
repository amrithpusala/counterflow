"""Why don't generated gaps close? Level lifetimes and wide-spread spells, real vs model.

uv run python scripts/diagnose_gaps.py --data ~/counterflow-data/live \
    --diag ~/counterflow/runs/diag60/e_activity

Reads the streams diagnose_spread.py saved in `--diag` and the real events of the same
span (the first `--horizon` s of held-out minute `--test-min`). For each source:
- DELs at the touch: what they remove. The level's age, and whether it was born inside
  the spread during the span, or came from the start book
- ADDs inside the spread (of the live book): how far across the gap they land (0 = at
  their own best, 1 = at the opposite best), the share exactly 1 tick from the opposite
  best, the share placed in gaps over 65 ticks (past the touch layout's exact offsets),
  and the share deleted again within 1 s
- real_30min: the real rows over the whole 30 min held-out window
- wide spells: runs of messages that end with a spread > 1 tick, their length in messages,
  and what each spell-ending message does
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from counterflow.book import ASK, BID, Book, EventType, replay
from counterflow.data import load_events, split_by_minutes


def q(x: np.ndarray, ps: tuple[int, ...] = (50, 90)) -> dict[str, float]:
    if not len(x):
        return {f"p{p}": float("nan") for p in ps} | {"n": 0}
    return {f"p{p}": float(np.percentile(x, p)) for p in ps} | {"n": len(x)}


def analyse(frame: pl.DataFrame, book0: Book, tick: int) -> dict[str, Any]:
    ts, side, price, size, typ = (frame[c].to_numpy() for c in
                                  ("ts_ns", "side", "price", "size", "type"))
    book = Book()
    for sd in (BID, ASK):
        for p, v in book0.sides[sd].items():
            book.apply(sd, int(p), int(v))
    born: dict[tuple[int, int], tuple[int, bool]] = {}  # level -> (birth ts, inside gap)
    age_l: list[float] = []
    inside_l: list[bool] = []
    del_touch_old = 0
    add_in_frac: list[float] = []
    add_in_opp: list[int] = []  # ticks from the opposite best
    add_in_gap: list[int] = []  # the spread in ticks when it was placed
    add_in_ids: list[tuple[tuple[int, int], int]] = []
    gone_at: dict[tuple[int, int], list[int]] = {}
    sp_end: list[int] = []
    last = len(ts) - 1
    for i in range(len(ts)):
        s, p, t = int(side[i]), int(price[i]), int(typ[i])
        b, a = book.best_bid(), book.best_ask()  # the live book just before this event
        if b is not None and a is not None:
            own, opp = (b, a) if s == BID else (a, b)
            into = (p - own) if s == BID else (own - p)  # > 0: inside the spread
            key = (s, p)
            if t == EventType.ADD:
                born[key] = (int(ts[i]), into > 0)
                if into > 0:
                    add_in_frac.append(into / abs(opp - own))
                    add_in_opp.append(abs(opp - p) // tick)
                    add_in_gap.append(abs(opp - own) // tick)
                    add_in_ids.append((key, int(ts[i])))
            elif t == EventType.DEL:
                gone_at.setdefault(key, []).append(int(ts[i]))
                if p == own:
                    if key in born:
                        bt, was_inside = born[key]
                        age_l.append((ts[i] - bt) / 1e9)
                        inside_l.append(was_inside)
                    else:
                        del_touch_old += 1
                born.pop(key, None)
        book.apply(s, p, int(size[i]))
        if i == last or ts[i + 1] != ts[i]:  # message end
            b, a = book.best_bid(), book.best_ask()
            sp_end.append((a - b) // tick if b is not None and a is not None else -1)
    quick = [any(t0 < g <= t0 + 10**9 for g in gone_at.get(k, [])) for k, t0 in add_in_ids]
    sp = np.asarray(sp_end)
    wide = sp > 1
    runs, k = [], 0
    for w in wide:
        if w:
            k += 1
        elif k:
            runs.append(k)
            k = 0
    if k:
        runs.append(k)
    age = np.asarray(age_l)
    ins = np.asarray(inside_l, dtype=bool)
    frac = np.asarray(add_in_frac)
    n_del = len(age) + del_touch_old
    return {
        "del_at_touch": {
            "n": n_del, "share_from_start_book": del_touch_old / max(n_del, 1),
            "share_born_inside_gap": float(ins.mean()) if len(ins) else float("nan"),
            "age_s": q(age), "age_s_born_inside": q(age[ins]),
        },
        "add_inside": {
            "n": len(frac), "frac_across": q(frac),
            "share_at_last_10pct": float((frac >= 0.9).mean()) if len(frac) else float("nan"),
            "share_deleted_within_1s": float(np.mean(quick)) if quick else float("nan"),
            "share_1tick_from_opposite": float(np.mean(np.asarray(add_in_opp) == 1))
            if add_in_opp else float("nan"),
            "share_gap_over_65": float(np.mean(np.asarray(add_in_gap) > 65))
            if add_in_gap else float("nan"),
        },
        "message_end": {"messages": len(sp), "share_wide": float(wide.mean()),
                        "spell_messages": q(np.asarray(runs), (50, 90, 99)),
                        "spread_ticks": q(sp[wide], (50, 90))},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, nargs="+", required=True,
                    help="one or more data directories, merged in exchange time")
    ap.add_argument("--diag", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None, help="default: <diag>/gaps.json")
    ap.add_argument("--test-min", type=int, default=390)
    ap.add_argument("--horizon", type=int, default=60)
    ap.add_argument("--tick", type=int, default=1_000_000)
    args = ap.parse_args()
    m = args.test_min
    split = split_by_minutes(load_events(args.data, "coinbase", "BTC-USD"),
                             {"train": (0, m), "test": (m, m + 30)})
    cut, _ = split.boundaries["test"]
    end = cut + args.horizon * 10**9
    book0 = split.book_at(cut)
    te = split.frame("test")
    res = {"real": analyse(te.filter(te["ts_ns"] < end), book0, args.tick),
           "real_30min": analyse(te, book0, args.tick)}
    for p in sorted(args.diag.glob("stream*.parquet")):
        f = replay(pl.read_parquet(p)).frame
        res[p.stem] = analyse(f.filter((f["ts_ns"] >= cut) & (f["ts_ns"] < end)), book0,
                              args.tick)
    out = args.out or args.diag / "gaps.json"
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
