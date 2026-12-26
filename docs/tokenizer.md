# Event tokenizer

There are two layouts. `touch` (Phase 2, 5 tokens per event, 1,379-token vocabulary) is the default.
`mid_block` (Phase 1, 6 tokens per event, 864-token vocabulary) is kept unchanged, so the Phase 1
checkpoint still loads and can serve as the baseline. Both share the size/dt bins, the reference book
and the decoder described below. The `touch` section comes first. Everything after it describes
`mid_block`, as written for Phase 1.

## `touch` layout (Phase 2)

```
[kind] [level] [level_fine] [size] [dt]
```

| ids         | count | field        | meaning |
|-------------|------:|--------------|---------|
| 0–1         | 2     | special      | `PAD`, `BOS` |
| 2–9         | 8     | `kind`       | `2·type + side`: ADD/INC/DEC/DEL × BID/ASK |
| 10–521      | 512   | `level`      | exact touch offset `d` in [-64, 447] (one token) |
| 522–1033    | 512   | `level`      | sign × `|d| // 256` for other `|d| < 65,536` |
| 1034–1057   | 24    | `level`      | far bins, 12 per sign, same edges as `mid_block` |
| 1058–1313   | 256   | `level_fine` | `|d| mod 256` after a coarse `level` |
| 1314        | 1     | `level_fine` | `NULL`: after an exact or far `level` (forced by the grammar mask) |
| 1315–1346   | 32    | `size`       | as below |
| 1347–1378   | 32    | `dt`         | as below |

`d` is measured from the **same-side best of the reference book**: `best_bid − price` for bids and
`price − best_ask` for asks. 0 means at the touch, a positive `d` is deeper in the book, and a
negative `d` is inside the spread (or through it). Merging type and side into `kind` saves one
token per event, so a 6-minute window is 618,050 tokens instead of 741,660 (−16.7%).

**What the measurement says about `level_fine`.** Only **16.7%** of Coinbase BTC-USD events have
`d` in [-64, 447]. Measured from the touch, `|d|` is 192 ticks at p10, 2,040 at p50 and 6,210 at
p90 (ADD and DEL have a median of about 2,120; INC and DEC about 1,110). Most changes are to the
deep market-maker ladder, not near the touch, so the fine token is still needed for 83% of
events. Covering 79% with one token would need an exact range of [-64, 4096).

**Oracle (lossless) check**, `scripts/oracle.py` on the 30-minute run, decoding the real held-out
6 minutes: both layouts reproduce the best bid and ask at **100% of 6,734 messages**, with spread
p50/p90/p99 at 1 / 1 / 44.67 ticks for real and decoded alike. Repairs (touch): 1,222 snapped,
24 add collisions, 867 clipped DECs, 0 uncrossed.

The grammar is conditional at one position: `level_fine` must be `NULL` after an exact or far
`level`, and one of the 256 fine tokens after a coarse `level` (`Layout.conditional`, applied
during generation).

## `touch_opp`: inside prices from the opposite best (2026-12-26)
- **What changes:** `touch_dt` with one remap. With a reference spread of S ticks, an inside offset d in [-(S-1), -1] is encoded as -(S + d). So -1 means one tick from the *opposite* best, the price that closes a gap, at any gap width.
- **What stays:** all other offsets, including those at or through the opposite best. The remap is its own inverse (capped at 65,535 ticks), so the layout stays lossless.
- **Why:** real ADDs inside a wide spread land one tick from the opposite best 74% of the time, and mostly in gaps over 65 ticks. There, `touch_dt` needs a different coarse/fine pair for every width (`reports/spread`, "Why gaps don't close").
- **Ceiling** (`scripts/oracle.py`, run-2026-12-21): top of book identical at 100% of message ends, 0 mask violations, 0 invalid states, the same as `touch_dt`.

## Canonical event order and the book mask (Phase 2)

**Order inside a message.** `replay` reorders the events of each message (one exchange
timestamp) as DEL, DEC, INC, ADD, keeping feed order within each type. This is lossless:
no Coinbase message touches the same price twice (0 of 582,449 events on the 2026-12-21
run), so the book at every message end is unchanged. In feed order, 4,809 real ADDs (1.85%)
crossed the live book: the feed lists the new best bid before the DEL of the ask it
replaces. In canonical order there are none. A message that does touch a price twice is
left in feed order and counted (`Replay.canonical_violations`).

**Mask (`generate.LevelConstraint`, `mask="levels"` or `"full"`).** Each generated stream
keeps its live book.

- `levels`: an INC/DEC/DEL may only name a level that exists on its side.
- `full` adds two rules:
  - An ADD must name a free price strictly inside the opposite best: a bid below the best
    ask, an ask above the best bid.
  - A DEL may not remove a side's last level.

The level is measured against a reference that depends on the dt token, which comes *after*
the level tokens:

- dt = 0 keeps the current message's reference.
- dt > 0 makes the book as it is now the reference.

The first level token may be valid under either reference. The second must complete a valid
level under a reference still possible. dt is then limited to the references the level is
valid under.

A far-bin token covers a range of prices. The decoder picks an existing level in that range
for INC/DEC/DEL, and a free price that doesn't cross for ADD.

**Soundness.** No real event in canonical order falls outside either mask (`masks.py`,
checked by `scripts/oracle.py` and by `scripts/train.py` before training). So the mask never
forbids what real streams do, and the masked training loss
(`train.py --mask-loss levels`) is always finite.

**What counts as invalid** (`SimStats.invalid()`, target 0 under `full`):

- unmatched, snapped and colliding operations
- crossing ADDs
- one-sided books
- message ends with a crossed book

`dec_clipped` (a DEC at least as large as its level, halved instead) is a size repair. It is
counted separately.

# `mid_block` layout (Phase 1)

Source: `src/counterflow/tokenizer.py`. Every TickVault `BookEvent` that changes the book becomes
**6 tokens**, always in this order:

```
[type] [side] [level_hi] [level_lo] [size] [dt]
```

The vocabulary has **864 tokens**. Each field owns one contiguous id range, so a grammar mask (per
position mod 6) guarantees every sampled event decodes.

| ids       | count | field      | meaning |
|-----------|------:|------------|---------|
| 0–1       | 2     | special    | `PAD`, `BOS` (reserved; never generated) |
| 2–5       | 4     | `type`     | `ADD`, `INC`, `DEC`, `DEL` |
| 6–7       | 2     | `side`     | `BID`, `ASK` |
| 8–543     | 536   | `level_hi` | sign × coarse tick offset (256 per sign), then 12 far bins per sign |
| 544–799   | 256   | `level_lo` | fine tick offset, `|m| mod 256` (0 for far bins) |
| 800–831   | 32    | `size`     | log-quantile bin of `|size change|` |
| 832–863   | 32    | `dt`       | `dt == 0`, then 31 log-quantile bins of exchange-time delta |

## Where events come from

TickVault writes the **absolute** size resting at a price (`size == 0` deletes the level), so the event
type is derived by replaying the book (`counterflow.book.replay`) and diffing against it:

- `ADD`: the level was empty and is now non-empty
- `INC` / `DEC`: the level's size went up / down and is still non-empty
- `DEL`: the level was non-empty and is now empty

Excluded from tokenization (and counted): snapshot events, which rebuild the book after a
(re)subscribe, and no-ops, where the size didn't change or an absent level was deleted.
In the 30-minute Coinbase BTC-USD recording these are 37,557 snapshot events and 44,127 no-ops,
leaving 582,449 tokenized events.

## Reference book: the previous message, not the previous event

Coinbase stamps all events of one exchange message with the same timestamp (94.2% of events have
`dt == 0`), and **the book crosses transiently inside a message**: 16,843 per-event crossed states
in 30 minutes, versus 0 at message ends. So every event's level is measured against the
**reference book**, the book after the previous timestamp group. A message is a "timestamp group":
consecutive events with the same exchange time. Real data and decoded data use the same definition.

## `level`: signed ticks from mid, lossless to ±65,535 ticks

```
m = ceil(|2·price − (best_bid + best_ask)| / (2·tick)) · sign(price − mid)
```

With a 1-tick spread the best bid is `m = −1` and the best ask is `m = +1`. When the spread is an even
number of ticks, the mid is on the grid and gets `m = 0`. The inverse
(`price_from_tick_offset`) is exact.

`|m| < 65,536` (±$655 for BTC-USD at a $0.01 tick) is encoded **losslessly** as
`level_hi = (sign, |m| // 256)` and `level_lo = |m| % 256`. Beyond that, `level_hi` is one of 12
log-spaced far bins per sign: lower edges are 65,536, 101,870, 158,347, 246,135, 382,594,
594,706, 924,415, 1,436,917, 2,233,553, 3,471,849, 5,396,664 and 8,388,608 ticks, and the last
bin is open-ended. 2.1% of events land in far bins. When decoding, the simulator samples a
magnitude from the train values seen in that bin.

### Why lossless: the measurement that forced it

The first design used one `level` token: exact up to ±20 ticks, then 30 log bins. The check that
caught the problem was an "oracle" decode: encode the real held-out 6 minutes, decode those tokens
through the `Simulator` starting from the real book, and compare. Results (median / p90 / p99 spread
in ticks, at message ends; real is 1 / 1 / 44.65):

- 1 token, exact to ±20 ticks: 29 / 79 / 155, and the mid drifted $87 from the real path
- 1 token, exact to ±1000 ticks: 5 / 66 / 136
- level by queue rank for existing levels (a tried and rejected variant): 29 / 79 / 155
- **2 tokens, exact to ±65,535 ticks: 1 / 1 / 44.66, with the real mid path reproduced exactly**
  (same start, end, min and max)

The cause is that the Coinbase BTC-USD book is **sparse near the touch**: a market-maker ladder of
21,968-unit levels about 44 ticks apart, so the 2nd-best level is often 50–90 ticks from the 1st. An
ADD decoded a few ticks from its real price is harmless at first. Once the mid walks onto it
(BTC moved about $130 in the 6-minute window), it becomes the touch, real DELs aimed at the real
price miss it, and stale levels accumulate. The error doesn't stay local, it compounds. Sizes turned
out not to matter: with exact prices and sampled sizes the top of book matched exactly.

`tests/test_tokenizer.py::test_simulator_reproduces_real_tokens` keeps this property: decoding real
tokens must reproduce the best bid and ask at every message end.

## `size`: |size change|

`|new_size − old_size|` in fixed-point units (1e-8 BTC), for every type (for `DEL` it is the size
removed). The 31 inner edges are log-quantiles of the train sample. Coinbase sizes are clumpy (the
21,968-unit lot shows up as an edge, and so do 2× and 0.5674 BTC). Fitted edges for the Phase 1
tokenizer, in BTC:

0.00021968, 0.00043936, 0.00108916, 0.0017626, 0.00435385, 0.00435779, 0.00870411, 0.00938194,
0.01306811, 0.01632019, 0.01951712, 0.02171228, 0.02179403, 0.0385846, 0.06227234, 0.08715931,
0.17198022, 0.21208972, 0.23529401, 0.31502556, 0.34119919, 0.39962901, 0.43597718, 0.48211239,
0.56722012, 0.5674398, 0.65785558, 0.81378819, 0.9886031, 1.30000001, 1.43771586

Decoding samples a value from up to 512 train values in the same bin. A decoded `DEC` that would
empty the level halves it instead (only `DEL` removes levels). This is counted in
`SimStats.dec_clipped`.

## `dt`: exchange-time delta to the previous event

Token 0 is `dt == 0` (same message). The remaining 31 bins are log-quantiles of positive deltas.
Fitted inner edges, in ms: 20.78, 26.2, 30.39, 33.8, 36.92, 39.54, 41.75, 43.51, 45.06, 46.4, 47.43,
48.25, 48.94, 49.55, 50.09, 50.66, 51.27, 52.03, 52.99, 54.15, 55.57, 57.3, 59.52, 62.07, 65.04,
68.53, 72.75, 77.0, 86.98, 105.78. Coinbase publishes on a fairly regular ~50 ms cadence, which is
why the edges bunch up there.

## Decoding (`Simulator`)

The `Simulator` turns tokens into TickVault-style events against a live book. It is used for model
samples, Hawkes samples and the oracle alike. Generated streams can be inconsistent with the book,
and every repair is counted in `SimStats` and reported:

- `snapped`: an `INC`/`DEC`/`DEL` names a price with no level, so it is applied to the nearest
  level on that side
- `add_collisions`: an `ADD` names a price that already has a level, so it is applied as an
  increase
- `uncrossed`: a message ends with the book crossed (real books never do), so the side that
  crossed last takes out the levels it went through. These are written as explicit `DEL`s, the
  same way TickVault writes Kraken's depth-truncation deletes.
- `dec_clipped`: see `size` above

The decoded stream starts with a snapshot of the starting book, so `counterflow.book.replay`
rebuilds the same book.

## Known limits

- A level's position in the queue and its order count are invisible. L2 has neither.
- Trades aren't in the TickVault event stream, so a `DEL` at the touch can be a cancel or a fill.
- The vocabulary is per instrument: `tick` and the size/dt edges are fitted per feed.
