# Spread diagnosis and the spread feature (2026-12-23)

**Result:** the spread feature makes the generated spread 6–12× narrower, but it is still about 50–90 ticks against a real 1 tick. Generated messages also carry about 3× too many events. The 2026-12-24 section below shows that this follows from the wide spread, not a separate fault.

Reproduce with `scripts/diagnose_spread.py`: 60 s from the start of held-out minute 390, 2 streams, full book mask.

## Why the spread widens
- **The real book is sparse at the cent level.** The levels just behind the touch are often 20–100 ticks apart (bid gaps at minute 390: 97, 21, 98, 49 ticks). One DEL at the touch therefore opens a wide gap.
- **Real data refills that gap at once.**
  - 98.5% of real messages end with a 1-tick spread.
  - Wide spells last 1 message on median and 3 at p90.
  - When the spread is wide, real ADDs inside the gap sit halfway across it on median, and 24% land within 1 tick of the opposite best.
- **The Phase 2 model (C) does not refill.**
  - Its inside-gap ADDs sit 17–23% of the way across, near their own best.
  - None land within 1 tick of the opposite best.
- **Cause:** C's inputs are offsets from its own best, so it cannot tell a 1-tick book from a 500-tick gap.

## Fix: the reference spread as an input (model D)
- Each token gets an embedding of its event's reference spread: 12 buckets, log2 of the spread in ticks.
- With dt first, the reference book is known as soon as dt is sampled. Generation then feeds the same value training computes, and a test checks that against replay.
- D warm-starts from C with the embedding at zero, then trains 2,000 steps at lr 3e-4 (1.6 h on MPS).
- Validation: 9.65 bits/event, against 9.82 for C (unmasked: 12.88 against 13.08).

| 60 s, minute 390 | events/s | events/message | spread p50 / p90 (ticks) | DELs at touch/s | ADDs inside spread/s |
|---|---|---|---|---|---|
| real | 183 | 10.0 | 1 / 1 | 0.7 | 2.3 |
| C, stream 0 / 1 | 446 / 413 | 23.4 / 21.4 | 575 / 1152, 655 / 2751 | 3.2 / 3.2 | 10.7 / 9.8 |
| D, stream 0 / 1 | 658 / 517 | 33.9 / 26.9 | 93 / 654, 52 / 251 | 8.1 / 5.0 | 20.0 / 11.5 |

- **Spread:** in C it grows steadily, reaching 1,607 and 4,061 ticks by 60 s. In D it rises and comes back down: one stream fell from 821 ticks to 8.
- **Event rate:** messages per second are about right (D 19.4, real 18.3). Events per message are 3× too high, and D is worse than C on this. Every rate near the touch scales with it, so the excess also drives the widening.

## Generation speed
- **What changed:**
  - The KV cache stores pre-rotated keys in a ring buffer.
  - The book keeps a numpy copy of each side, so the mask no longer copies every level per event.
  - A DEC may no longer target a 1-unit level.
- **Speed:** generation runs at 448 steps/s with 2 streams (422 with the spread feature), against 245 before.
- **Per window:** at C's eval event rate, a 6-minute window takes about 31 min instead of 56.
- **Model step alone:** at 8 streams it runs 5× faster (75 → 376 steps/s).

## Events per message (2026-12-24)
**Result:** the excess comes from the wide spread. Two explanations were tested and ruled out, and the activity feature built for the second one helps only a little.

Reproduce with `scripts/diagnose_msglen.py --run <run> --diag <diagnose_spread output>` (`msglen_e_activity.json`). The exact-recompute row is `--run d_spread --exact-seconds 15`.

- **The 3× was partly my benchmark.** Real events per message fall over the recording, per 30 min: 34, 28, 25, 25, 23, 22, 23, 27, 22, 21, 17, 17, 15, 15, 14, 13. The held-out window averages 14.3, and its first minute 10.0, which is the minute I compared against. Against the full 30-min window the excess is about 1.8–2.4×.
- **Ruled out: the model can't count events within a message** (the "position in message" idea). Teacher-forced on real data, its P(same message) matches the real rate at every position, e.g. 0.85 against 0.83 after 1 event and 0.93 against 0.94 after 16–31 (E, end of train).
- **Ruled out: the sliding KV cache.** Exact recompute (a full forward over the last 850 tokens at every step) still gives 26.5 and 31.6 events per message over 15 s, against 20.2 and 36.2 with the cache and 8.2 real.
- **Ruled out: the model can't see the slow regime.** Model E adds an input for it: the trailing mean size of the last 500 messages, 32 buckets, warm-started from D (2,000 steps, 59 min).
  - Validation improves to 9.54 bits/event (unmasked 12.75), but the dt loss barely moves (0.284 → 0.283).
  - On the real held-out minute, D and E are already calibrated without it: implied 10.5 and 10.6 events per message, against 10.0 real.
- **What it is:** the generated book spends most of its time with a wide spread, and real messages that start at a wide spread are long too (refills).

| messages starting at spread (ticks) | 1 | 2–19 | 20–99 | ≥ 100 |
|---|---|---|---|---|
| real, 30 min: share / mean events | 0.98 / 14.3 | 0.00 / 29.9 | 0.01 / 43.9 | 0.00 / 83.1 |
| D, stream 0 | 0.02 / 27.9 | 0.10 / 30.7 | 0.43 / 26.2 | 0.45 / 42.1 |
| E, stream 0 | 0.08 / 18.1 | 0.38 / 23.2 | 0.36 / 26.9 | 0.18 / 38.2 |

| 60 s, minute 390 | events/s | events/message | spread p50 / p90 (ticks) | DELs at touch/s | ADDs inside spread/s |
|---|---|---|---|---|---|
| real | 183 | 10.0 | 1 / 1 | 0.7 | 2.3 |
| D, stream 0 / 1 | 658 / 517 | 33.9 / 26.9 | 93 / 654, 52 / 251 | 8.1 / 5.0 | 20.0 / 11.5 |
| E, stream 0 / 1 | 517 / 566 | 26.8 / 29.6 | 24 / 166, 30 / 170 | 6.8 / 5.9 | 16.1 / 15.1 |

- **E against D:** the spread is about half as wide and messages a little shorter, but both are still far from real. E keeps the activity input because it is the best model on validation and on the spread.
- **Still open:** the generated book rarely gets back to a 1-tick spread. It adds inside the gap 7× as often as real and deletes at the touch about 9× as often.

## Why gaps don't close (2026-12-25)
**Result:** real traders close a wide gap by joining one tick from the opposite best. The model almost never does, because its encoding measures inside-gap prices from its own best.

Reproduce with `scripts/diagnose_gaps.py --diag <diagnose_spread output>` (`gaps_e_activity.json`). Positions are measured against the live book just before each event.

| ADDs inside the spread | real, 60 s | real, 30 min | E, stream 0 / 1 |
|---|---|---|---|
| count | 37 | 2,255 | 492 / 460 |
| distance across the gap, p50 (1 = opposite best) | 0.99 | 0.99 | 0.38 / 0.40 |
| exactly 1 tick from the opposite best | 81% | 74% | 1.4% / 0.7% |
| placed in a gap over 65 ticks | 81% | 72% | 74% / 72% |
| deleted again within 1 s | 38% | 48% | 85% / 83% |

| other measures | real, 60 s | real, 30 min | E, stream 0 / 1 |
|---|---|---|---|
| DELs at the touch: age of the level, p50 | 7.4 s | 4.9 s | 0.31 s / 0.32 s |
| messages ending with a wide spread | 0.5% | 1.5% | 92% / 98% |
| wide spell, p50 / p90 (messages) | 1 / 1 | 1 / 3 | 115 / 246, 287 / 396 |

- **Real:** almost every inside ADD lands at the far end of the gap, one tick from the opposite best, so the spread goes back to 1 tick within the message.
- **E:** its inside ADDs land partway across. Most are deleted again within a second, and a DEL at the touch mostly removes a level well under a second old. The model adds and deletes inside the gap without closing it.
- **Cause:** the touch layout writes an inside price as ticks from the event's own best, exactly only up to 64 ticks. Most real inside ADDs fall in gaps over 65 ticks, so "one tick from the opposite best" maps to a different token for every gap width. The spread input is a log2 bucket, too coarse to pick the exact one.
- **Fix to try:** encode inside-spread prices as ticks from the opposite best. "One tick from the opposite best" then becomes a single token whatever the gap.

## Inside prices from the opposite best (model F, 2026-12-27)
**Result:** the gap now closes most of the time: the median spread is 1 tick, against E's 24–30. Messages are still about 2.5× too long, even those that start at a 1-tick spread, so message length is now a separate fault.

Model F uses the `touch_opp` layout (docs/tokenizer.md): inside-spread prices count from the opposite best, so "one tick from the opposite best" is one token at any gap width. It is warm-started from E (`train.py --init`, which keeps E's bins and refits Hawkes and the masks), with 2,000 steps on the same split. Its tokenizer ceiling on run-2026-12-21 is unchanged: 100.0000% identical top of book over 6,734 message ends, 0 mask violations. Val is 9.43 bits/event (unmasked 12.62), against E's 9.54 (12.75), though the numbers aren't strictly comparable across layouts. Data: `diag_f_opp.json`, `gaps_f_opp.json`, `msglen_f_opp.json`, `train_summary.f_opp.json`.

| 60 s generated from the held-out start | real | E, stream 0 / 1 | F, stream 0 / 1 |
|---|---|---|---|
| spread p50 / p90 (ticks) | 1 / 1 | 24 / 166, 30 / 170 | **1 / 82, 1 / 43** |
| time at a 1-tick spread | 100% | 7% / 2% | **52% / 68%** |
| inside ADDs exactly 1 tick from the opposite best | 81% (30 min: 74%) | 1.4% / 0.7% | **22% / 21%** |
| distance across the gap, p50 | 0.99 | 0.38 / 0.40 | 0.64 / 0.67 |
| inside ADDs deleted again within 1 s | 38% (30 min: 48%) | 85% / 83% | 84% / 73% |
| messages ending with a wide spread | 0.5% (30 min: 1.5%) | 92% / 98% | 47% / 41% |
| wide spell, p50 / p90 (messages) | 1 / 1 | 115 / 246, 287 / 396 | 4 / 13, 4 / 14 |
| DELs at the touch: age of the level, p50 | 7.4 s | 0.31 s / 0.32 s | 0.38 s / 0.43 s |
| DELs at the touch per s | 0.7 | 6.8 / 5.9 | 5.9 / 4.4 |
| events per s | 183 | 517 / 566 | 530 / 449 |
| events per message | 10.0 | 26.8 / 29.6 | 27.6 / 23.6 |
| events per message, messages starting at a 1-tick spread | 9.8 (30 min: 14.3) | 18.1 / 26.4 | 22.6 / 19.9 |

- **What the layout fixed:** wide spells now last a few messages rather than hundreds, and inside ADDs land much closer to the opposite best.
- **What it didn't:** a 1-tick spread holds only 52–68% of the time; real data holds it all the time. The model still churns the touch, deleting levels under half a second old at 6–8× the real rate.
- **Message length:** a narrow spread doesn't shorten messages. Messages that start at a 1-tick spread are 20–23 events long, about 2× real, so the earlier link "long messages come from the wide spread" accounts for only part of the excess.

## Not done
- **3-window eval:** not run for D, E or F. At 3× the real event rate it costs about 2 h and would mainly measure the spread fault.
