# Spread diagnosis and the spread feature (2026-12-23)

**Result:** the spread feature makes the generated spread 6–12× narrower, but it is still about 50–90 ticks against a real 1 tick. The bigger fault is now clear: generated messages carry about 3× too many events.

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

## Not done
- **3-window eval of D:** not run. At 3× the real event rate it costs about 2 h and would mainly measure the message-length fault.
- **Next:** fix events per message first. Candidate: a "position in message" input, like the spread feature.
