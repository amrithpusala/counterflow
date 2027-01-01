# Decisions and roadmap

## Status (2026-12-23)

`phase2` and `serve-api` (PRs #3 and #2) are on `main`. One session now owns the whole
ROADMAP. The serve-api handoff is done: PR #2 was retargeted, rebased and merged.

## Decisions

- **2026-12-23, serving branch is stacked on `phase2`.** The full book mask exists only on
  `phase2`, so `serve-api` is rebased onto it and PR #2 targets `phase2` until `phase2` lands
  on `main`, then it is retargeted (see ROADMAP 1).
- **Serving and impact evals run on CPU only** (`CF_DEVICE` accepts `cpu` or `cuda`; MPS is
  refused) while another session trains on the Mac's GPU.
- **Counterfactuals are paired.** Each stream forks at the order's time: the fork copies the
  KV-cache row, the book and the RNG state. Sampling is per-stream Gumbel-max, so the no-order
  arm is token-identical to a run without the order (tested), and `with - without` has no
  sampling noise from before the order.
- **The order is applied exactly** (integer walk of the opposite levels, any limit remainder
  rests), then its events are fed to the model as ordinary tokens. If the reference book is
  one-sided the order is applied but not tokenized (`Fill.tokens == 0`).
- **Cold start.** With no recent events, the prompt is the snapshot encoded as one message of
  ADDs. The model never saw that in training; `meta.cold_start` flags it. Send `updates`
  (recent events) for a real prompt.
- **Fidelity gate tolerance:** KS and ACF gap may rise by max(0.02, 2 noise floors), W1/std by
  10% plus 2 floors, decoder `invalid` by 10% (so 0 stays 0). Re-baseline deliberately with
  `scripts/check_fidelity.py --update` and commit it with the report.
- **Phase 1 numbers are not fixed by this work.** The gate protects what is committed, which
  includes the bad Phase 1 model rows; it stops them getting worse, not the model good.

- **2026-12-24, the activity feature stays.** A trailing 500-message mean of events per
  message, as a 32-bucket input. It barely changes the dt loss, but E is the best model on
  validation (9.54 against D's 9.65) and on the generated spread, so later runs build on it.
  Generation needs `history_ts` (the real events before the prompt) to seed it.

## ROADMAP (remaining, in order)

1. Close the generated spread. Done in part: `touch_opp` (model F, `phase2/f_opp`, 2026-12-27)
   brings the median spread to 1 tick, against E's 24-30. It still holds 1 tick only 52-68% of
   the time, the touch churns at 6-8x the real rate, and messages that start at a 1-tick spread
   are still about 2x real length, so message length is now a separate fault (`reports/spread`).
   3-window eval of F (`reports/phase2-f`, now in the fidelity baseline): spread KS 0.99 ->
   0.47, but 1 s returns (KS 0.27 -> 0.38) and vol clustering (0.70 -> 0.88) got worse: F's mid
   moves 2-3x too much and drifts up. Next fix target: the touch churn and the drift.
2. Data loader. Done (2026-12-27/28): `.seg.zst` segments are read directly, and `--data` takes
   several directories, merged by exchange time with overlaps kept once; events after a gap
   over 60 s are dropped until the next snapshot, and eval parts may not span a gap. Checked
   read-only on `~/tickvault-data/`: Coinbase BTC-USD 2026-12-25, 24 segments, 0 mismatches
   with tv-inspect, and an overlapping 2-hour merge returns the stream exactly. Open: the full
   4 days of Coinbase BTC-USD (994 MB compressed) would hold over 100M events in memory, which
   may not fit in 16 GB. Untested.
3. Docker image. Done (2026-12-29): `scripts/docker_smoke.py` builds the image, serves the tests'
   tiny run from it and calls /healthz, /model and /simulate (with and without an order): all
   200, 0 invalid states, HEALTHCHECK healthy. Image: 0.46 GB of content, 2.15 GB unpacked. A
   real Phase 2 run can't be served until `rollout.py` feeds the spread and activity inputs
   (item 4).
4. Impact eval of the real model. Done (2026-12-31): `reports/impact-f/`, model F from minute
   360 of the live recording, two sweeps (0.1-16 V and 1-100 V, 16 pairs per size and side).
   The order's own updates move the mid 55 ticks at 1 V to 430 ticks at 100 V (27 levels;
   1 bp = 471 ticks). About half of that remains at 0.5 s, and impact barely
   grows with size: at 0.5 s delta = 0.26 [0.00, 0.56], and Y at delta = 0.5 is about 0.08.
   Paired differences at 2 and 10 s are noise at 16 pairs. No KS rows, so not in the fidelity
   baseline. `rollout.py` feeds the spread and activity inputs, and the API serves model F
   (a 2 s, 2-pair request answered in 18.5 s on CPU; its 38,017 book levels are a size to plan
   the request limits of item 6 around).
5. Hawkes baseline through the same impact harness. Done (2027-01-01): `impact.hawkes_simulator`
   and `scripts/impact.py --simulator hawkes`, results in `reports/impact-f/hawkes/`. Hawkes
   never reacts to the book, yet keeps a similar share of the jump at 0.5 s (62% summed over
   sizes, model 53%): most of the give-back is mechanical (marks placed relative to the moved
   best prices). The two agree within noise at every size but 100 V, where the model keeps
   108 ticks and Hawkes 321 (difference -212 +/- 86).
6. API hardening before any public URL: auth, request-size limits, rate limiting.
7. Deploy on Modal (`docs/deploy-modal.md`). Creates a cloud resource: needs the owner.
