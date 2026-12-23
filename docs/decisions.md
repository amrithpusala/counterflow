# Decisions and roadmap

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

## ROADMAP (remaining, in order)

1. **Land PR #2.** Do not merge it into `phase2`: the other session will rebase and push
   `phase2`, so merging now would conflict. Leave it open. Once `phase2` is merged to `main`,
   retarget PR #2 to `main`, rebase `serve-api` onto it (the extra Phase 1 report commit
   drops out if it is already there), and rebase-merge.
2. Build and smoke-test the Docker image (`docker build`, `docker run` with a tiny run). The
   daemon was not running when the image was written.
3. Run `scripts/impact.py` on the real Phase 2 checkpoint (CPU) once training finishes, commit
   `reports/impact-phase2/`, and add it to the fidelity baseline if it carries metrics.
4. Hawkes baseline through the same impact harness (a `PairedSimulator` for it), for the
   model-vs-baseline comparison.
5. API hardening before any public URL: auth, request-size limits, rate limiting.
6. Deploy on Modal (`docs/deploy-modal.md`). Creates a cloud resource: needs the owner.
