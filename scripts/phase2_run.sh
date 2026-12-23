#!/usr/bin/env bash
# Phase 2 end to end, unattended: wait for the recorder, verify the data, train the A/B pair
# and the ~9M model, evaluate on three held-out windows, render tables into $REP.
#
#   scripts/phase2_run.sh RECORDER_PID
#
# Every size and window is a variable so the same script can be smoke-tested on short data.
set -euo pipefail
cd "$(dirname "$0")/.."

PID=${1:-}
DATA=${DATA:-$HOME/counterflow-data/live}
RUNS=${RUNS:-$HOME/counterflow/runs/phase2}
REP=${REP:-reports/phase2}
TV=${TV:-$HOME/tickvault/build/release/apps/tv-recorder/tv-inspect}
FIT_END=${FIT_END:-360}        # minutes: train = fit = [0, FIT_END)
VAL_END=${VAL_END:-390}        # val = [FIT_END, VAL_END): checkpoint selection only
WINDOWS=${WINDOWS:-"390 420 450"}  # start minute of each held-out window
HORIZON=${HORIZON:-360}        # seconds generated per window
STREAMS=${STREAMS:-2}
AB_STEPS=${AB_STEPS:-2000}
BIG_STEPS=${BIG_STEPS:-6000}
EVAL_EVERY=${EVAL_EVERY:-250}
BIG_ARGS=${BIG_ARGS:-"--d-model 384 --layers 5 --heads 6"}
SMALL_ARGS=${SMALL_ARGS:-"--d-model 256 --layers 4 --heads 4"}

log() { echo "[$(date -u +%H:%M:%S)] $*"; }
mkdir -p "$REP" "$RUNS"

if [[ -n "$PID" ]]; then
  log "waiting for recorder pid $PID"
  while kill -0 "$PID" 2>/dev/null; do sleep 30; done
  log "recorder exited"
fi

log "tv-inspect"
"$TV" "$DATA" > "$REP/tv-inspect.txt"
bad=$(grep -vc '^ok' "$REP/tv-inspect.txt" || true)
log "tv-inspect: $(grep -c '^ok' "$REP/tv-inspect.txt") ok, $bad other lines"
log "verify_reader"
uv run python scripts/verify_reader.py "$DATA" --tv-inspect "$TV" > "$REP/verify_reader.txt" 2>&1 \
  || { log "verify_reader FAILED"; tail -5 "$REP/verify_reader.txt"; exit 1; }
tail -2 "$REP/verify_reader.txt"

last=$(echo "$WINDOWS" | awk '{print $NF}')
need=$(( last + (HORIZON + 59) / 60 ))
span=$(uv run python - "$DATA" <<'EOF'
import sys
from counterflow.data import load_events
e = load_events(sys.argv[1], "coinbase", "BTC-USD")["exchange_ts_ns"]
print(int((e.max() - e.min()) / 60e9))
EOF
)
log "Coinbase BTC-USD spans $span min; windows need $need"
(( span >= need )) || { log "recording too short for the windows"; exit 1; }

TRAIN_PARTS="{\"train\":[0,$FIT_END],\"fit\":[0,$FIT_END],\"val\":[$FIT_END,$VAL_END]}"
train() {  # name layout steps mask extra-args
  local name=$1 layout=$2 steps=$3 mask=$4; shift 4
  log "train $name ($layout, $steps steps, mask-loss $mask)"
  # shellcheck disable=SC2086
  uv run python scripts/train.py --data "$DATA" --out "$RUNS/$name" --parts "$TRAIN_PARTS" \
    --layout "$layout" --steps "$steps" --eval-every "$EVAL_EVERY" --mask-loss "$mask" "$@" \
    > "$RUNS/$name.log" 2>&1 || { log "train $name FAILED"; tail -20 "$RUNS/$name.log"; exit 1; }
  grep -E '^masks|^model:|\*$' "$RUNS/$name.log" | tail -4
}
# shellcheck disable=SC2086
train a_mid_block mid_block "$AB_STEPS" none $SMALL_ARGS
# shellcheck disable=SC2086
train b_touch_dt touch_dt "$AB_STEPS" none $SMALL_ARGS
# shellcheck disable=SC2086
train c_touch_dt_9m touch_dt "$BIG_STEPS" levels $BIG_ARGS
uv run python scripts/ab_table.py "$RUNS/a_mid_block" "$RUNS/b_touch_dt" "$RUNS/c_touch_dt_9m" \
  > "$REP/training.md"
for r in a_mid_block b_touch_dt c_touch_dt_9m; do
  cp "$RUNS/$r/train_summary.json" "$REP/train_summary.$r.json"
done

hmin=$(( (HORIZON + 59) / 60 ))
for T in $WINDOWS; do
  parts="{\"train\":[0,$T],\"floor\":[$((T - hmin)),$T],\"test\":[$T,$((T + hmin))]}"
  log "eval window $T: Phase 2 model"
  uv run python scripts/evaluate.py --data "$DATA" --run "$RUNS/c_touch_dt_9m" \
    --report "$REP/windows/w$T/c" --parts "$parts" --horizon "$HORIZON" --streams "$STREAMS" \
    --model-name "Phase 2 model (9.4M, touch_dt, masked loss)" --model-modes full \
    > "$RUNS/eval_w${T}_c.log" 2>&1 || { log "eval FAILED"; tail -20 "$RUNS/eval_w${T}_c.log"; exit 1; }
  log "eval window $T: Phase 1 model rerun"
  uv run python scripts/evaluate.py --data "$DATA" --run "$RUNS/a_mid_block" --no-baselines \
    --report "$REP/windows/w$T/a" --parts "$parts" --horizon "$HORIZON" --streams "$STREAMS" \
    --model-name "Phase 1 model (3.4M, mid_block, 8 h rerun)" --model-modes full \
    > "$RUNS/eval_w${T}_a.log" 2>&1 || { log "eval FAILED"; tail -20 "$RUNS/eval_w${T}_a.log"; exit 1; }
done

c_files=() a_files=()
for T in $WINDOWS; do
  c_files+=("$REP/windows/w$T/c/results.json")
  a_files+=("$REP/windows/w$T/a/results.json")
done
uv run python scripts/report.py --concat --results "${c_files[@]}" "${a_files[@]}" > "$REP/tables.md"
log "PHASE2 DONE"
