#!/usr/bin/env bash
# Lot final local : axone (3 graines) + ablation noaux (3 graines), 6 processus.
set -uo pipefail
cd "$(dirname "$0")"
OUT=../../../work/logs
LOG="$OUT/final_batch.log"
mkdir -p "$OUT"
echo "[$(date +%T)] START final batch" >> "$LOG"
for arm in axone axone_noaux; do
  for s in 0 1 2; do
    echo "[$(date +%T)] start ${arm}_s${s}" >> "$LOG"
    python -u src/train_arms.py --arm "$arm" --seed "$s" --skip-existing \
      > "$OUT/train_${arm}_s${s}.out" 2>&1 &
  done
done
wait
echo "[$(date +%T)] FINAL_BATCH_DONE" >> "$LOG"
