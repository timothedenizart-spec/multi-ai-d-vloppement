#!/usr/bin/env bash
set -u
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
for seed in 0 1 2 3 4 5; do
  out="mesures/arm_dual_postnorm_s${seed}.json"
  if [ -f "$out" ]; then echo "[run_combo] skip s$seed (existe)"; continue; fi
  echo "[run_combo] START s$seed $(date +%H:%M:%S)"
  python -u src/train_sprint.py --arm dual_postnorm --seed "$seed" --steps 400
  echo "[run_combo] END s$seed rc=$? $(date +%H:%M:%S)"
done
echo "[run_combo] ALL DONE $(date +%H:%M:%S)"
