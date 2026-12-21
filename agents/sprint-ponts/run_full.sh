#!/usr/bin/env bash
set -u
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
for seed in 0 1 2; do
  out="mesures/full_dual_s${seed}.json"
  if [ -f "$out" ]; then echo "[run_full] skip s$seed (existe)"; continue; fi
  echo "[run_full] START s$seed $(date +%H:%M:%S)"
  python -u src/train_full.py --arm dual --seed "$seed"
  echo "[run_full] END s$seed rc=$? $(date +%H:%M:%S)"
done
echo "[run_full] ALL DONE $(date +%H:%M:%S)"
