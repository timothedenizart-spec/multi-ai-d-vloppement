#!/usr/bin/env bash
set -u
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
for seed in 0 1 2 3 4 5; do
  out="mesures/arm_mlp480_s${seed}.json"
  if [ -f "$out" ]; then echo "[mlp480] skip s$seed"; continue; fi
  echo "[mlp480] START s$seed $(date +%H:%M:%S)"
  python -u src/train_sprint.py --arm mlp480 --seed "$seed" --steps 400
  echo "[mlp480] END s$seed rc=$? $(date +%H:%M:%S)"
done
echo "[mlp480] ALL DONE $(date +%H:%M:%S)"
