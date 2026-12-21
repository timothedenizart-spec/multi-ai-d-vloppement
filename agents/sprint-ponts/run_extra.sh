#!/usr/bin/env bash
set -u
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
for arm in base384 postnorm dual; do
  for seed in 3 4 5; do
    out="mesures/arm_${arm}_s${seed}.json"
    if [ -f "$out" ] && python -c "import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if d.get('protocol',{}).get('steps')==400 else 1)" "$out" 2>/dev/null; then
      echo "[run_extra] skip $arm s$seed (existe)"; continue
    fi
    echo "[run_extra] START $arm s$seed $(date +%H:%M:%S)"
    start=$(date +%s)
    python -u src/train_sprint.py --arm "$arm" --seed "$seed" --steps 400
    rc=$?
    echo "[run_extra] END $arm s$seed rc=$rc wall=$(( $(date +%s)-start ))s $(date +%H:%M:%S)"
  done
done
echo "[run_extra] ALL DONE $(date +%H:%M:%S)"
