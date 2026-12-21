#!/usr/bin/env bash
set -u
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
for arm in base384 dynamic_gate postnorm silu dual; do
  for seed in 0 1 2; do
    out="mesures/arm_${arm}_s${seed}.json"
    if [ -f "$out" ] && python -c "import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if d.get('protocol',{}).get('steps')==400 else 1)" "$out" 2>/dev/null; then
      echo "[run_all] skip $arm s$seed (existe, 400 pas)"
      continue
    fi
    echo "[run_all] START $arm s$seed $(date +%H:%M:%S)"
    start=$(date +%s)
    python -u src/train_sprint.py --arm "$arm" --seed "$seed" --steps 400
    rc=$?
    end=$(date +%s)
    echo "[run_all] END $arm s$seed rc=$rc wall=$((end-start))s $(date +%H:%M:%S)"
  done
done
echo "[run_all] ALL DONE $(date +%H:%M:%S)"
