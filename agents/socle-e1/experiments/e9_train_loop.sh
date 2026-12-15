#!/usr/bin/env bash
set -u
mkdir -p results/e9_runs
for seed in 0 1; do
  for chunk in 1 2 3 4; do
    echo "=== seed $seed chunk $chunk $(date -Is) ==="
    PYTHONPATH=. OMP_NUM_THREADS=2 .venv/bin/python experiments/e9_langue.py \
      --stage train --seed "$seed" --minutes 15 --resume --run "bpe_oov_s$seed"
    reason=$(PYTHONPATH=. .venv/bin/python - <<PY
import csv
rows=[r for r in csv.DictReader(open('results/e9_runs.csv')) if r['run']=='bpe_oov_s$seed']
print(rows[-1]['stop_reason'] if rows else 'none')
PY
)
    echo "seed $seed chunk $chunk stop_reason=$reason"
    if [ "$reason" = "early" ]; then break; fi
  done
done
echo "=== all done $(date -Is) ==="
