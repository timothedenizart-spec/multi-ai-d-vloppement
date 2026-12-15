#!/usr/bin/env bash
# Passe 2 : 3 bras x 3 graines, 4000 pas, un seul run lourd à la fois.
set -u
cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python
mkdir -p results/logs
for arm in base placebo read4; do
  for seed in 1234 2345 3456; do
    echo "=== $arm seed $seed $(date +%H:%M:%S) ===" | tee -a results/logs/run2.log
    $PY -m experiments.train_lm --arm "$arm" --seed "$seed" --steps 4000 \
        --seqlen 96 --threads 2 >> "results/logs/train_${arm}_${seed}.log" 2>&1
    tail -1 "results/logs/train_${arm}_${seed}.log" | tee -a results/logs/run2.log
  done
done
for arm in base placebo read4; do
  for seed in 1234 2345 3456; do
    $PY -m experiments.decision --arm "$arm" --seed "$seed" --threads 2 \
        >> results/logs/decision.log 2>&1
  done
done
echo "=== FIN $(date +%H:%M:%S) ===" | tee -a results/logs/run2.log
