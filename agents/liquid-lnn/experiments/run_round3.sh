#!/usr/bin/env bash
# Passe 3 : effet de taille contre effet d'adaptateur. Un seul run lourd à la fois.
set -u
cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python
mkdir -p results/logs
for seed in 1234 2345 3456; do
  echo "=== wide seed $seed $(date +%H:%M:%S) ===" >> results/logs/run3.log
  $PY -m experiments.train_lm --arm base --tag wide --d-emb 86 --d-hidden 91 \
      --seed "$seed" --steps 4000 --seqlen 96 --threads 2 \
      > "results/logs/train_wide_${seed}.log" 2>&1
  tail -1 "results/logs/train_wide_${seed}.log" >> results/logs/run3.log
done
for seed in 1234 2345 3456; do
  echo "=== placebo_half seed $seed $(date +%H:%M:%S) ===" >> results/logs/run3.log
  $PY -m experiments.train_lm --arm placebo --tag placebo_half --placebo-mid 28 \
      --seed "$seed" --steps 4000 --seqlen 96 --threads 2 \
      > "results/logs/train_placebo_half_${seed}.log" 2>&1
  tail -1 "results/logs/train_placebo_half_${seed}.log" >> results/logs/run3.log
done
for tag in wide placebo_half; do
  for seed in 1234 2345 3456; do
    $PY -m experiments.decision --arm "$tag" --seed "$seed" --suffix _r3 --threads 2 \
        >> results/logs/decision_r3.log 2>&1
  done
done
echo "=== FIN $(date +%H:%M:%S) ===" >> results/logs/run3.log
