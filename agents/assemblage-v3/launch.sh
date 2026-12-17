#!/usr/bin/env bash
# Pipeline reproductible assemblage-v3 (socle-e1 réel, routage supervisé direct, attention douce 50, 5 graines).
# Prérequis : venv local avec torch, numpy, psutil ; corpus socle-e1 dans work/train.txt et work/val.txt
# (git show origin/freebuff/socle-e1:agents/socle-e1/data/corpus2/train.txt > work/train.txt, idem val.txt).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PY:-python}"
cd "$HERE"
mkdir -p work/logs work/base work/full mesures
$PY src/prepare_v3.py
$PY src/swarm_v2.py
for s in 0 1 2 3 4; do
  $PY src/base_train.py --seed "$s" --steps 2800 --threads 1
done
$PY src/train_v3.py --seeds 0,1,2,3,4 --orders A,B --frozen-steps 800 --joint-steps 600 \
  --lr-base 1.5e-3 --lr-bridge 3e-3 --aux-weight 1.0 --eval-every 100 --threads 1
$PY src/control_v3.py --seeds 0,1,2,3,4 --steps 600 --lr 1.5e-3 --threads 1
$PY src/ablate_v3.py --seeds 0,1,2,3,4 --orders A,B --threads 1
$PY src/aggregate_v3.py
