#!/usr/bin/env bash
# Pipeline reproductible assemblage-v2 (socle-e1 réel, ponts appris, réentraînement conjoint).
# Prérequis : venv local avec torch, numpy, psutil ; corpus socle-e1 dans work/train.txt et work/val.txt
# (git show origin/freebuff/socle-e1:agents/socle-e1/data/corpus2/train.txt > work/train.txt, idem val.txt).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PY:-python}"
cd "$HERE"
mkdir -p work/logs work/base work/full mesures
$PY src/make_tokenized.py
$PY src/swarm_v2.py
for s in 0 1 2; do
  $PY src/base_train.py --seed "$s" --steps 2800 --threads 4
done
$PY src/train_v2.py --seeds 0,1,2 --frozen-steps 400 --joint-steps 600 --threads 1
$PY src/ablate.py --seeds 0,1,2 --threads 1
$PY src/control_base.py --seeds 0,1,2 --steps 600 --lr 1.5e-3
$PY src/aggregate.py
