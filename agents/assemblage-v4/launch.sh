#!/usr/bin/env bash
# Pipeline v4 reproductible (≈25 min sur 4 cœurs : 6 enfants bras b/c + sonde).
set -euo pipefail
cd "$(dirname "$0")"
PY="${PY:-/run/lock/venv/bin/python}"

# Priorité 1 : sonde du spécialiste sur les checkpoints v3 B_frozen (3 graines)
"$PY" src/probe_spec.py

# Priorité 2 : bras b (sans spécialiste) et c (MLP dense + spécialiste dense), 3 graines
"$PY" src/train_arms.py --arms b,c --seeds 0,1,2 --threads 1

# Agrégats et tableaux
"$PY" src/aggregate_v4.py
