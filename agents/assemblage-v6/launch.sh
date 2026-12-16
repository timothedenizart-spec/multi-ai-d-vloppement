#!/usr/bin/env bash
# Pipeline v6 reproductible : 10 graines b vs d, ablations clé/mémoire, balayage MLP, gel prolongé.
set -euo pipefail
cd "$(dirname "$0")"
PY="${PY:-/run/lock/venv/bin/python}"

# Test externe v6 (depuis val.txt, sans fuite train→test)
"$PY" src/build_test_ext.py

# Nouveaux socles 5..9 (2800 pas)
for s in 5 6 7 8 9; do
  "$PY" src/base_train.py --seed "$s" --threads 1 > "work/logs/base_s${s}.log" 2>&1 &
done
wait

# Test externe sur les checkpoints v5 (graines 0..4)
"$PY" src/eval_ext_v5.py --arms ctrl,b,d --seeds 0,1,2,3,4 --skip-existing

# Tâche 1 : nouveaux bras b, d, ctrl graines 5..9
"$PY" src/train_v6.py --arms b,d,ctrl --seeds 5,6,7,8,9 --threads 1 --max-procs 5 --skip-existing

# Tâche 2a : ablations clé/mémoire (graines 0..2)
"$PY" src/train_v6.py --arms d_nokey,d_nomem,d_mlp --seeds 0,1,2 --threads 1 --max-procs 5 --skip-existing

# Tâche 2b : balayage taille MLP (graines 0..2) — 8, 96 (±2), 384 (±2) ; 192 = bras d, 96 scalaire = bras b
"$PY" src/train_v6.py --arms w8,w96,w384 --seeds 0,1,2 --threads 1 --max-procs 5 --skip-existing

# Tâche 3 : prolongation des pas gelés (b, d ; graines 0..2)
"$PY" src/extend_frozen.py --arms b,d --seeds 0,1,2 --extra-steps 1200 --points 200,400,800,1200 --max-procs 6 --skip-existing

# Agrégats
"$PY" src/aggregate_v6.py
