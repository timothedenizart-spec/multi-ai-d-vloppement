#!/usr/bin/env bash
# Pipeline contexte-decodage (reprenable, checkpoints sur disque).
set -uo pipefail
cd "$(dirname "$0")"
PY="${PY:-python}"
export PYTHONUTF8=1

# 1) Entraînement des 4 bras x 3 graines (ordre B, budget égal)
"$PY" -u src/train_ctx.py --arms mtp,mtp_detach,ref,ctrl --seeds 0,1,2 --max-procs 3 --skip-existing

# 2) Banc de décodage (glouton vs spec 2 passes vs roulement, 8 prompts x 48 jetons)
"$PY" -u src/decode_bench.py --seeds 0,1,2 --arms ctrl,ref,mtp,mtp_detach --skip-existing

# 3) Agrégat apparié
"$PY" -u src/aggregate_ctx.py
