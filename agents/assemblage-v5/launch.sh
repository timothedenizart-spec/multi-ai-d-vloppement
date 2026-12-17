#!/usr/bin/env bash
# Pipeline v5 reproductible (5 graines x 3 bras : contrôle socle seul, b MLP seul, d MLP dense seul).
set -euo pipefail
cd "$(dirname "$0")"
PY="${PY:-/run/lock/venv/bin/python}"

"$PY" src/train_v5.py --arms b,d,ctrl --seeds 0,1,2,3,4 --threads 1 --max-procs 6
"$PY" src/aggregate_v5.py
