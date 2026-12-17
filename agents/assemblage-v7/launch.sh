#!/usr/bin/env bash
# Pipeline v7 reproductible : d_mlp384 vs contrôle (10 graines), factoriel clé x CE_key (3 graines),
# prolongation gelée 800->4000 (3 graines), largeur 512 (3 graines).
set -euo pipefail
cd "$(dirname "$0")"
PY="${PY:-python}"

# 1) Étiquettes de tâche (déciles) depuis assets/task_labels_v3.json (si absentes)
"$PY" - <<'EOF'
import json, numpy as np
from pathlib import Path
p = Path("work/task_labels.npy")
if not p.exists():
    d = json.load(open("assets/task_labels_v3.json", encoding="utf-8"))
    np.save(p, np.asarray(d["labels"], dtype=np.int64))
    print("écrit work/task_labels.npy", len(d["labels"]))
EOF

# 2) Socles 0..9 (2800 pas), puis bras (ordre B), puis prolongation gelée : 4 processus max
"$PY" -u src/orchestrator.py --phases bases,task1,task2,task4,ext --max-procs 4

# 3) Agrégats et tests appariés
"$PY" src/aggregate_v7.py
