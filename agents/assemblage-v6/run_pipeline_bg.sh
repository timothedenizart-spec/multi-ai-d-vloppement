#!/usr/bin/env bash
# Enchaîne les étapes v6 après la fin des socles 5..9 (lancé en arrière-plan).
set -uo pipefail
cd /workspace/chats/987855f051dde9c959a7ec0d/common_repo/agents/assemblage-v6
PY=/workspace/chats/987855f051dde9c959a7ec0d/.venv/bin/python
while [ ! -f work/logs/base_done.flag ]; do sleep 5; done
echo "BASES_DONE $(date -u +%FT%TZ)"
"$PY" -u src/eval_ext_v5.py --arms ctrl,b,d --seeds 0,1,2,3,4 --skip-existing
echo "EXT_V5_DONE $(date -u +%FT%TZ)"
"$PY" -u src/train_v6.py --arms b,d,ctrl --seeds 5,6,7,8,9 --threads 1 --max-procs 5 --skip-existing
echo "TASK1_DONE $(date -u +%FT%TZ)"
"$PY" -u src/train_v6.py --arms d_nokey,d_nomem,d_mlp --seeds 0,1,2 --threads 1 --max-procs 5 --skip-existing
echo "TASK2A_DONE $(date -u +%FT%TZ)"
"$PY" -u src/train_v6.py --arms w8,w96,w384 --seeds 0,1,2 --threads 1 --max-procs 5 --skip-existing
echo "TASK2B_DONE $(date -u +%FT%TZ)"
"$PY" -u src/extend_frozen.py --arms b,d --seeds 0,1,2 --extra-steps 1200 --points 200,400,800,1200 --max-procs 6 --skip-existing
echo "TASK3_DONE $(date -u +%FT%TZ)"
"$PY" -u src/aggregate_v6.py
echo "PIPELINE_DONE $(date -u +%FT%TZ)"
