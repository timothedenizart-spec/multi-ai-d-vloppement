#!/bin/bash
# launch.sh <phase-configs.jsonl> <n_workers> <tag>
# Splits the config list round-robin over n workers, one 1-thread python each.
set -e
cd "$(dirname "$0")"
PY=/workspace/chats/17015f07acc961e153c50748/.venv/bin/python
CFG=$1; N=${2:-2}; TAG=$3
mkdir -p logs
for i in $(seq 0 $((N-1))); do
  awk -v k=$i -v n=$N 'NR%n==k' "$CFG" > "logs/${TAG}_w$i.jsonl"
  setsid nohup "$PY" run_grid.py "logs/${TAG}_w$i.jsonl" "logs/totals.csv" \
      > "logs/${TAG}_w$i.log" 2>&1 < /dev/null &
  disown
  echo "worker $i <- logs/${TAG}_w$i.jsonl ($(wc -l < logs/${TAG}_w$i.jsonl) runs)"
done
