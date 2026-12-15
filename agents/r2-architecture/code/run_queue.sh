#!/bin/bash
# usage: ./run_queue.sh jobs.txt   (jobs file lines: <logname>::<train.py args>)
# Runs at most $PAR (default 2) jobs at once, 1 CPU thread each.
set -u
ROOT="$(cd "$(dirname "$0")/../../../.." && pwd)"
PY="$ROOT/.venv/bin/python"
CODE="$(cd "$(dirname "$0")" && pwd)"
LOGS="$CODE/../logs"
PAR="${PAR:-2}"
mkdir -p "$LOGS"

run_one() {
  line="$1"
  name="${line%%::*}"
  args="${line#*::}"
  echo "[start $(date +%H:%M:%S)] $name"
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 0 $PY "$CODE/train.py" $args --threads 1 \
      > "$LOGS/$name.log" 2>&1
  echo "[done  $(date +%H:%M:%S)] $name rc=$?"
}
export -f run_one
export PY CODE LOGS

cat "$1" | grep -v '^#' | grep -v '^$' | xargs -d '\n' -P "$PAR" -I{} bash -c 'run_one "$@"' _ {}
