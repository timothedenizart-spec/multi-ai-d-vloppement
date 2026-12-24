#!/usr/bin/env bash
# Lance un run de protocole complet, mais seulement quand aucun autre python ne tourne.
# Un seul run lourd à la fois, 1 thread. Ne tue jamais de processus.
# Usage : bash src/run_full.sh <arm> <seed> [max_seconds]
set -u
cd "$(dirname "$0")/.."
ARM="$1"
SEED="$2"
LIMIT="${3:-1500}"
mkdir -p work/logs
LOG="work/logs/full_${ARM}_s${SEED}.log"

count_python() {
  tasklist.exe /FI "IMAGENAME eq python.exe" /NH 2>/dev/null | grep -ci "python.exe"
}

while true; do
  N=$(count_python)
  if [ "${N:-0}" = "0" ]; then
    break
  fi
  echo "[run_full] $(date +%H:%M:%S) autres python actifs: $N, attente" >> work/logs/run_full_wait.log
  sleep 1
done

echo "[run_full] $(date +%H:%M:%S) lancement $ARM s$SEED (limite ${LIMIT}s)" >> work/logs/run_full_wait.log
env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 \
  python src/train_full.py --arm "$ARM" --seed "$SEED" --max-seconds "$LIMIT" > "$LOG" 2>&1
RC=$?
echo "[run_full] $(date +%H:%M:%S) fin $ARM s$SEED rc=$RC" >> work/logs/run_full_wait.log
exit $RC
