#!/usr/bin/env bash
# Lance LAWA graines 0,1,2 un run à la fois, seulement quand aucun autre
# processus python ne tourne. Ne tue aucun processus.
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
PS="$ROOT/../tmp_check_procs.ps1"
LOG="${1:-/tmp/lawa_veille.log}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0

wait_free() {
  local tries=0
  while [ $tries -lt 3000 ]; do
    local out
    out=$(powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$PS" 2>/dev/null | tr -d '\r')
    if [ -z "$out" ]; then
      sleep 3
      out=$(powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$PS" 2>/dev/null | tr -d '\r')
      if [ -z "$out" ]; then return 0; fi
    fi
    tries=$((tries+1))
    sleep 10
  done
  return 1
}

exec > "$LOG" 2>&1
echo "[lawa] debut $(date '+%F %T')"
for seed in 0 1 2; do
  echo "[lawa] attente machine libre pour seed $seed $(date '+%F %T')"
  if ! wait_free; then echo "[lawa] machine jamais libre, arret seed $seed"; exit 2; fi
  echo "[lawa] machine libre, lancement seed $seed $(date '+%F %T')"
  ( cd "$HERE" && python src/mesurer_lawa.py --single --seed "$seed" --out-dir "$HERE/mesures" )
  rc=$?
  echo "[lawa] seed $seed rc=$rc $(date '+%F %T')"
  if [ $rc -ne 0 ]; then echo "[lawa] arret sur echec seed $seed"; exit $rc; fi
done
( cd "$HERE" && python src/mesurer_lawa.py --aggregate-only --seeds 0,1,2 --out-dir "$HERE/mesures" )
echo "[lawa] agregation rc=$? $(date '+%F %T')"
echo "[lawa] fin"
