#!/usr/bin/env bash
# Balayage lambda / marge autour du réglage retenu (lam=0.1, margin=0.5), 3 graines (0,1,2),
# protocole complet v7 en phases séparées. Mêmes règles : un seul run lourd à la fois,
# attente si un python externe tourne, sans jamais le tuer.
#
# Bras balayés (une valeur changée à la fois autour de (0.1, 0.5)) :
#   lam=0.05, margin=0.5  -> label anti_lam005_m050
#   lam=0.20, margin=0.5  -> label anti_lam020_m050
#   lam=0.10, margin=0.25 -> label anti_lam010_m025
#   lam=0.10, margin=1.00 -> label anti_lam010_m100
set -u
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
LOG=work/run_sweep.log
PS=check_python.ps1

wait_no_external_python() {
  local label="$1"
  while true; do
    local out pids
    out=$(powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$PS" 2>/dev/null)
    # On attend seulement les processus d'entraînement externes (train, run_all, mesurer, entrain).
    pids=$(printf '%s\n' "$out" | grep '^PID=' | grep -E 'train|run_all|mesurer|entrain' || true)
    if [ -z "$pids" ]; then
      return 0
    fi
    echo "[$(date +%H:%M:%S)] WAIT avant ${label} : python externe présent" >> "$LOG"
    sleep 5
  done
}

run_phase() {
  local seed="$1" phase="$2" label="$3" lam="$4" marg="$5"
  wait_no_external_python "${label} s${seed} ${phase}"
  echo "=== START ${label} s${seed} ${phase} $(date +%H:%M:%S) ===" >> "$LOG"
  python src/train_v7full.py --arm anti --seed "$seed" --phase "$phase" \
      --label "$label" --lam "$lam" --margin "$marg" >> "$LOG" 2>&1
  local rc=$?
  echo "=== END ${label} s${seed} ${phase} rc=${rc} $(date +%H:%M:%S) ===" >> "$LOG"
}

for spec in "anti_lam005_m050 0.05 0.5" "anti_lam020_m050 0.20 0.5" \
            "anti_lam010_m025 0.10 0.25" "anti_lam010_m100 0.10 1.0"; do
  set -- $spec
  label="$1"; lam="$2"; marg="$3"
  for s in 0 1 2; do
    if [ ! -f "mesures/v7full_${label}_s${s}.json" ]; then
      run_phase "$s" joint "$label" "$lam" "$marg"
      run_phase "$s" frozen "$label" "$lam" "$marg"
    fi
  done
done
echo ALL_DONE >> "$LOG"
