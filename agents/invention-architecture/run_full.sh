#!/usr/bin/env bash
# Lancement séquentiel du protocole complet v7, phases séparées (< 5 min chacune).
# Avant CHAQUE phase : attend qu'aucun python d'un autre agent ne tourne (sans le tuer).
set -u
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
LOG=work/run_full.log
PS=check_python.ps1

wait_no_external_python() {
  local label="$1"
  while true; do
    local out
    out=$(powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$PS" 2>/dev/null)
    local pids
    # On attend seulement les processus d'entraînement externes (train, run_all, mesurer, entrain).
    pids=$(printf '%s\n' "$out" | grep '^PID=' | grep -E 'train|run_all|mesurer|entrain' || true)
    if [ -z "$pids" ]; then
      return 0
    fi
    echo "[$(date +%H:%M:%S)] WAIT avant ${label} : python externe présent -> $pids" >> "$LOG"
    sleep 5
  done
}

run_phase() {
  local arm="$1" seed="$2" phase="$3" label="$4"
  local extra="${5:-}"
  wait_no_external_python "${label} s${seed} ${phase}"
  echo "=== START ${label} s${seed} ${phase} $(date +%H:%M:%S) ===" >> "$LOG"
  # shellcheck disable=SC2086
  python src/train_v7full.py --arm "$arm" --seed "$seed" --phase "$phase" \
      --label "$label" $extra >> "$LOG" 2>&1
  local rc=$?
  echo "=== END ${label} s${seed} ${phase} rc=${rc} $(date +%H:%M:%S) ===" >> "$LOG"
}

# 1) Contrôle de fidélité : contrôle ctrl graine 0 (doit reproduire v7_ls005_s0 au bit près)
if [ ! -f mesures/v7full_ctrl_s0.json ]; then
  run_phase ctrl 0 joint ctrl
  run_phase ctrl 0 frozen ctrl
fi

# 2) Bras ANTI, graines 0..5, protocole complet v7
for s in 0 1 2 3 4 5; do
  if [ ! -f "mesures/v7full_anti_s${s}.json" ]; then
    run_phase anti "$s" joint anti "--lam 0.1 --margin 0.5"
    run_phase anti "$s" frozen anti "--lam 0.1 --margin 0.5"
  fi
done

echo ALL_DONE >> "$LOG"
