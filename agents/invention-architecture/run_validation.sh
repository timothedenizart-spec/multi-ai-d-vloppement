#!/usr/bin/env bash
# Validation avant intégration :
# 1) ANTI lambda=0.20/marge=0.5 (3 graines) : reprise de la phase gelée depuis les
#    checkpoints joints déjà sauvés (hors dépôt), état final sauvé hors dépôt.
# 2) Contrôle ls005 (3 graines) : même protocole complet v7, graine 0 reprise depuis son
#    checkpoint joint, graines 1-2 complètes (joint puis gelé).
# 3) Évaluation val.txt Gutenberg, banc E1 copie et calibration sur chaque modèle.
# Un seul run lourd à la fois ; attente des pythons d'entraînement externes, sans tuer.
set -u
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
LOG=work/run_validation.log
PS=check_python.ps1
LABEL=anti_lam020_m050
CTRL_LABEL=ctrl_val

wait_no_external_python() {
  local label="$1"
  while true; do
    local out pids
    out=$(powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$PS" 2>/dev/null)
    pids=$(printf '%s\n' "$out" | grep '^PID=' | grep -E 'train|run_all|mesurer|entrain' || true)
    if [ -z "$pids" ]; then
      return 0
    fi
    echo "[$(date +%H:%M:%S)] WAIT avant ${label} : python externe présent" >> "$LOG"
    sleep 5
  done
}

run_step() {
  local label="$1"; shift
  wait_no_external_python "$label"
  echo "=== START ${label} $(date +%H:%M:%S) ===" >> "$LOG"
  "$@" >> "$LOG" 2>&1
  local rc=$?
  echo "=== END ${label} rc=${rc} $(date +%H:%M:%S) ===" >> "$LOG"
}

mkdir -p work/ckpt work/tmp_mesures
# Reprise du joint ctrl s0 (déjà sauvé lors du contrôle de fidélité) sous le label ctrl_val.
if [ ! -f "work/ckpt/v7full_${CTRL_LABEL}_s0_joint.pt" ] && [ -f "work/ckpt/v7full_ctrl_s0_joint.pt" ]; then
  cp "work/ckpt/v7full_ctrl_s0_joint.pt" "work/ckpt/v7full_${CTRL_LABEL}_s0_joint.pt"
fi

for s in 0 1 2; do
  if [ ! -f "work/ckpt/v7full_${LABEL}_s${s}_final.pt" ]; then
    run_step "anti ${LABEL} s${s} frozen+ckpt" \
      python src/train_v7full.py --arm anti --seed "$s" --phase frozen \
        --label "$LABEL" --lam 0.20 --margin 0.5 --out-dir work/tmp_mesures
  fi
  run_step "extra anti s${s}" python src/eval_extra.py --arm anti --seed "$s" --label "$LABEL"
done

for s in 0 1 2; do
  if [ ! -f "work/ckpt/v7full_${CTRL_LABEL}_s${s}_final.pt" ]; then
    if [ "$s" = "0" ]; then
      run_step "ctrl ${CTRL_LABEL} s0 frozen+ckpt" \
        python src/train_v7full.py --arm ctrl --seed 0 --phase frozen --label "$CTRL_LABEL"
    else
      run_step "ctrl ${CTRL_LABEL} s${s} joint" \
        python src/train_v7full.py --arm ctrl --seed "$s" --phase joint --label "$CTRL_LABEL"
      run_step "ctrl ${CTRL_LABEL} s${s} frozen+ckpt" \
        python src/train_v7full.py --arm ctrl --seed "$s" --phase frozen --label "$CTRL_LABEL"
    fi
  fi
  run_step "extra ctrl s${s}" python src/eval_extra.py --arm ctrl --seed "$s" --label "$CTRL_LABEL"
done
echo ALL_DONE >> "$LOG"
