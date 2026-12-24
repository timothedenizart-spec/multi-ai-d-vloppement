#!/usr/bin/env bash
# Validation complementaire :
# 1) ANTI lambda=0.10/marge=0.5 (3 graines) : reprise de la phase gelée depuis les joints
#    déjà sauvés, puis val.txt Gutenberg + calibration + E10 + E1.
# 2) Banc E10 (40 phrases courtes tenues à l'écart) sur controle ls005 et ANTI lambda=0,20.
# Un seul run lourd à la fois ; attente des pythons externes sans les tuer.
set -u
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
LOG=work/run_val_domains.log
PS=check_python.ps1
LABEL=anti_lam010_m050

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
for s in 0 1 2; do
  if [ ! -f "work/ckpt/v7full_${LABEL}_s${s}_joint.pt" ] && [ -f "work/ckpt/v7full_anti_s${s}_joint.pt" ]; then
    cp "work/ckpt/v7full_anti_s${s}_joint.pt" "work/ckpt/v7full_${LABEL}_s${s}_joint.pt"
  fi
  if [ ! -f "work/ckpt/v7full_${LABEL}_s${s}_final.pt" ]; then
    run_step "anti ${LABEL} s${s} frozen+ckpt" \
      python src/train_v7full.py --arm anti --seed "$s" --phase frozen \
        --label "$LABEL" --lam 0.10 --margin 0.5 --out-dir work/tmp_mesures
  fi
  run_step "extra anti ${LABEL} s${s}" \
    python src/eval_extra.py --arm anti --seed "$s" --label "$LABEL"
done
for s in 0 1 2; do
  run_step "e10 ctrl s${s}" python src/eval_extra.py --arm ctrl --seed "$s" --label ctrl_val --e10-only
  run_step "e10 anti lam020 s${s}" python src/eval_extra.py --arm anti --seed "$s" --label anti_lam020_m050 --e10-only
done
echo ALL_DONE >> "$LOG"
