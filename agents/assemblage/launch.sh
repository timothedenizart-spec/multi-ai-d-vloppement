#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  python3 -m venv .venv
  .venv/bin/pip install --quiet -r requirements.txt
fi
mkdir -p outputs logs

echo "=== 1. Vérification des clés de reconnaissance ==="
.venv/bin/python -u -m src.keys --n 1433600 --out outputs/key_check_active.json 2>&1 | tee logs/keys_active.log
.venv/bin/python -u -m src.keys --n 3977792 --out outputs/key_check_capacity.json 2>&1 | tee logs/keys_capacity.log

echo "=== 2. Socle de langue : 3 graines ==="
for seed in 0 1 2; do
  .venv/bin/python -u -m src.train_base --seed "$seed" 2>&1 | tee "logs/base_seed${seed}.log"
done

echo "=== 3. Couche pulse-essaim : 3 graines ==="
for seed in 0 1 2; do
  .venv/bin/python -u -m src.train_pulse --seed "$seed" 2>&1 | tee "logs/pulse_seed${seed}.log"
done

echo "=== 4. Banc unique ==="
.venv/bin/python -u -m src.bench 2>&1 | tee logs/bench.log
