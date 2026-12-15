#!/bin/bash
# Enchaine les experiences 2 a 5 apres la fin de l'experience 1 (2 coeurs seulement :
# les runs ne doivent pas se chevaucher, sinon les budgets de temps ne sont pas comparables).
cd "$(dirname "$0")" || exit 1
PY=/workspace/chats/1cd0ae596367eb129bc1a4aa/.venv/bin/python
while pgrep -f "exp1_cache.py" > /dev/null; do sleep 5; done
echo "exp1 fini $(date)" > runs/rest.done
$PY exp2_memory.py --seeds 0,1,2 > runs/exp2.log 2>&1
echo "exp2 fini $(date)" >> runs/rest.done
$PY exp3_oneshot.py > runs/exp3.log 2>&1
echo "exp3 fini $(date)" >> runs/rest.done
$PY exp4_store.py > runs/exp4.log 2>&1
echo "exp4 fini $(date)" >> runs/rest.done
$PY exp5_trap.py > runs/exp5.log 2>&1
echo "exp5 fini $(date)" >> runs/rest.done
