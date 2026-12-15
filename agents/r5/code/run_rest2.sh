#!/bin/bash
cd "$(dirname "$0")" || exit 1
PY=/workspace/chats/1cd0ae596367eb129bc1a4aa/.venv/bin/python
$PY exp2_memory.py --seeds 0,1,2 > runs/exp2.log 2>&1
echo "exp2 fini $(date)" > runs/rest2.done
$PY exp3_oneshot.py > runs/exp3.log 2>&1
echo "exp3 fini $(date)" >> runs/rest2.done
$PY exp4_store.py > runs/exp4.log 2>&1
echo "exp4 fini $(date)" >> runs/rest2.done
$PY exp5_trap.py > runs/exp5.log 2>&1
echo "exp5 fini $(date)" >> runs/rest2.done
