#!/bin/bash
# wait for the round-1 3-seed queue, then run the cross-test, then the size sweep
cd "$(dirname "$0")"
while pgrep -f "run_queue.sh jobs_C.txt" > /dev/null; do sleep 20; done
echo "[$(date +%H:%M:%S)] fin phase C, lancement cross-test" >> ../logs_chain.log
PAR=2 ./run_queue_xt.sh jobs_X.txt >> ../logs_chain.log 2>&1
echo "[$(date +%H:%M:%S)] fin cross-test, lancement tailles" >> ../logs_chain.log
PAR=2 ./run_queue.sh jobs_D.txt >> ../logs_chain.log 2>&1
echo "[$(date +%H:%M:%S)] fin tailles" >> ../logs_chain.log
