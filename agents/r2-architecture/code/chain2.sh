#!/bin/bash
cd "$(dirname "$0")"
echo "[$(date +%H:%M:%S)] debut cross-test" >> ../logs_chain.log
PAR=2 ./run_queue_xt.sh jobs_X.txt >> ../logs_chain.log 2>&1
echo "[$(date +%H:%M:%S)] fin cross-test, debut tailles" >> ../logs_chain.log
PAR=2 ./run_queue.sh jobs_D.txt >> ../logs_chain.log 2>&1
echo "[$(date +%H:%M:%S)] fin tailles" >> ../logs_chain.log
