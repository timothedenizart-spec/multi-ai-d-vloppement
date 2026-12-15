#!/bin/bash
# usage: ./run_one.sh <tag> <args...>
cd "$(dirname "$0")"
tag=$1; shift
nohup python3 tokexp.py --steps 60000 --time-cap 600 --out "runs/${tag}.csv" "$@" > "logs/${tag}.log" 2>&1 &
echo "started $tag pid $!"
