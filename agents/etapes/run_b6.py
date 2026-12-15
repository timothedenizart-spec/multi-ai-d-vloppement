import argparse
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from pulse_essaim.engine import run_plan
from pulse_essaim.bricks import b6_specialists


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["1m", "capacity", "dense"], required=True)
    ap.add_argument("--fresh", action="store_true")
    a = ap.parse_args()
    if a.mode == "1m":
        run_dir = os.path.join(ROOT, "runs", "b6_1m")
        plan = b6_specialists.make_store_plan(run_dir, 1_000_000, block_size=250_000, seed=600, infer=True)
    elif a.mode == "capacity":
        run_dir = os.path.join(ROOT, "runs", "b6_capacity")
        plan = b6_specialists.make_store_plan(run_dir, 3_977_792, block_size=250_000, seed=1600, infer=True)
    else:
        run_dir = os.path.join(ROOT, "runs", "b6_dense")
        plan = b6_specialists.make_dense_plan(run_dir, 1_000_000, 4096)
    if a.fresh and os.path.exists(run_dir):
        shutil.rmtree(run_dir)
    summary = run_plan(plan)
    print("RESULT", a.mode, summary["failed_stage"], round(summary["wall_total_s"], 2), flush=True)


if __name__ == "__main__":
    main()
