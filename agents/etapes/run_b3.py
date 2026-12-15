import argparse
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from pulse_essaim.engine import run_plan
from pulse_essaim.bricks import b3_selection


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", nargs="+", type=int, default=[1_000_000, 4_000_000])
    ap.add_argument("--fresh", action="store_true")
    a = ap.parse_args()
    for q in a.queries:
        run_dir = os.path.join(ROOT, "runs", f"b3_q{q}")
        if a.fresh and os.path.exists(run_dir):
            shutil.rmtree(run_dir)
        plan = b3_selection.make_plan(run_dir, q, block_queries=250_000, seed=3100)
        summary = run_plan(plan)
        print("RESULT", q, summary["failed_stage"], round(summary["wall_total_s"], 2), flush=True)


if __name__ == "__main__":
    main()
