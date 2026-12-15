import argparse
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from pulse_essaim.engine import run_plan
from pulse_essaim.bricks import b4_keys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--neurons", nargs="+", type=int, default=[1_433_600])
    ap.add_argument("--chunk", type=int, default=200_000)
    ap.add_argument("--fresh", action="store_true")
    a = ap.parse_args()
    for n in a.neurons:
        run_dir = os.path.join(ROOT, "runs", f"b4_n{n}")
        if a.fresh and os.path.exists(run_dir):
            shutil.rmtree(run_dir)
        plan = b4_keys.make_plan(run_dir, n, chunk=a.chunk, keep_text=(n <= 1_500_000))
        summary = run_plan(plan)
        print("RESULT", n, summary["failed_stage"], round(summary["wall_total_s"], 2), flush=True)


if __name__ == "__main__":
    main()
