import argparse
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from pulse_essaim.engine import run_plan
from pulse_essaim.bricks import b5_network


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["staged", "naive"], required=True)
    ap.add_argument("--scales", nargs="+", type=int, default=[1, 2, 4])
    ap.add_argument("--layers", type=int, default=350)
    ap.add_argument("--width0", type=int, default=4096)
    ap.add_argument("--fresh", action="store_true")
    a = ap.parse_args()
    for s in a.scales:
        width = a.width0 * s
        run_dir = os.path.join(ROOT, "runs", f"b5_{a.mode}_x{s}")
        if a.fresh and os.path.exists(run_dir):
            shutil.rmtree(run_dir)
        if a.mode == "staged":
            plan = b5_network.make_staged_plan(run_dir, a.layers, width)
        else:
            plan = b5_network.make_naive_plan(run_dir, a.layers, width)
        plan["meta"]["scale"] = s
        summary = run_plan(plan)
        print("RESULT", a.mode, "x", s, "width", width, summary["failed_stage"],
              round(summary["wall_total_s"], 2), flush=True)


if __name__ == "__main__":
    main()
