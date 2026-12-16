"""Run one train_v6 arm on Windows (no fork): calls train_v6.run_one in-process.

The repository code is imported unchanged. Only the Unix-only `resource` module
is shimmed via psutil, and the fork-based launcher is bypassed (one arm per
process). Run it from a clone of freebuff/assemblage-v6 with work/ populated.
"""
import argparse
import os
import shutil
import sys
import types
from pathlib import Path

import psutil


def _install_resource_shim():
    if "resource" in sys.modules:
        return
    m = types.ModuleType("resource")
    m.RUSAGE_SELF = 0

    class _Usage:
        @property
        def ru_maxrss(self):
            info = psutil.Process().memory_info()
            peak = getattr(info, "peak_wset", info.rss)
            return int(peak / 1024)

    m.getrusage = lambda who=0: _Usage()
    sys.modules["resource"] = m


_install_resource_shim()
REPO = Path(__file__).resolve().parents[3]
V6 = REPO / "agents" / "assemblage-v6"
DEFAULT_COPY = Path(__file__).resolve().parents[1] / "mesures" / "rerun_seed0"
sys.path.insert(0, str(V6 / "src"))
os.chdir(V6)

import torch  # noqa: E402
from train_v6 import run_one  # noqa: E402
from common import (  # noqa: E402
    load_inputs, load_task_labels, load_test_ext_rows, load_test_large_rows, load_test_rows,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--copy-dir", default=str(DEFAULT_COPY))
    args = ap.parse_args()
    torch.set_num_threads(1)
    loc = types.SimpleNamespace(smoke=False, val_every=0)
    tok, data = load_inputs()
    rows40 = load_test_rows()
    rows_large = load_test_large_rows()
    rows_ext = load_test_ext_rows()
    task_labels = load_task_labels()
    run_one(args.arm, args.seed, loc, tok, data, rows40, rows_large, rows_ext, task_labels)
    src = V6 / "mesures" / f"arm_{args.arm}_s{args.seed}.json"
    os.makedirs(args.copy_dir, exist_ok=True)
    shutil.copy2(src, os.path.join(args.copy_dir, src.name))


if __name__ == "__main__":
    main()
