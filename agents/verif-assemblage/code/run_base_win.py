"""Run base_train.py of assemblage-v6 on Windows with the `resource` shim."""
import os
import sys
import types
from pathlib import Path

import psutil

if "resource" not in sys.modules:
    m = types.ModuleType("resource")
    m.RUSAGE_SELF = 0

    class _Usage:
        @property
        def ru_maxrss(self):
            info = psutil.Process().memory_info()
            return int(getattr(info, "peak_wset", info.rss) / 1024)

    m.getrusage = lambda who=0: _Usage()
    sys.modules["resource"] = m

REPO = Path(__file__).resolve().parents[3]
V6 = REPO / "agents" / "assemblage-v6"
os.chdir(V6)
sys.path.insert(0, str(V6 / "src"))
import base_train  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(base_train.main())
