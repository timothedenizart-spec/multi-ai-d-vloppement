"""Enfant de mesure memoire : alloue des pages reelles, avec ou sans garde.

Usage:
  python guard_child.py alloc TARGET_BYTES
  python guard_child.py guard LIMIT_BYTES [INTERVAL_S]
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(
    r"C:\Users\Camille\.config\freebuff-desktop\local-projects"
    r"\434ac42d-4e9e-44b4-bd3d-5d35b5ceee3f",
    "work10", "agents", "etape10-palier2"))
from palier2.measure import GuardThread, rss_bytes  # noqa: E402

CHUNK = 128 * 1024 * 1024


def alloc_chunk():
    arr = np.empty(CHUNK, dtype=np.uint8)
    arr[::4096] = 1  # touche chaque page -> RSS reel
    return arr


def main():
    mode = sys.argv[1]
    if mode == "alloc":
        target = int(sys.argv[2])
        chunks = []
        t0 = time.time()
        while sum(a.nbytes for a in chunks) < target:
            chunks.append(alloc_chunk())
        rss = rss_bytes()
        print(f"ALLOC_OK target={target} rss={rss} wall_s={time.time()-t0:.3f}", flush=True)
        time.sleep(0.1)
        return
    limit = int(sys.argv[2])
    interval = float(sys.argv[3]) if len(sys.argv) > 3 else 0.005
    guard = GuardThread(limit_bytes=limit, interval=interval, exit_code=42)
    guard.start()
    chunks = []
    t0 = time.time()
    while True:
        chunks.append(alloc_chunk())
        rss = rss_bytes()
        if int(time.time() - t0) % 2 == 0:
            print(f"rss={rss} limit={limit}", flush=True)
        if rss < 0:
            break
    # os._exit(42) appele par la garde avant d'arriver ici


if __name__ == "__main__":
    main()
