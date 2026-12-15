"""Processus concurrent qui consomme de la RAM pendant quelques secondes (test de pression)."""
import argparse
import json
import os
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gib", type=float, default=4.8)
    ap.add_argument("--hold-s", type=float, default=8.0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    n = int(args.gib * 2**30)
    t0 = time.time()
    buf = bytearray(n)
    # écrire par gros morceaux : force l'allocation physique de toutes les pages
    chunk_size = 64 * 2**20
    fill = b"\x01" * chunk_size
    pos = 0
    while pos < n:
        end = min(n, pos + chunk_size)
        buf[pos:end] = fill[: end - pos]
        pos = end
    rss = 0
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    rss = int(line.split()[1]) * 1024
    except OSError:
        pass
    info = {
        "t_alloc_done": round(time.time() - t0, 3),
        "pid": os.getpid(),
        "allocated_gib": args.gib,
        "rss_bytes": rss,
        "rss_gib": round(rss / 2**30, 3),
    }
    print(json.dumps(info), flush=True)
    time.sleep(args.hold_s)
    del buf
    info["released_at_s"] = round(time.time() - t0, 3)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(info, f, indent=2)


if __name__ == "__main__":
    main()
