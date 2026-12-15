"""Exécution normale (un seul processus, sans moteur) des trois axes de la brique.

Usage : python run_normal.py --axe M|R|T --out DIR
"""
import argparse
import json
import os
import resource
import sys

import bootstrap  # noqa: F401
from brique_etapes import init_runtime, run_normal_M, run_normal_R, run_normal_T
from pulse_essaim.measure import rss_bytes, vmhwm_bytes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--axe", choices=["M", "R", "T"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=None)
    a = ap.parse_args()
    init_runtime()
    if a.axe == "M":
        m = run_normal_M(a.out, n_ctx=a.n)
    elif a.axe == "R":
        m = run_normal_R(a.out)
    else:
        m = run_normal_T(a.out, n_blocks=a.n)
    m = dict(m)
    m["vmhwm_bytes"] = vmhwm_bytes()
    m["ru_maxrss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    m["rss_end_bytes"] = rss_bytes()
    with open(os.path.join(a.out, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(m, f, indent=1)
    print(json.dumps(m, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
