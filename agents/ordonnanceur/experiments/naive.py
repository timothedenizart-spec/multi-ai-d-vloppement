"""Exécution « normale » sans ordonnanceur : tout le réseau en RAM (référence naïve).

Sert de référence de résultat (exécution normale) et de mesure du pic RSS sans
ordonnanceur. Avec --as-limit-gib, la limite d'espace d'adressage simule le plafond
mémoire pour montrer l'échec d'allocation sans risquer de tuer la machine.
"""
import argparse
import json
import os
import resource
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ordo  # insère .deps dans sys.path
from ordo import reseau
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=350)
    ap.add_argument("--width", type=int, default=4096)
    ap.add_argument("--dim", type=int, default=512)
    ap.add_argument("--key", default=reseau.KEY)
    ap.add_argument("--as-limit-gib", type=float, default=0.0)
    ap.add_argument("--out", default="")
    ap.add_argument("--records-out", default="")
    args = ap.parse_args()

    if args.as_limit_gib > 0:
        lim = int(args.as_limit_gib * 2**30)
        resource.setrlimit(resource.RLIMIT_AS, (lim, lim))

    weights_bytes = args.layers * args.width * args.dim * 4
    biases_bytes = args.layers * args.width * 4
    t0 = time.perf_counter()
    try:
        W_all = np.empty((args.layers, args.width, args.dim), dtype=np.float32)
        B_all = np.empty((args.layers, args.width), dtype=np.float32)
    except MemoryError as e:
        out = {
            "ok": False,
            "error": "MemoryError (allocation refusée)",
            "detail": str(e),
            "layers": args.layers,
            "neurons": args.layers * args.width,
            "weights_needed_bytes": weights_bytes,
            "as_limit_bytes": int(args.as_limit_gib * 2**30) if args.as_limit_gib > 0 else None,
            "elapsed_s": round(time.perf_counter() - t0, 3),
        }
        txt = json.dumps(out, indent=2)
        print(txt)
        if args.out:
            with open(args.out, "w") as f:
                f.write(txt)
        sys.exit(3)

    master = reseau.derive_master_seed(args.key)
    x = reseau.key_vector(args.key, args.dim)
    for layer in range(args.layers):
        W, b = reseau.build_layer(master, layer, args.width, args.dim)
        W_all[layer] = W
        B_all[layer] = b
    t_fill = time.perf_counter() - t0
    peak_after_fill_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    records = []
    for layer in range(args.layers):
        scores, sigs = reseau.compute_task(W_all[layer], B_all[layer], x)
        records.append(reseau.aggregate_layer(scores, sigs, layer, args.width))
    res = reseau.finalize_layers(records)
    elapsed = time.perf_counter() - t0
    peak_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    out = {
        "ok": True,
        "result": res,
        "layers": args.layers,
        "width": args.width,
        "dim": args.dim,
        "key": args.key,
        "neurons": args.layers * args.width,
        "weights_bytes": weights_bytes,
        "peak_rss_bytes": int(peak_kb) * 1024,
        "peak_rss_after_fill_bytes": int(peak_after_fill_kb) * 1024,
        "fill_s": round(t_fill, 3),
        "elapsed_s": round(elapsed, 3),
        "as_limit_bytes": int(args.as_limit_gib * 2**30) if args.as_limit_gib > 0 else None,
    }
    print(json.dumps(out))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(out, f, indent=2)
    if args.records_out:
        with open(args.records_out, "w") as f:
            for rec in records:
                f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
