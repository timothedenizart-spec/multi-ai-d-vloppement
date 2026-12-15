#!/usr/bin/env python3
"""Tour 2, point 1 — plafond de la memoire delta en fonction de la capacite.

Balayage de la dimension (capacite) a exemples fixes, puis comparaison du nombre
d'etages (1, 2, 3 etages = contexte de 1, 2, 3 mots, meme capacite par etage).
Mesure : justesse sur 1 500 positions tenues a l'ecart, et cout CPU.
"""
import json
import pathlib
import time

import numpy as np

import exp2_memory as E

ROOT = pathlib.Path(__file__).resolve().parent
OUT = ROOT / "runs"
DIMS = (128, 256, 512, 1024, 2048)
CPS = (50, 200, 800, 3200)


class TieredMemory:
    """Un ou plusieurs etages ; l'etage j regarde les j derniers mots."""

    def __init__(self, n_out, dim, orders=(2,), seed=0):
        self.orders = orders
        self.mems = [E.DeltaMemory(n_out, dim, seed=seed + 17 * i) for i in range(len(orders))]

    def write(self, ctx, target, eta=1.0):
        for m, o in zip(self.mems, self.orders):
            m.write(ctx[-o:], target, eta=eta)

    def scores(self, ctxs):
        s = None
        for m, o in zip(self.mems, self.orders):
            sc = m.scores(np.asarray(ctxs[:, -o:]))
            s = sc if s is None else s + sc
        return s / len(self.mems)

    @property
    def cells(self):
        return sum(m.M.size for m in self.mems)


def acc(mem, ctxs, tgts, chunk=500):
    ok = 0
    for i in range(0, len(ctxs), chunk):
        s = mem.scores(ctxs[i:i + chunk])
        ok += int((s.argmax(1) == tgts[i:i + chunk]).sum())
    return ok / len(tgts)


def main():
    OUT.mkdir(exist_ok=True)
    lang = E.Lang(0)
    seqs, ctxs, tgts = E.test_contexts(lang)
    rows = []
    for seed in (0, 1, 2):
        train = lang.corpus(3200, seed * 77 + 1)
        for dim in DIMS:
            mem = TieredMemory(E.Lang.N, dim, orders=(2,), seed=seed)
            seen, t0 = 0, time.time()
            for cp in CPS:
                while seen < cp:
                    s = train[seen]
                    for i in range(2, len(s)):
                        mem.write(s[i - 2:i], s[i])
                    seen += 1
                rows.append({"exp": "dim", "seed": seed, "dim": dim, "orders": "2",
                             "examples": cp, "acc": round(acc(mem, ctxs, tgts), 4),
                             "cpu_s": round(time.time() - t0, 1), "cells": mem.cells})
                print(json.dumps(rows[-1]), flush=True)
        for orders in ((2,), (1, 2), (1, 2, 3)):
            mem = TieredMemory(E.Lang.N, 256, orders=orders, seed=seed)
            seen, t0 = 0, time.time()
            for cp in CPS:
                while seen < cp:
                    s = train[seen]
                    for i in range(2, len(s)):
                        mem.write(s[i - 2:i], s[i])
                    seen += 1
                rows.append({"exp": "tiers", "seed": seed, "dim": 256, "orders": "".join(map(str, orders)),
                             "examples": cp, "acc": round(acc(mem, ctxs, tgts), 4),
                             "cpu_s": round(time.time() - t0, 1), "cells": mem.cells})
                print(json.dumps(rows[-1]), flush=True)
    with open(OUT / "r2_capacity.csv", "w") as f:
        keys = ["exp", "seed", "dim", "orders", "examples", "acc", "cpu_s", "cells"]
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(str(r[k]) for k in keys) + "\n")
    print("\nplafond (3200 exemples, 3 graines) :")
    print("| config | cellules | justesse | cout CPU |")
    print("|---|---|---|---|")
    for dim in DIMS:
        v = [r for r in rows if r["exp"] == "dim" and r["dim"] == dim and r["examples"] == 3200]
        print(f"| dim {dim} | {v[0]['cells']} | {np.mean([x['acc'] for x in v]):.3f} | "
              f"{np.mean([x['cpu_s'] for x in v]):.0f} s |")
    for o in ("2", "12", "123"):
        v = [r for r in rows if r["exp"] == "tiers" and r["orders"] == o and r["examples"] == 3200]
        print(f"| etages {o} (dim 256) | {v[0]['cells']} | {np.mean([x['acc'] for x in v]):.3f} | "
              f"{np.mean([x['cpu_s'] for x in v]):.0f} s |")


if __name__ == "__main__":
    main()
