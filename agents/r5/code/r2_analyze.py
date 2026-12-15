#!/usr/bin/env python3
"""Tour 2 — agrege tous les resultats du deuxieme tour."""
import csv
import json
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent
RUNS = ROOT / "runs"


def rows(name):
    p = RUNS / name
    return list(csv.DictReader(open(p))) if p.exists() else []


def msd(v):
    v = [float(x) for x in v if x not in ("", None)]
    return f"{np.mean(v):.4f} ± {np.std(v):.4f}" if v else "n/a"


def main():
    print("# Tour 2 — tableaux\n")
    print("## 1. Capacite (3 200 exemples, 3 graines)\n")
    print("| config | cellules | justesse | cout CPU |")
    print("|---|---|---|---|")
    r = rows("r2_capacity.csv")
    for dim in (128, 256, 512, 1024, 2048):
        v = [x for x in r if x["exp"] == "dim" and int(x["dim"]) == dim and int(x["examples"]) == 3200]
        if v:
            print(f"| dim {dim} | {v[0]['cells']} | {np.mean([float(x['acc']) for x in v]):.3f} | "
                  f"{np.mean([float(x['cpu_s']) for x in v]):.0f} s |")
    for o, lbl in (("2", "1 etage (dim 256)"), ("12", "2 etages (dim 256)"), ("123", "3 etages (dim 256)")):
        v = [x for x in r if x["exp"] == "tiers" and x["orders"] == o and int(x["examples"]) == 3200]
        if v:
            print(f"| {lbl} | {v[0]['cells']} | {np.mean([float(x['acc']) for x in v]):.3f} | "
                  f"{np.mean([float(x['cpu_s']) for x in v]):.0f} s |")
    p = RUNS / "r2_ceiling.json"
    if p.exists():
        d = json.loads(p.read_text())
        print("\nPlafond oracle (meilleure reponse possible avec k mots de contexte) : "
              + ", ".join(f"k={k[-1]} : {v['plafond_oracle']:.3f}" for k, v in d.items()))

    print("\n## 1b. Memoire contre gradient a cout CPU egal (tache de base)\n")
    r = rows("exp2_memory.csv")
    if r:
        delta, grad = [], []
        for s in ("0", "1", "2"):
            d = [(float(x["cpu_delta_s"]), float(x["acc_delta"])) for x in r
                 if x["seed"] == s and x["acc_delta"]]
            g = [(float(x["cpu_gradient_s"]), float(x["acc_gradient"])) for x in r if x["seed"] == s]
            delta.append(sorted(d))
            grad.append(sorted(g))
        print("| CPU (s) | delta | gradient | ecart |")
        print("|---|---|---|---|")
        for tq in (0.2, 0.5, 1.0, 2.0, 4.5, 9.0, 19.0):
            out = []
            for arm in (delta, grad):
                vals = []
                for curve in arm:
                    xs = [x for x, _ in curve]
                    ys = [y for _, y in curve]
                    vals.append(float(np.interp(tq, xs, ys)))
                out.append(np.mean(vals))
            print(f"| {tq} | {out[0]:.3f} | {out[1]:.3f} | {out[0]-out[1]:+.3f} |")

    print("\n## 2. Cles automatiques (transfert, 3 graines)\n")
    p = RUNS / "r2_keys.json"
    if p.exists():
        d = json.loads(p.read_text())
        print("| cle | cadre A | cadre B | cadre C |")
        print("|---|---|---|---|")
        for k in ("last1", "content", "bag", "lastslot", "learned"):
            cells = [f"{d[f'{k}|{f}'][0]:.2f}" for f in "ABC"]
            print(f"| {k} | " + " | ".join(cells) + " |")

    print("\n## 1c. Regimes (3 graines)\n")
    r = rows("r2_regimes.csv")
    if r:
        print("| regime | k | GRU | memoire | CPU GRU | CPU memoire |")
        print("|---|---|---|---|---|---|")
        for reg, field, field2 in (("domaine", "acc_B_gru", "acc_B_mem"),
                                   ("contexte_long", "acc_gru", "acc_mem")):
            ks = sorted({x["k"] for x in r if x["regime"] == reg},
                        key=lambda k: (k == "cpu_egal", int(k) if k != "cpu_egal" else 0))
            for k in ks:
                v = [x for x in r if x["regime"] == reg and x["k"] == k]
                a = msd([x[field] for x in v])
                b = msd([x[field2] for x in v])
                cg = msd([x["cpu_gru"] for x in v])
                cm = msd([x["cpu_mem"] for x in v])
                print(f"| {reg} | {k} | {a} | {b} | {cg} | {cm} |")

    print("\n## 3. Cache + memoire (bpc validation, 3 graines)\n")
    sums = [json.loads((RUNS / f"r2_combo_seed{s}.json").read_text())
            for s in (0, 1, 2) if (RUNS / f"r2_combo_seed{s}.json").exists()]
    if sums:
        print("| bras | 1 min | 3 min | 10 min |")
        print("|---|---|---|---|")
        for arm in ("modele", "cache", "memoire", "cache+memoire"):
            cells = [msd([s[arm].get(str(tq)) for s in sums]) for tq in (60, 180, 600)]
            print(f"| {arm} | " + " | ".join(cells) + " |")
        print("\nGains a 1 min / 3 min / 10 min :")
        for arm in ("cache", "memoire", "cache+memoire"):
            g = [np.mean([s["modele"].get(str(tq)) - s[arm].get(str(tq)) for s in sums]) for tq in (60, 180, 600)]
            print(f"  {arm}: " + ", ".join(f"{x:+.4f}" for x in g))

    print("\n## 4. Echantillonnage T=0,7 (seed 0)\n")
    p = RUNS / "r2_sample.json"
    if p.exists():
        d = json.loads(p.read_text())
        for k, v in d.items():
            print(f"{k}: {v['mots_attestes']*100:.1f} % de mots attestes "
                  f"({v['mots_par_echantillon']} mots par echantillon)")


if __name__ == "__main__":
    main()
