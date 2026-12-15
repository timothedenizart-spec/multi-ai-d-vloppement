#!/usr/bin/env python3
"""Agrege les 3 graines et imprime les tableaux de la note."""
import csv
import json
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent
RUNS = ROOT / "runs"
SEEDS = (0, 1, 2)


def rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def msd(v):
    v = [x for x in v if x is not None]
    if not v:
        return "n/a"
    return f"{np.mean(v):.4f} +- {np.std(v):.4f} (n={len(v)})"


def main():
    print("## Exp 1 — bpc sur validation, moyennes 3 graines\n")
    sums = {}
    for s in SEEDS:
        p = RUNS / f"seed{s}_summary.json"
        if p.exists():
            sums[s] = json.loads(p.read_text())
    if not sums:
        print("pas encore de resultats")
        return
    print("| bras | 1 min | 3 min | 10 min | temps -> 2,50 bpc | temps -> 2,30 bpc |")
    print("|---|---|---|---|---|---|")
    for arm, key in (("modele seul", "modele"), ("modele + cache", "modele+cache"),
                     ("modele + cache transductif", "modele+cache_td")):
        cells = []
        for tq in (60, 180, 600):
            vals = [sums[s]["bpc_at"]["val"].get(str(tq), {}).get(key) for s in sums]
            cells.append(msd(vals))
        tt = []
        for thr in ("2.5", "2.3"):
            vals = [sums[s]["t_to"][thr][key] for s in sums]
            ok = [v for v in vals if v is not None]
            tt.append(f"{np.mean(ok):.1f} s ({len(ok)}/3)" if ok else ">600 s (0/3)")
        print(f"| {arm} | " + " | ".join(cells) + " | " + " | ".join(tt) + " |")
    print()
    for s in sums:
        print(f"graine {s}: params={sums[s]['params']} steps={sums[s]['steps']} "
              f"car/s={sums[s]['chars_per_s']} lam={sums[s]['lam'][-1]}")
    print("\n## Exp 1 — bpc par texte (derniere evaluation complete)\n")
    print("| texte | modele | cache 3g | cache 5g | melange | melange td | lam |")
    print("|---|---|---|---|---|---|---|")
    per = {}
    for s in SEEDS:
        p = RUNS / f"seed{s}_curve.csv"
        if not p.exists():
            continue
        rs = rows(p)
        tmax = max(float(r["t"]) for r in rs)
        for name in ("val", "shift", "leak", "unseen"):
            sel = [r for r in rs if r["set"] == name and float(r["t"]) == tmax]
            def get(arm, order=None, lam=None):
                for r in sel:
                    if r["arm"] == arm and (order is None or int(r["order"]) == order):
                        return float(r["bpc"])
                return None
            d = {
                "modele": get("modele"),
                "melange": get("modele+cache"),
                "td": get("modele+cache_td"),
                "lam": get("modele+cache") and next(float(r["lam"]) for r in sel
                                                    if r["arm"] == "modele+cache"),
                "c3": next((float(r["bpc"]) for r in sel
                            if r["arm"] == "grille_o3" and float(r["lam"]) == 0.0), None),
                "c5": next((float(r["bpc"]) for r in sel
                            if r["arm"] == "grille_o5" and float(r["lam"]) == 0.0), None),
            }
            per.setdefault(name, []).append(d)
    for name, ds in per.items():
        f = lambda k: msd([d[k] for d in ds]).split(" (")[0]
        lam = np.mean([d["lam"] for d in ds])
        print(f"| {name} | {f('modele')} | {f('c3')} | {f('c5')} | {f('melange')} | "
              f"{f('td')} | {lam:.2f} |")
    print("\n## Exp 1 — bpc du cache seul par ordre (validation, derniere evaluation)\n")
    print("| ordre | val | shift | leak | unseen |")
    print("|---|---|---|---|---|")
    for o in (2, 3, 4, 5):
        cells = []
        for name in ("val", "shift", "leak", "unseen"):
            vals = []
            for s in SEEDS:
                p = RUNS / f"seed{s}_curve.csv"
                if not p.exists():
                    continue
                rs = [r for r in rows(p) if r["set"] == name and r["arm"] == f"grille_o{o}"
                      and float(r["lam"]) == 0.0]
                if rs:
                    vals.append(float(rs[-1]["bpc"]))
            cells.append(msd(vals).split(" (")[0])
        print(f"| {o} | " + " | ".join(cells) + " |")

    print("\n## Exp 2 — justesse en fonction des exemples vus\n")
    p = RUNS / "exp2_memory.csv"
    if p.exists():
        rs = rows(p)
        cps = sorted({int(r["examples"]) for r in rs})
        print("| exemples | delta (memoire) | gradient | cpu delta (s) | cpu gradient (s) |")
        print("|---|---|---|---|---|")
        for cp in cps:
            d = [float(r["acc_delta"]) for r in rs if int(r["examples"]) == cp and r["acc_delta"]]
            g = [float(r["acc_gradient"]) for r in rs if int(r["examples"]) == cp]
            cd = [float(r["cpu_delta_s"]) for r in rs if int(r["examples"]) == cp and r["cpu_delta_s"]]
            cg = [float(r["cpu_gradient_s"]) for r in rs if int(r["examples"]) == cp]
            print(f"| {cp} | {np.mean(d):.3f} | {np.mean(g):.3f} | "
                  f"{np.mean(cd):.1f} | {np.mean(cg):.1f} |")
        def ex_to(arm, thr=0.8):
            out = []
            for s in SEEDS:
                pts = [(int(r["examples"]), float(r[arm])) for r in rs
                       if r["seed"] == str(s) and r[arm]]
                hit = None
                for (c0, a0), (c1, a1) in zip(pts, pts[1:]):
                    if a0 < thr <= a1:
                        hit = c0 + (thr - a0) / (a1 - a0) * (c1 - c0)
                        break
                if hit is None and pts and pts[0][1] >= thr:
                    hit = pts[0][0]
                out.append(hit)
            ok = [x for x in out if x is not None]
            return f"{np.mean(ok):.0f} exemples ({len(ok)}/3 graines)" if ok else ">19200"
        print(f"\n80 % : delta = {ex_to('acc_delta')} ; gradient = {ex_to('acc_gradient')}")

    print("\n## Exp 3 — transfert d'une regle vue une fois\n")
    p = RUNS / "exp3_summary.json"
    if p.exists():
        print(json.dumps(json.loads(p.read_text()), indent=1))

    print("\n## Exp 4 — contribution du magasin symbolique (bits par mot)\n")
    p = RUNS / "exp4_store.json"
    if p.exists():
        d = json.loads(p.read_text())
        print("| magasin | base | texte | modele | +magasin | gain | couv. | top-1 | "
              "gain motifs surs |")
        print("|---|---|---|---|---|---|---|---|---|")
        for order in (1, 2):
            for base in ("frais", "10min"):
                blk = d[f"o{order}|{base}"]
                lam = blk["lam_star"]
                for name in ("val", "shift", "unseen"):
                    b = blk[name]
                    gain = b["bits_modele"] - b["bits_melange"]
                    gconf = b["bits_modele_conf"] - b["bits_melange_conf"]
                    print(f"| k={order} | {base} | {name} | {b['bits_modele']:.2f} | "
                          f"{b['bits_melange']:.2f} | {gain:+.3f} | {b['coverage']:.2f} | "
                          f"{b['top1']:.2f} | {gconf:+.3f} |")

    print("\n## Exp 5 — piege de la memorisation\n")
    p = RUNS / "exp5_trap.json"
    if p.exists():
        d = json.loads(p.read_text())
        print("| texte | modele | cache train | melange | gain | cache du test (LOO) | "
              "melange LOO | melange LOO oracle | couv. 5g | auto-repet |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        for key in ("val", "shift", "leak", "unseen"):
            vals = [d[s][key] for s in d]
            f = lambda k: f"{np.mean([v[k] for v in vals]):.4f}"
            print(f"| {key} | {f('bpc_modele')} | {f('bpc_cache_train')} | "
                  f"{f('bpc_melange')} | {f('gain_cache')} | {f('bpc_cache_self')} | "
                  f"{f('bpc_melange_self')} | {f('bpc_melange_self_oracle')} | "
                  f"{f('couverture_5gram')} | {f('part_auto_repet')} |")
        print(f"\nordre/lam choisis: {[(d[s]['order'], d[s]['lam']) for s in d]}")
        for key in ("val", "unseen"):
            vals = [d[s][key] for s in d]
            g = lambda k: f"{np.mean([v[k] for v in vals]):.4f}"
            print(f"{key}: bpc modele sur 5g vus={g('bpc_modele_couvert')} "
                  f"hors couverture={g('bpc_modele_non_couvert')}")


if __name__ == "__main__":
    main()
