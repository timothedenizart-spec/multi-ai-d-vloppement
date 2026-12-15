"""Analyse M2: retentions par bras, 7 taches synthetiques et 8 avec la langue."""
import json, os
import numpy as np

R = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(os.path.dirname(R), "runs")
SEQ = ["B_rappel", "C_comptage", "D_copie", "E_inverse", "F_parite", "G_modadd", "H_majorite"]

for arm in ("frozen", "head", "replay"):
    p = os.path.join(RUNS, f"m2_{arm}.json")
    if not os.path.exists(p):
        print(arm, ": pas de resultat")
        continue
    rows = json.load(open(p))
    print(f"\n== {arm} ({len(rows)} graines)")
    for r in rows:
        o = r["oracle"]
        v7 = [o[n] for n in SEQ]
        print(f"  graine {r['seed']}: 7 taches moyenne {np.mean(v7):.3f} min {min(v7):.3f} "
              f"| A top1 {o['A_langue']:.3f} | params {r.get('params_total')} "
              f"memoire {r.get('mem_bytes')} o | s/tache {r.get('sec_task', 0):.1f} "
              f"| wall {r.get('wall')}s")
        if "routed" in r:
            vr = [r["routed"][n] for n in SEQ]
            print(f"     route: moyenne {np.mean(vr):.3f} min {min(vr):.3f} "
                  f"| copies bien choisies {r.get('router_hits')}/8")
    v7 = [np.mean([r["oracle"][n] for n in SEQ]) for r in rows]
    m7 = [min([r["oracle"][n] for n in SEQ]) for r in rows]
    print(f"  MOYENNE 7 taches: {np.mean(v7):.3f} (par graine {[round(x,3) for x in v7]})")
    print(f"  MIN 7 taches    : {np.mean(m7):.3f} (par graine {[round(x,3) for x in m7]})")
    if "routed" in rows[0]:
        print("  ROUTE  7 taches :", round(float(np.mean([np.mean([r['routed'][n] for n in SEQ]) for r in rows])), 3))
