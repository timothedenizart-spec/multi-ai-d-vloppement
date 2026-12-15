"""Aggrege les runs/*.json en tableaux pour le rapport."""
import json, os, glob
import numpy as np

RUNS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runs")


def load(tag):
    p = os.path.join(RUNS, tag + ".json")
    if not os.path.exists(p):
        return None
    with open(p) as fh:
        return json.load(fh)


def m(xs):
    xs = [x for x in xs if x is not None]
    return round(float(np.mean(xs)), 4) if xs else None


if __name__ == "__main__":
    s1 = load("step1")
    if s1:
        print("ETAPE 1 (400 pas, 3 graines)")
        for arm in ("base", "adapter"):
            rows = [r for r in s1 if r["arm"] == arm]
            print(" ", arm, "bpc_val", [round(r["bpc_val"], 4) for r in rows],
                  "mean", m([r["bpc_val"] for r in rows]),
                  "bpc_test", m([r["bpc_test"] for r in rows]),
                  "params", rows[0]["params"], "sec/step", m([r["sec_per_step"] for r in rows]))
    for tag, keys in [("step4", ["retB", "retC", "forget_A", "sec_per_step", "d_end", "params"]),
                      ("step5", ["bpc_val", "bpc_test", "scoreB_end", "scoreC_end", "params"]),
                      ("step2", ["scoreB_end", "forget_A", "bpcA_end"]),
                      ("step3", ["retention_mean", "retention_min", "bpcA_end", "d_end"])]:
        d = load(tag)
        if not d:
            continue
        print("\n", tag.upper())
        for r in d:
            print("  ", {k: r.get(k) for k in ["seed", "arm", "mem", "replay"] + keys})
