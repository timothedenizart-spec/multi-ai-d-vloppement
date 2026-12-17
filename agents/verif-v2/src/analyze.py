"""Agrège les réévaluations sur le banc propre (v2) et les tests appariés.

Lit mesures/clean_eval/clean_eval_{arm}_s{seed}.json (produits par eval_clean.py),
les JSON publiés v5/v6 pour comparaison, et écrit mesures/resume_v2.json.
Tests : t apparié bilatéral (scipy.stats.ttest_rel), SE = écart-type ddof=1 / sqrt(n),
graines gagnantes = nombre de graines où X < Y (bpc plus bas = mieux).
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

from scipy import stats

REPO = Path(__file__).resolve().parents[3]
V6 = REPO / "agents" / "assemblage-v6"
V5 = REPO / "agents" / "assemblage-v5"
HERE = Path(__file__).resolve().parents[1]
CE = HERE / "mesures" / "clean_eval"
OUT = HERE / "mesures" / "resume_v2.json"


def load_ce():
    out = {}
    for p in sorted(CE.glob("clean_eval_*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        out[(d["arm"], int(d["seed"]))] = d
    return out


def published_old(arm, seed):
    """Valeurs publiées v5/v6 des bancs d'origine pour (arm, seed), si publiées."""
    if arm == "d_mlp":
        p = V6 / "mesures" / f"arm_{arm}_s{seed}.json"
        if p.exists():
            f = json.loads(p.read_text(encoding="utf-8"))["final"]
            return {"test_bpc_large": f["test_bpc_large"], "test_bpc_ext": f["test_bpc_ext"],
                    "val_bpc_full": f["val_bpc_full"]}
        return None
    if arm in ("d_nokey",):
        p = V6 / "mesures" / f"arm_{arm}_s{seed}.json"
        if p.exists():
            f = json.loads(p.read_text(encoding="utf-8"))["final"]
            return {"test_bpc_large": f["test_bpc_large"], "test_bpc_ext": f["test_bpc_ext"],
                    "val_bpc_full": f["val_bpc_full"]}
        return None
    p5 = V5 / "mesures" / f"arm_{arm}_s{seed}.json"
    p6 = V6 / "mesures" / f"arm_{arm}_s{seed}.json"
    pe = V6 / "mesures" / f"testext_v5_{arm}_s{seed}.json"
    if p5.exists():
        f = json.loads(p5.read_text(encoding="utf-8"))["final"]
        ext = (json.loads(pe.read_text(encoding="utf-8"))["test_bpc_ext"] if pe.exists() else None)
        return {"test_bpc_large": f["test_bpc_large"], "test_bpc_ext": ext,
                "val_bpc_full": f["val_bpc_full"]}
    if p6.exists():
        f = json.loads(p6.read_text(encoding="utf-8"))["final"]
        return {"test_bpc_large": f["test_bpc_large"], "test_bpc_ext": f["test_bpc_ext"],
                "val_bpc_full": f["val_bpc_full"]}
    return None


def paired(xs, ys):
    n = len(xs)
    diffs = [x - y for x, y in zip(xs, ys)]
    mean = sum(diffs) / n
    sd = math.sqrt(sum((d - mean) ** 2 for d in diffs) / (n - 1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0
    wins = sum(1 for d in diffs if d < 0)
    if n > 1 and se > 0:
        t, p = stats.ttest_rel(xs, ys)
        t, p = float(t), float(p)
    else:
        t, p = None, None
    return {"n": n, "mean_diff_x_minus_y": mean, "sd": sd, "se": se,
            "wins_x_lt_y": wins, "t": t, "p_two_sided": p, "diffs": diffs}


def main():
    ce = load_ce()
    arms = sorted({a for a, _ in ce})
    seeds = sorted({s for _, s in ce})
    out = {
        "note": "banc propre = 8-grammes de tokens BPE exclus contre train.txt et val_sub256 ; "
                "bpc plus bas = mieux ; diff = X - Y ; gagnantes = X < Y",
        "coverage": {"arms": arms, "seeds": seeds},
        "clean_eval": {},
        "published_vs_clean_same_checkpoint": {},
        "clean_arm_table": {},
        "paired_d_mlp_vs_d_nokey": {},
    }
    metrics = ("clean_test_large", "clean_test_ext", "old_test_large", "old_test_ext")
    for (arm, seed), d in sorted(ce.items()):
        row = {"params": d["params"], "seconds": d["seconds"]}
        for m in metrics:
            row[m] = {"bpc": d[m]["test_bpc"], "phrases": d[m]["test_phrases"],
                      "tokens": d[m]["test_tokens"], "chars": d[m]["test_chars"]}
        pub = published_old(arm, seed)
        if pub:
            row["published_old"] = pub
            row["repro_delta_old_large"] = d["old_test_large"]["test_bpc"] - pub["test_bpc_large"]
            if pub.get("test_bpc_ext") is not None:
                row["repro_delta_old_ext"] = d["old_test_ext"]["test_bpc"] - pub["test_bpc_ext"]
        out["clean_eval"][f"{arm}_s{seed}"] = row
    # validité de la reproduction sur bancs publiés pour les checkpoints réentraînés
    for (arm, seed), d in sorted(ce.items()):
        pub = published_old(arm, seed)
        if pub is not None:
            out["published_vs_clean_same_checkpoint"][f"{arm}_s{seed}"] = {
                "old_large": d["old_test_large"]["test_bpc"], "pub_large": pub["test_bpc_large"],
                "delta_large": d["old_test_large"]["test_bpc"] - pub["test_bpc_large"],
                "old_ext": d["old_test_ext"]["test_bpc"], "pub_ext": pub.get("test_bpc_ext"),
                "delta_ext": (d["old_test_ext"]["test_bpc"] - pub["test_bpc_ext"]
                              if pub.get("test_bpc_ext") is not None else None),
                "clean_large": d["clean_test_large"]["test_bpc"],
                "clean_ext": d["clean_test_ext"]["test_bpc"],
            }
    # tableau par bras sur les graines disponibles
    for arm in arms:
        ss = sorted(s for a, s in ce if a == arm)
        entry = {"seeds": ss}
        for m in ("clean_test_large", "clean_test_ext", "old_test_large", "old_test_ext"):
            vals = [ce[(arm, s)][m]["test_bpc"] for s in ss]
            mean = sum(vals) / len(vals)
            sd = math.sqrt(sum((v - mean) ** 2 for v in vals) / len(vals)) if len(vals) > 1 else 0.0
            entry[m] = {"mean": mean, "sd": sd, "values": dict(zip(map(str, ss), vals))}
        out["clean_arm_table"][arm] = entry
    # test apparié d_mlp vs d_nokey sur graines communes
    common = sorted({s for a, s in ce if a == "d_mlp"} & {s for a, s in ce if a == "d_nokey"})
    for m in ("clean_test_large", "clean_test_ext", "old_test_large", "old_test_ext"):
        xs = [ce[("d_mlp", s)][m]["test_bpc"] for s in common]
        ys = [ce[("d_nokey", s)][m]["test_bpc"] for s in common]
        if common:
            r = paired(xs, ys)
            r["seeds"] = common
            r["d_mlp_values"] = xs
            r["d_nokey_values"] = ys
            out["paired_d_mlp_vs_d_nokey"][m] = r
    # toutes paires utiles sur graines communes (banc propre + anciens bancs)
    pairs = [("b", "ctrl"), ("d", "ctrl"), ("d_mlp", "ctrl"), ("d_nokey", "ctrl"),
             ("d", "b"), ("d_mlp", "b"), ("d_nokey", "b"),
             ("d_mlp", "d"), ("d_nokey", "d"), ("d_mlp", "d_nokey")]
    out["paired_all"] = {}
    for x, y in pairs:
        common = sorted({s for a, s in ce if a == x} & {s for a, s in ce if a == y})
        if not common:
            continue
        for m in ("clean_test_large", "clean_test_ext", "old_test_large", "old_test_ext"):
            xs = [ce[(x, s)][m]["test_bpc"] for s in common]
            ys = [ce[(y, s)][m]["test_bpc"] for s in common]
            r = paired(xs, ys)
            r["seeds"] = common
            out["paired_all"].setdefault(f"{x} - {y}", {})[m] = r
    # seed0 : 4 bras publiés + d_nokey si présent
    s0 = {}
    for arm in arms:
        if (arm, 0) in ce:
            d = ce[(arm, 0)]
            s0[arm] = {"clean_test_large": d["clean_test_large"]["test_bpc"],
                       "clean_test_ext": d["clean_test_ext"]["test_bpc"],
                       "old_test_large": d["old_test_large"]["test_bpc"],
                       "old_test_ext": d["old_test_ext"]["test_bpc"]}
    out["seed0_table"] = s0
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"coverage": out["coverage"], "seed0_table": s0,
                      "paired": out["paired_d_mlp_vs_d_nokey"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
