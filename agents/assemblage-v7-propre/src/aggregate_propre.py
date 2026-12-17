"""Agrégat v7-propre : réévaluations sur le banc propre verif-v2 (sans réentraînement).

Même méthode que aggregate_v7 : delta apparié X − Y par graine, bpc plus bas = mieux,
SE = écart-type apparié (ddof=1)/√n, t = moyenne/SE, p bilatéral Student df = n − 1,
graines gagnantes = delta < 0. Compare aussi aux chiffres v7 publiés sur l'ancien banc
et aux checkpoints v6 (référence propre verif-v2, d_mlp retenu).

Écrit mesures/resume_propre.json.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
AGENTS = HERE.parent
REPO = AGENTS.parent
V7 = AGENTS / "assemblage-v7"
V6 = AGENTS / "assemblage-v6"
WORKSPACE = REPO.parent
CLEAN_DIR = HERE / "mesures" / "clean_eval"
OUT = HERE / "mesures" / "resume_propre.json"
V2_CLEAN = WORKSPACE / "fresh" / "agents" / "verif-v2" / "mesures" / "clean_eval"

METRICS_CLEAN = ("clean_large", "clean_ext")
METRICS_OLD = ("old_large", "old_ext", "val_full")


# --- stats (identiques à aggregate_v7) ------------------------------------------------
def mean_std(vals):
    a = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(a.mean()), "std": float(a.std()),
        "std_ddof1": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
        "n": int(len(a)),
    }


def _betacf(a, b, x):
    maxit, eps, fpmin = 200, 3e-14, 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, maxit + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betainc(a, b, x):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    bt = math.exp(lbeta + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def t_two_sided_p(t: float, df: int) -> float:
    x = df / (df + t * t)
    return float(_betainc(df / 2.0, 0.5, x))


def paired_deltas(deltas, seeds):
    a = np.asarray(deltas, dtype=np.float64)
    n = len(a)
    sd1 = float(a.std(ddof=1)) if n > 1 else 0.0
    se = sd1 / math.sqrt(n) if n > 1 else 0.0
    t = float(a.mean() / se) if se > 0 else None
    p = t_two_sided_p(t, n - 1) if t is not None else None
    return {
        "per_seed": [{"seed": int(s), "delta": float(d)} for s, d in zip(seeds, deltas)],
        "mean": float(a.mean()), "std": float(a.std()), "std_ddof1": sd1,
        "se": se, "n": n, "wins": int((a < 0).sum()),
        "t_stat": t, "p_value_two_sided": p,
        "min": float(a.min()), "max": float(a.max()),
    }


# --- chargement -----------------------------------------------------------------------
def load_clean():
    entries = {}
    for p in sorted(CLEAN_DIR.glob("clean_eval_*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        key = f"{d['tag']}_s{d['seed']}"
        entries[key] = {
            "family": d["family"], "tag": d["tag"], "arm": d["arm"],
            "seed": int(d["seed"]), "stage": d.get("stage"),
            "params": int(d["params"]), "seconds": d.get("seconds"),
            "peak_rss_gib": d.get("peak_rss_gib"),
            "clean_large": float(d["clean_test_large"]["test_bpc"]),
            "clean_ext": float(d["clean_test_ext"]["test_bpc"]),
            "old_large": (float(d["old_test_large"]["test_bpc"])
                          if "old_test_large" in d else None),
            "old_ext": (float(d["old_test_ext"]["test_bpc"])
                        if "old_test_ext" in d else None),
            "checkpoint": d.get("checkpoint"),
        }
    return entries


def published_v7():
    """Chiffres v7 publiés (ancien banc) relus dans agents/assemblage-v7/mesures."""
    pub = {}

    def add(key, final, seed, tag):
        pub[key] = {
            "tag": tag, "seed": seed,
            "old_large": float(final["test_bpc_large"]),
            "old_ext": float(final["test_bpc_ext"]),
            "val_full": float(final["val_bpc_full"]),
            "val_sub256": float(final["val_bpc_sub256"]),
            "test40": float(final["test_bpc_e10"]),
        }

    arms = [("ctrl", range(10)), ("d_mlp384", range(10)), ("d_mlp512", range(3)),
            ("k_ce", range(3)), ("k_noce", range(3)), ("ce_nokey", range(3))]
    for arm, seeds in arms:
        tag = f"v7_{arm}"
        for s in seeds:
            p = V7 / "mesures" / f"arm_{arm}_s{s}.json"
            if p.exists():
                f = json.loads(p.read_text(encoding="utf-8"))["final"]
                add(f"{tag}_s{s}", f, s, tag)
    for s in range(3):
        p = V7 / "mesures" / f"ext_d_mlp384_s{s}.json"
        if p.exists():
            snaps = json.loads(p.read_text(encoding="utf-8"))["snapshots"]
            for step in ("3200", "4000"):
                if step in snaps:
                    tag = f"v7ext{step}_d_mlp384"
                    add(f"{tag}_s{s}", snaps[step], s, tag)
    return pub


def published_v6():
    pub = {}
    arms = [("ctrl", range(3)), ("b", range(3)), ("d", range(3)),
            ("d_mlp", range(5)), ("d_nokey", range(5))]
    for arm, seeds in arms:
        for s in seeds:
            p = V6 / "mesures" / f"arm_{arm}_s{s}.json"
            if p.exists():
                f = json.loads(p.read_text(encoding="utf-8"))["final"]
                pub[f"v6_{arm}_s{s}"] = {
                    "old_large": float(f["test_bpc_large"]),
                    "old_ext": float(f["test_bpc_ext"]),
                    "val_full": float(f["val_bpc_full"]),
                }
    return pub


def v2_clean_eval():
    out = {}
    if V2_CLEAN.exists():
        for p in sorted(V2_CLEAN.glob("clean_eval_*.json")):
            d = json.loads(p.read_text(encoding="utf-8"))
            out[f"v6_{d['arm']}_s{d['seed']}"] = d
    return out


# --- comparaisons ---------------------------------------------------------------------
def tag_series(entries, tag, seeds=None):
    out = {}
    for k, e in entries.items():
        if e["tag"] == tag and (seeds is None or e["seed"] in seeds):
            out[e["seed"]] = e
    return out


def compare(entries, tag_x, tag_y, metrics, seeds=None, seeds_x=None, seeds_y=None,
            pub=None):
    sx = tag_series(entries, tag_x, seeds_x if seeds_x is not None else seeds)
    sy = tag_series(entries, tag_y, seeds_y if seeds_y is not None else seeds)
    common = sorted(set(sx) & set(sy))
    res = {}
    for m in metrics:
        if pub is not None:
            pairs = [(pub[f"{tag_x}_s{s}"][m], pub[f"{tag_y}_s{s}"][m])
                     for s in common
                     if f"{tag_x}_s{s}" in pub and f"{tag_y}_s{s}" in pub]
            if len(pairs) != len(common) or not pairs:
                continue
        else:
            pairs = [(sx[s][m], sy[s][m]) for s in common
                     if sx[s].get(m) is not None and sy[s].get(m) is not None]
            if len(pairs) != len(common) or not pairs:
                continue
        deltas = [a - b for a, b in pairs]
        r = paired_deltas(deltas, common)
        r["x_values"] = [a for a, _ in pairs]
        r["y_values"] = [b for _, b in pairs]
        res[m] = r
    return res


def compare_interaction(entries, metrics, pub=None):
    """(k_ce - k_noce) - (ce_nokey - d_mlp384), graines 0-2, apparié par graine."""
    tags = ("v7_k_ce", "v7_k_noce", "v7_ce_nokey", "v7_d_mlp384")
    seeds = sorted(set(tag_series(entries, tags[0])) &
                   set(tag_series(entries, tags[1])) &
                   set(tag_series(entries, tags[2])) &
                   set(tag_series(entries, tags[3])))
    res = {}
    for m in metrics:
        deltas = []
        ok = True
        for s in seeds:
            if pub is not None:
                keys = [f"{t}_s{s}" for t in tags]
                if not all(k in pub for k in keys):
                    ok = False
                    break
                v = [pub[k][m] for k in keys]
            else:
                v = [entries[f"{t}_s{s}"].get(m) for t in tags]
                if any(x is None for x in v):
                    ok = False
                    break
            k_ce, k_noce, ce_nokey, d_mlp = v
            deltas.append((k_ce - k_noce) - (ce_nokey - d_mlp))
        if ok and deltas:
            res[m] = paired_deltas(deltas, seeds)
    return res


def tables(entries, tags, metrics):
    out = {}
    for tag in tags:
        ser = tag_series(entries, tag)
        if not ser:
            continue
        seeds = sorted(ser)
        row = {"seeds": seeds, "params": ser[seeds[0]]["params"]}
        for m in metrics:
            vals = [ser[s][m] for s in seeds if ser[s].get(m) is not None]
            if len(vals) == len(seeds) and vals:
                row[m] = {**mean_std(vals),
                          "values": {str(s): ser[s][m] for s in seeds}}
        out[tag] = row
    return out


def tables_pub(pub, tags, metrics):
    out = {}
    for tag in tags:
        ser = {int(k.rsplit("_s", 1)[1]): v for k, v in pub.items()
               if k.rsplit("_s", 1)[0] == tag}
        if not ser:
            continue
        seeds = sorted(ser)
        row = {"seeds": seeds}
        for m in metrics:
            vals = [ser[s][m] for s in seeds]
            row[m] = {**mean_std(vals), "values": {str(s): ser[s][m] for s in seeds}}
        out[tag] = row
    return out


# --- main -----------------------------------------------------------------------------
def main():
    entries = load_clean()
    pub = published_v7()
    pub6 = published_v6()
    v2 = v2_clean_eval()

    pairings_clean = {}
    pairings_old = {}

    def add_pair(label, tx, ty, seeds=None, metrics_clean=METRICS_CLEAN,
                 metrics_old=METRICS_OLD):
        c = compare(entries, tx, ty, metrics_clean, seeds=seeds)
        o = compare(entries, tx, ty, metrics_old, seeds=seeds, pub=pub)
        if c:
            pairings_clean[label] = c
        if o:
            pairings_old[label] = o

    add_pair("T1 d_mlp384 - ctrl", "v7_d_mlp384", "v7_ctrl", seeds=range(10))
    add_pair("T2 k_noce - d_mlp384", "v7_k_noce", "v7_d_mlp384", seeds=range(3))
    add_pair("T2 ce_nokey - d_mlp384", "v7_ce_nokey", "v7_d_mlp384", seeds=range(3))
    add_pair("T2 k_ce - k_noce", "v7_k_ce", "v7_k_noce", seeds=range(3))
    add_pair("T2 k_ce - ce_nokey", "v7_k_ce", "v7_ce_nokey", seeds=range(3))
    add_pair("T2 k_ce - d_mlp384", "v7_k_ce", "v7_d_mlp384", seeds=range(3))
    add_pair("T2 k_ce - ctrl", "v7_k_ce", "v7_ctrl", seeds=range(3))
    add_pair("T2 k_noce - ctrl", "v7_k_noce", "v7_ctrl", seeds=range(3))
    add_pair("T2 ce_nokey - ctrl", "v7_ce_nokey", "v7_ctrl", seeds=range(3))
    add_pair("T3 3200 - 800", "v7ext3200_d_mlp384", "v7_d_mlp384", seeds=range(3))
    add_pair("T3 4000 - 800", "v7ext4000_d_mlp384", "v7_d_mlp384", seeds=range(3))
    add_pair("T3 4000 - 3200", "v7ext4000_d_mlp384", "v7ext3200_d_mlp384", seeds=range(3))
    add_pair("T3 3200 - ctrl", "v7ext3200_d_mlp384", "v7_ctrl", seeds=range(3))
    add_pair("T3 4000 - ctrl", "v7ext4000_d_mlp384", "v7_ctrl", seeds=range(3))
    add_pair("T4 d_mlp512 - d_mlp384", "v7_d_mlp512", "v7_d_mlp384", seeds=range(3))
    add_pair("T4 d_mlp512 - ctrl", "v7_d_mlp512", "v7_ctrl", seeds=range(3))

    # interaction factorielle
    ic = compare_interaction(entries, METRICS_CLEAN)
    io = compare_interaction(entries, METRICS_OLD, pub=pub)
    if ic:
        pairings_clean["T2 interaction (k_ce-k_noce)-(ce_nokey-d_mlp384)"] = ic
    if io:
        pairings_old["T2 interaction (k_ce-k_noce)-(ce_nokey-d_mlp384)"] = io

    # référence v6 sur banc propre (réévaluation fraîche des checkpoints v6)
    pairings_v6 = {}
    for label, tx, ty, seeds in (
        ("V6 d_mlp - d_nokey", "v6_d_mlp", "v6_d_nokey", range(5)),
        ("V6 d_mlp - ctrl", "v6_d_mlp", "v6_ctrl", range(3)),
        ("V6 d_nokey - ctrl", "v6_d_nokey", "v6_ctrl", range(3)),
        ("V6 b - ctrl", "v6_b", "v6_ctrl", range(3)),
        ("V6 d - ctrl", "v6_d", "v6_ctrl", range(3)),
        ("V6 d_mlp - b", "v6_d_mlp", "v6_b", range(3)),
        ("V6 d_mlp - d", "v6_d_mlp", "v6_d", range(3)),
        ("V6 d - b", "v6_d", "v6_b", range(3)),
    ):
        r = compare(entries, tx, ty, METRICS_CLEAN, seeds=seeds)
        if r:
            pairings_v6[label] = r

    # v7 vs v6 (référence propre)
    pairings_v7_v6 = {}
    for label, tx, ty, sx, sy in (
        ("V7 d_mlp384 - V6 d_mlp (0-4)", "v7_d_mlp384", "v6_d_mlp", range(5), range(5)),
        ("V7 d_mlp384 - V6 d_mlp (0-2)", "v7_d_mlp384", "v6_d_mlp", range(3), range(3)),
        ("V7 d_mlp384 - V6 d_nokey (0-4)", "v7_d_mlp384", "v6_d_nokey", range(5), range(5)),
        ("V7 d_mlp512 - V6 d_mlp (0-2)", "v7_d_mlp512", "v6_d_mlp", range(3), range(3)),
        ("V7 d_mlp384 - V6 d (0-2)", "v7_d_mlp384", "v6_d", range(3), range(3)),
        ("V7 d_mlp384 - V6 b (0-2)", "v7_d_mlp384", "v6_b", range(3), range(3)),
        ("V7 d_mlp384 - V6 ctrl (0-2)", "v7_d_mlp384", "v6_ctrl", range(3), range(3)),
        ("V7 ctrl - V6 ctrl (0-2)", "v7_ctrl", "v6_ctrl", range(3), range(3)),
    ):
        r = compare(entries, tx, ty, METRICS_CLEAN, seeds_x=sx, seeds_y=sy)
        if r:
            pairings_v7_v6[label] = r

    # même comparaison sur les anciens bancs publiés (v7 publié vs v6 publié)
    pairings_v7_v6_old = {}
    merged_pub = {**pub6, **pub}
    for label, tx, ty, sx, sy in (
        ("V7 d_mlp384 - V6 d_mlp (0-2)", "v7_d_mlp384", "v6_d_mlp", range(3), range(3)),
        ("V7 d_mlp384 - V6 d_nokey (0-2)", "v7_d_mlp384", "v6_d_nokey", range(3), range(3)),
        ("V7 ctrl - V6 ctrl (0-2)", "v7_ctrl", "v6_ctrl", range(3), range(3)),
    ):
        c = compare(entries, tx, ty, METRICS_OLD, seeds_x=sx, seeds_y=sy, pub=merged_pub)
        if c:
            pairings_v7_v6_old[label] = c

    # contrôle de reproduction sur les anciens bancs (graine 0 de chaque bras)
    repro = {}
    max_delta = 0.0
    for key, e in sorted(entries.items()):
        if e["old_large"] is None or e["old_ext"] is None:
            continue
        ref = None
        ref_src = None
        if key in pub:
            ref = pub[key]
            ref_src = "v7 publié (mesures v7)"
        elif key in v2:
            ref = {
                "old_large": float(v2[key]["old_test_large"]["test_bpc"]),
                "old_ext": float(v2[key]["old_test_ext"]["test_bpc"]),
            }
            ref_src = "verif-v2 clean_eval (mêmes checkpoints v6)"
        elif key in pub6:
            ref = pub6[key]
            ref_src = "v6 publié"
        if ref is None:
            continue
        dl = e["old_large"] - ref["old_large"]
        de = e["old_ext"] - ref["old_ext"]
        repro[key] = {
            "old_large": e["old_large"], "old_large_ref": ref["old_large"],
            "delta_old_large": dl,
            "old_ext": e["old_ext"], "old_ext_ref": ref["old_ext"],
            "delta_old_ext": de, "ref_source": ref_src,
        }
        max_delta = max(max_delta, abs(dl), abs(de))

    # contrôle croisé banc propre v6 vs JSON verif-v2 commités
    cross = {"n": 0, "max_abs_delta_large": 0.0, "max_abs_delta_ext": 0.0}
    for key, e in sorted(entries.items()):
        if e["family"] != "v6" or key not in v2:
            continue
        dl = e["clean_large"] - float(v2[key]["clean_test_large"]["test_bpc"])
        de = e["clean_ext"] - float(v2[key]["clean_test_ext"]["test_bpc"])
        cross["n"] += 1
        cross["max_abs_delta_large"] = max(cross["max_abs_delta_large"], abs(dl))
        cross["max_abs_delta_ext"] = max(cross["max_abs_delta_ext"], abs(de))

    v7_tags = ["v7_ctrl", "v7_d_mlp384", "v7_d_mlp512", "v7_k_ce", "v7_k_noce",
               "v7_ce_nokey", "v7ext3200_d_mlp384", "v7ext4000_d_mlp384"]
    v6_tags = ["v6_ctrl", "v6_b", "v6_d", "v6_d_mlp", "v6_d_nokey"]

    out = {
        "meta": {
            "note": "Revalidation des checkpoints v7 (et v6) sur le banc propre verif-v2, "
                    "sans réentraînement. bpc plus bas = mieux ; delta = X - Y ; "
                    "gagnantes = X < Y. Banc propre : 8-grammes de tokens BPE exclus contre "
                    "train.txt et val_sub256 (règle verif-v2, commit c14a11a).",
            "clean_bench": {
                "test_large_v3_clean": {
                    "phrases": 116, "tokens": 4207,
                    "sha256": "db24705829b619412f713804117ae9138e104362aa92f1c323857bf25cd432dd",
                },
                "test_ext_v6_clean": {
                    "phrases": 232, "tokens": 10818,
                    "sha256": "c56cb312385b208fed10873f75f9ff4b1c33c1d85ca733526ddf6a530248bf26",
                },
            },
            "old_bench": "anciens bancs publiés v7 : large 275 ph./24 827 tok., ext 462 ph./40 620 tok. (fuités)",
            "stats": "SE appariée ddof=1/sqrt(n), t = moyenne/SE, p bilatéral Student df=n-1",
        },
        "coverage": {
            "n_checkpoints": len(entries),
            "tags": {t: len(tag_series(entries, t)) for t in v7_tags + v6_tags},
            "files": sorted(entries),
        },
        "clean_eval": {
            k: {f: e[f] for f in ("family", "tag", "arm", "seed", "stage", "params",
                                  "clean_large", "clean_ext", "old_large", "old_ext",
                                  "seconds", "peak_rss_gib")}
            for k, e in sorted(entries.items())
        },
        "published_old_v7": {k: pub[k] for k in sorted(pub)},
        "tables_clean": tables(entries, v7_tags, METRICS_CLEAN),
        "tables_old_published": tables_pub(pub, v7_tags, METRICS_OLD),
        "tables_v6_clean": tables(entries, v6_tags, METRICS_CLEAN),
        "pairings_clean": pairings_clean,
        "pairings_old_published": pairings_old,
        "pairings_v6_clean": pairings_v6,
        "pairings_v7_vs_v6_clean": pairings_v7_v6,
        "pairings_v7_vs_v6_old_published": pairings_v7_v6_old,
        "repro_old": {
            "max_abs_delta": max_delta, "n_checks": len(repro), "details": repro,
        },
        "verif_v2_crosscheck": cross,
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    def show(title, d):
        print(f"\n== {title} ==")
        for label, met in d.items():
            for m, r in met.items():
                p = "NA" if r["p_value_two_sided"] is None else f"{r['p_value_two_sided']:.4g}"
                t = "NA" if r["t_stat"] is None else f"{r['t_stat']:.2f}"
                print(f"{label:45s} {m:12s} n={r['n']} delta={r['mean']:+.6f} "
                      f"SE={r['se']:.6f} wins={r['wins']}/{r['n']} t={t} p={p}")

    show("pairings_clean", pairings_clean)
    show("pairings_old_published", pairings_old)
    show("pairings_v6_clean", pairings_v6)
    show("pairings_v7_vs_v6_clean", pairings_v7_v6)
    show("pairings_v7_vs_v6_old_published", pairings_v7_v6_old)
    print(f"\nrepro_old max|delta| = {max_delta:.3e} sur {len(repro)} contrôles")
    print(f"verif-v2 crosscheck v6 : {cross}")
    for tag in v7_tags + v6_tags:
        ser = tag_series(entries, tag)
        if not ser:
            continue
        ss = sorted(ser)
        cl = [ser[s]["clean_large"] for s in ss]
        ce = [ser[s]["clean_ext"] for s in ss]
        print(f"table {tag:24s} seeds {ss[0]}-{ss[-1]} ({len(ss)}) "
              f"propre large {np.mean(cl):.6f} ext {np.mean(ce):.6f} "
              f"params {ser[ss[0]]['params']}")


if __name__ == "__main__":
    main()
