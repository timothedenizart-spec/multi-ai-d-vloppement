"""Agregation SG-JEPA selon PLAN §5.4 : moyennes, ecart-type, deltas apparies,
SE, t, p bilateraux, graines gagnantes, verdict honnete.
Lit mesures/runs/{arm}_s{seed}.json (entrainement) et eval_{arm}_s{seed}.json (evaluation).
Ecrit mesures/resume_sgjepa.json et mesures/resultats.md.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from common import ROOT, load_json, save_json

RUNS = ROOT / "mesures" / "runs"
ARMS = ["ctrl", "d_mlp384", "sgjepa_gru"]
SEEDS = [0, 1, 2]
# direction : +1 = plus grand est mieux, -1 = plus petit est mieux
METRICS = {
    "bpc_large": ("eval", ("bpc", "test_bpc_large"), -1),
    "bpc_ext": ("eval", ("bpc", "test_bpc_ext"), -1),
    "val_bpc_full": ("eval", ("bpc", "val_bpc_full"), -1),
    "val_bpc_sub256": ("eval", ("bpc", "val_bpc_sub256"), -1),
    "retrieval_train_global": ("logical", ("logical", "retrieval", "train_global", "acc"), +1),
    "retrieval_G1": ("logical", ("logical", "retrieval", "G1", "acc"), +1),
    "retrieval_G2": ("logical", ("logical", "retrieval", "G2", "acc"), +1),
    "retrieval_analogie": ("logical", ("logical", "retrieval", "analogie", "acc"), +1),
    "retrieval_transformation": ("logical", ("logical", "retrieval", "transformation", "acc"), +1),
    "retrieval_temps": ("logical", ("logical", "retrieval", "temps", "acc"), +1),
    "retrieval_negation": ("logical", ("logical", "retrieval", "negation", "acc"), +1),
    "retrieval_categorie": ("logical", ("logical", "retrieval", "categorie", "acc"), +1),
    "probe_categorie": ("logical", ("logical", "probes", "categorie", "acc_interne"), +1),
    "probe_ordre": ("logical", ("logical", "probes", "ordre", "acc_interne"), +1),
    "probe_temps": ("logical", ("logical", "probes", "temps", "acc_interne"), +1),
    "probe_negation": ("logical", ("logical", "probes", "negation", "acc_interne"), +1),
    "composition_mse": ("logical", ("logical", "composition", "composition_mse_moy"), -1),
    "inverse_mse": ("logical", ("logical", "composition", "inverse_mse_moy"), -1),
    "noncomm_diff": ("logical", ("logical", "composition", "noncomm_diff_moy"), +1),
    "pertes_latentes_mse": ("logical", ("logical", "pertes_latentes", "banc_train_mse"), -1),
}


def dig(obj, path):
    cur = obj
    for k in path:
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return cur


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


def t_two_sided_p(t, df):
    x = df / (df + t * t)
    return float(_betainc(df / 2.0, 0.5, x))


def summary(vals):
    a = np.asarray(vals, dtype=np.float64)
    a = a[~np.isnan(a)]
    if len(a) == 0:
        return None
    return {"mean": float(a.mean()), "std_ddof0": float(a.std(ddof=0)),
            "std_ddof1": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
            "n": int(len(a))}


def paired(xs, ys, direction):
    pairs = [(x, y) for x, y in zip(xs, ys) if x is not None and y is not None
             and not (isinstance(x, float) and math.isnan(x))
             and not (isinstance(y, float) and math.isnan(y))]
    if len(pairs) < 2:
        return None
    d = np.asarray([x - y for x, y in pairs], dtype=np.float64)
    n = len(d)
    sd1 = float(d.std(ddof=1))
    se = sd1 / math.sqrt(n)
    t = float(d.mean() / se) if se > 0 else None
    p = t_two_sided_p(t, n - 1) if t is not None else None
    wins = int((d * direction > 0).sum())
    return {"mean": float(d.mean()), "std_ddof0": float(d.std(ddof=0)),
            "std_ddof1": sd1, "se": se, "n": n, "t_stat": t,
            "p_value_two_sided": p, "wins": wins, "per_seed": [float(v) for v in d],
            "direction": "higher_is_better" if direction > 0 else "lower_is_better"}


def load_all():
    evals, trains = {}, {}
    for arm in ARMS:
        evals[arm], trains[arm] = {}, {}
        for s in SEEDS:
            ep = RUNS / f"eval_{arm}_s{s}.json"
            tp = RUNS / f"{arm}_s{s}.json"
            if ep.exists():
                evals[arm][s] = load_json(ep)
            if tp.exists():
                trains[arm][s] = load_json(tp)
    return evals, trains


def main() -> int:
    evals, trains = load_all()
    res = {"protocol": {
        "arms": ARMS, "seeds": SEEDS,
        "phases": "joint 600 pas (lots 3601..4200, lr socle 1,5e-3 / couche 3e-3) "
                  "puis gele 800 pas (lots 2801..3600, socle fige, lr couche 3e-3) "
                  "pour d_mlp384 et sgjepa_gru ; ctrl = socle seul 600 pas (volet joint) "
                  "comme dans v7/PLAN §5.1",
        "stats": "delta = X - Y apparie par graine ; SE = sigma(ddof=1)/sqrt(n) ; "
                 "t = moyenne/SE ; p bilateral Student df=n-1 ; n=3",
    }, "per_arm": {}, "paired": {}, "verdict": {}}

    for arm in ARMS:
        arm_out = {"seeds_available": sorted(evals[arm].keys()), "metrics": {}}
        for mname, (kind, path, direction) in METRICS.items():
            vals = []
            for s in SEEDS:
                if s in evals[arm]:
                    vals.append(dig(evals[arm][s], path))
                else:
                    vals.append(None)
            st = summary([v for v in vals if v is not None])
            if st is not None:
                st["per_seed"] = vals
                arm_out["metrics"][mname] = st
        # cout / temps / rss depuis les JSON d'entrainement
        if trains[arm]:
            tot_s = [trains[arm][s]["total_seconds"] for s in SEEDS if s in trains[arm]]
            rss = [trains[arm][s]["peak_rss_gib"] for s in SEEDS if s in trains[arm]]
            arm_out["train_seconds"] = summary(tot_s)
            arm_out["peak_rss_gib"] = summary(rss)
            last = trains[arm][min(trains[arm])]
            arm_out["params"] = last.get("params")
            arm_out["gates"] = {str(s): trains[arm][s].get("gates") for s in SEEDS
                                if s in trains[arm]}
            arm_out["state_hash"] = {str(s): trains[arm][s].get("state_hash") for s in SEEDS
                                     if s in trains[arm]}
        res["per_arm"][arm] = arm_out

    for x, y in (("d_mlp384", "ctrl"), ("sgjepa_gru", "ctrl"), ("sgjepa_gru", "d_mlp384")):
        pair = {}
        for mname, (kind, path, direction) in METRICS.items():
            xs, ys = [], []
            for s in SEEDS:
                xs.append(dig(evals[x].get(s, {}), path) if s in evals[x] else None)
                ys.append(dig(evals[y].get(s, {}), path) if s in evals[y] else None)
            st = paired(xs, ys, direction)
            if st is not None:
                pair[mname] = st
        res["paired"][f"{x}_minus_{y}"] = pair

    # Seuils de reference v7 propre : ctrl 1,869615 / 2,022815, d_mlp 1,858707 / 2,013027
    # (3 graines 0-2, verif-v2) et apparies v7 sur 10 graines : -0,010748 / -0,010975.
    res["reference_v7_propre"] = {
        "ctrl_large_mean": 1.869615, "ctrl_ext_mean": 2.022815,
        "d_mlp_large_mean": 1.858707, "d_mlp_ext_mean": 2.013027,
        "d_mlp_minus_ctrl_large_10graines": -0.010748,
        "d_mlp_minus_ctrl_ext_10graines": -0.010975,
    }

    # --- hasards des sondes sur le split interne (majorite / uniforme) ---
    import csv as _csv
    from collections import Counter
    rows = list(_csv.DictReader((ROOT / "assets" / "banc_logique_mots.csv").open(encoding="utf-8")))
    sp = load_json(ROOT / "assets" / "splits_gravite.json")
    tr_ids = set(map(int, sp["train_ids"]))
    by_id = {int(r["id"]): r for r in rows}
    chances = {"probes": {}}
    for tache, labkey in (("categorie", "etiquette"), ("ordre", "etiquette"),
                          ("temps", "etiquette"), ("negation", "etiquette")):
        tids = [int(r["id"]) for r in rows if r["tache"] == tache and int(r["id"]) in tr_ids]
        tr = [i for i in tids if i % 3 != 0]
        te = [i for i in tids if i % 3 == 0]
        if not tr or not te:
            tr = tids
        cnt = Counter(by_id[i][labkey] for i in tr)
        n = sum(cnt.values())
        chances["probes"][tache] = {
            "n_classes_train": len(cnt),
            "majorite": max(cnt.values()) / n if n else None,
            "uniforme": 1.0 / len(cnt) if cnt else None,
            "sonde_degeneree_une_classe": len(cnt) <= 1,
            "compteurs": dict(cnt),
        }
    res["chances"] = chances

    # --- verdict automatique PLAN §5.4 (si 3 graines presentes pour les 3 bras) ---
    have_core = all(len(evals[a]) == 3 for a in ARMS)
    verdict = {"applicable": have_core}
    if have_core:
        p_sg_ctrl = res["paired"]["sgjepa_gru_minus_ctrl"]
        p_sg_dmlp = res["paired"]["sgjepa_gru_minus_d_mlp384"]
        dl = p_sg_ctrl.get("bpc_large")
        de = p_sg_ctrl.get("bpc_ext")
        dld = p_sg_dmlp.get("bpc_large")
        ded = p_sg_dmlp.get("bpc_ext")
        crit_bpc = bool(dl and dl["mean"] <= -2 * dl["se"] and de and de["mean"] <= de["se"])
        crit_bpc_dmlp = bool(dld and dld["mean"] <= -2 * dld["se"] and ded and ded["mean"] <= ded["se"])
        degraded_ctrl = bool(de and de["mean"] > de["se"])
        degraded_dmlp = bool(ded and ded["mean"] > ded["se"])
        logical_hits = []
        logical_success = []
        for mname in ("retrieval_train_global", "retrieval_G1", "retrieval_analogie",
                      "retrieval_transformation", "probe_categorie", "probe_ordre",
                      "probe_temps", "probe_negation"):
            st = res["per_arm"]["sgjepa_gru"]["metrics"].get(mname)
            ctrl_st = res["per_arm"]["ctrl"]["metrics"].get(mname)
            cmp_ctrl = p_sg_ctrl.get(mname)
            if not (st and ctrl_st and cmp_ctrl):
                continue
            if mname.startswith("probe_"):
                t = mname.split("_", 1)[1]
                ch = chances["probes"][t]["majorite"]
                degenerate = chances["probes"][t]["sonde_degeneree_une_classe"]
            else:
                ch = None
                degenerate = False
            above_chance = None if ch is None else bool(st["mean"] > ch + 2 * st["std_ddof1"])
            above_ctrl = bool(cmp_ctrl["mean"] >= 2 * cmp_ctrl["se"])
            logical_hits.append({
                "metric": mname, "sgjepa_mean": st["mean"], "std_ddof1": st["std_ddof1"],
                "ctrl_mean": ctrl_st["mean"], "delta_vs_ctrl": cmp_ctrl["mean"],
                "se_vs_ctrl": cmp_ctrl["se"], "hasard_majorite": ch,
                "sonde_degeneree_une_classe": degenerate,
                "above_chance_2se": above_chance, "above_ctrl_2se": above_ctrl})
            if (not degenerate) and ch is not None and above_chance and above_ctrl:
                logical_success.append(mname)
        logical_ok = bool(logical_success)
        logical_above_ctrl = any(h["above_ctrl_2se"] and not h["sonde_degeneree_une_classe"]
                                 for h in logical_hits)
        verdict.update({
            "critere_bpc_sg_vs_ctrl": {"delta_large": dl["mean"] if dl else None,
                                       "se_large": dl["se"] if dl else None,
                                       "delta_ext": de["mean"] if de else None,
                                       "se_ext": de["se"] if de else None,
                                       "p_large": dl["p_value_two_sided"] if dl else None,
                                       "p_ext": de["p_value_two_sided"] if de else None,
                                       "reussi_bpc_2se": crit_bpc,
                                       "degrade_plus_1se_ext": degraded_ctrl},
            "critere_bpc_sg_vs_dmlp": {"delta_large": dld["mean"] if dld else None,
                                       "se_large": dld["se"] if dld else None,
                                       "delta_ext": ded["mean"] if ded else None,
                                       "se_ext": ded["se"] if ded else None,
                                       "p_large": dld["p_value_two_sided"] if dld else None,
                                       "p_ext": ded["p_value_two_sided"] if ded else None,
                                       "reussi_bpc_2se": crit_bpc_dmlp,
                                       "degrade_plus_1se_ext": degraded_dmlp},
            "logique_detail": logical_hits,
            "logique_succes": logical_success,
            "logique_au_dessus_ctrl_2se": bool(logical_above_ctrl),
        })
        if (crit_bpc or crit_bpc_dmlp) and logical_ok:
            v = "reussi"
        elif (degraded_ctrl or degraded_dmlp) and not logical_ok:
            v = "echoue"
        elif logical_ok or logical_above_ctrl or crit_bpc or crit_bpc_dmlp:
            v = "partiel"
        else:
            v = "echoue"
        verdict["verdict"] = v
        verdict["note"] = ("regle PLAN §5.4 ; n=3 graines, un gain non significatif a 2 SE "
                           "est dit non significatif ; sondes ordre/negation degenerees "
                           "(une seule classe dans le train) exclues du critere de succes ; "
                           "G3 non calculable (une seule gravite dans le train) ; retrieval "
                           "compte vs ctrl seulement (hasard non explicite dans le JSON)")
    res["verdict"] = verdict

    save_json(ROOT / "mesures" / "resume_sgjepa.json", res)

    # --- table markdown ---
    lines = ["# Resultats SG-JEPA (genere par src/aggregate_sgjepa.py)", ""]
    lines.append("## Moyennes par bras (moyenne ± ecart-type ddof=0, n=3)")
    lines.append("")
    lines.append("| metrique | " + " | ".join(ARMS) + " |")
    lines.append("|---|" + "---|" * len(ARMS))
    for mname in METRICS:
        row = []
        for arm in ARMS:
            st = res["per_arm"][arm]["metrics"].get(mname)
            row.append("n/a" if not st else f"{st['mean']:.6f} ± {st['std_ddof0']:.6f}")
        lines.append(f"| {mname} | " + " | ".join(row) + " |")
    lines.append("")
    lines.append("## Ecarts apparies (delta = X - Y, SE, gagnantes, t, p bilateral)")
    lines.append("")
    for comp, pair in res["paired"].items():
        lines.append(f"### {comp}")
        lines.append("")
        lines.append("| metrique | delta | SE | gagnantes | t | p | par graine |")
        lines.append("|---|---:|---:|---:|---:|---:|---|")
        for mname, st in pair.items():
            ts = "n/a" if st["t_stat"] is None else f"{st['t_stat']:.2f}"
            ps = "n/a" if st["p_value_two_sided"] is None else f"{st['p_value_two_sided']:.4g}"
            psd = ", ".join(f"{v:+.6f}" for v in st["per_seed"])
            lines.append(f"| {mname} | {st['mean']:+.6f} | {st['se']:.6f} | "
                         f"{st['wins']}/{st['n']} | {ts} | {ps} | {psd} |")
        lines.append("")
    lines.append("## Verdict")
    lines.append("")
    lines.append("```json")
    lines.append(json.dumps(res["verdict"], ensure_ascii=False, indent=2))
    lines.append("```")
    (ROOT / "mesures" / "resultats.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("[aggregate] wrote mesures/resume_sgjepa.json et mesures/resultats.md")
    print("[aggregate] verdict =", res["verdict"].get("verdict"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
