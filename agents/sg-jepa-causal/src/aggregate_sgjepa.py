"""Agregation SG-JEPA selon PLAN §5.4 : moyennes, ecart-type, deltas apparies,
SE, t, p bilateraux, graines gagnantes, verdict honnete.

Lit mesures/runs/{arm}_s{seed}.json (entrainement) et eval_{arm}_s{seed}.json
(evaluation). Recalcule les hasards (retrieval exact + tirage aleatoire 10 000,
sondes majorite/uniforme/tirage aleatoire 10 000), les SE d'accuracy et le
verdict strict PLAN §5.4 :
  reussi  = bpc propre >= 2 SE negatif (vs ctrl, sans degradation > 1 SE externe)
            ET au moins une tache logique > hasard + 2 SE et >= ctrl + 2 SE
  partiel = taches logiques au-dessus du hasard mais bpc non significatif ou
            degrade de <= 1 SE
  echoue  = bpc degrade > 1 SE ou taches au niveau du hasard
Ecrit mesures/resume_sgjepa.json et mesures/resultats.md.
"""
from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from common import ROOT, load_json, save_json
from sgjepa_data import load_bench, source_target_text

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

RETRIEVAL_TASKS = ("analogie", "transformation", "temps", "negation", "categorie")
N_RANDOM_DRAWS = 10_000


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


def acc_se(p, n):
    if p is None or n is None or n <= 0:
        return None
    return math.sqrt(max(float(p) * (1.0 - float(p)), 0.0) / float(n))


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


# --------------------------------------------------------------------------- #
# Hasards explicites : retrieval (exact + 10 000 tirages) et sondes
# --------------------------------------------------------------------------- #
def compute_chances():
    rows = load_bench()
    sp = load_json(ROOT / "assets" / "splits_gravite.json")
    by_id = {int(r["id"]): r for r in rows}
    train_ids = sorted(map(int, sp["train_ids"]))
    gsets = {g: sorted(map(int, sp[f"{g}_test_ids"])) for g in ("G1", "G2", "G3")}
    pair_ids = []
    for r in rows:
        s, t = source_target_text(r)
        if s is not None and t is not None:
            pair_ids.append(int(r["id"]))
    pair_set = set(pair_ids)

    # --- retrieval : meme selection que eval_sgjepa.eval_logical ---
    def retrieval_for(ids, task=None):
        sel = [i for i in ids if i in pair_set and by_id[i]["cible"]]
        if task is not None:
            sel = [i for i in sel if by_id[i]["tache"] == task]
        if not sel:
            return None
        targets = {by_id[i]["cible"] for i in sel}
        cand = [i for i in pair_ids if by_id[i]["cible"] in targets]
        if not cand:
            return None
        labels = [by_id[i]["cible"] for i in cand]
        # hasard exact : tirage uniforme parmi les latents candidats
        chance_exact = float(np.mean(
            [sum(1 for l in labels if l == by_id[i]["cible"]) / len(labels)
             for i in sel]))
        rng = np.random.default_rng(20261218 + len(sel) + len(cand))
        nq = len(sel)
        # tire 10 000 indices de candidats par requete, compare l'etiquette
        draws = rng.integers(0, len(labels), size=(N_RANDOM_DRAWS, nq))
        lab_arr = np.asarray(labels)
        true_labels = np.asarray([by_id[i]["cible"] for i in sel])
        hits = (lab_arr[draws] == true_labels[None, :]).mean(axis=1)
        return {
            "n": int(nq), "candidats": int(len(labels)),
            "hasard_exact_tirage_uniforme": chance_exact,
            "hasard_aleatoire_10000": float(hits.mean()),
            "hasard_aleatoire_10000_std": float(hits.std()),
        }

    ret = {}
    ret["train_global"] = retrieval_for(train_ids)
    for tache in RETRIEVAL_TASKS:
        ret[tache] = retrieval_for(train_ids, tache)
    for g, ids in gsets.items():
        ret[g] = retrieval_for(ids)
        for tache in RETRIEVAL_TASKS:
            ret[f"{g}_{tache}"] = retrieval_for(ids, tache)

    # --- sondes : split interne identique a eval_logical ---
    probes = {}
    for tache in ("categorie", "ordre", "temps", "negation"):
        tids = [i for i in train_ids if by_id[i]["tache"] == tache]
        tr = [i for i in tids if i % 3 != 0]
        te = [i for i in tids if i % 3 == 0]
        if not tr or not te:
            tr, te = tids, tids
        labels = sorted({by_id[i]["etiquette"] for i in tids})
        cnt_tr = Counter(by_id[i]["etiquette"] for i in tr)
        cnt_te = Counter(by_id[i]["etiquette"] for i in te)
        n_tr, n_te = sum(cnt_tr.values()), sum(cnt_te.values())
        n_classes = len(labels)
        rng = np.random.default_rng(20261218 + len(tids) + n_classes)
        l2i = {l: j for j, l in enumerate(labels)}
        yte = np.asarray([l2i[by_id[i]["etiquette"]] for i in te])
        draws = rng.integers(0, max(n_classes, 1), size=(N_RANDOM_DRAWS, len(yte)))
        acc_draws = (draws == yte[None, :]).mean(axis=1)
        probes[tache] = {
            "n_train": int(n_tr), "n_test": int(n_te),
            "n_classes_train": len(cnt_tr),
            "classes_train": sorted(cnt_tr.keys()),
            "majorite_train": max(cnt_tr.values()) / n_tr if n_tr else None,
            "majorite_test": max(cnt_te.values()) / n_te if n_te else None,
            "uniforme": 1.0 / n_classes if n_classes else None,
            "hasard_aleatoire_10000": float(acc_draws.mean()),
            "hasard_aleatoire_10000_std": float(acc_draws.std()),
            "sonde_degeneree_une_classe": len(cnt_tr) <= 1,
            "compteurs_train": dict(cnt_tr),
            "compteurs_test": dict(cnt_te),
        }
    return {"retrieval": ret, "probes": probes,
            "methode": f"retrieval : tirage uniforme parmi les latents candidats, "
                       f"hasard exact + moyenne sur {N_RANDOM_DRAWS} tirages ; "
                       f"sondes : majorite train/test, uniforme, "
                       f"tirage aleatoire {N_RANDOM_DRAWS} ; seuils a p + 2*SE_binomiale"}


def main() -> int:
    evals, trains = load_all()
    res = {"protocol": {
        "arms": ARMS, "seeds": SEEDS,
        "phases": "joint 600 pas (lots 3601..4200, lr socle 1,5e-3 / couche 3e-3) "
                  "puis gele 800 pas (lots 2801..3600, socle fige, lr couche 3e-3) "
                  "pour d_mlp384 et sgjepa_gru ; ctrl = socle seul 600 pas (volet joint) "
                  "comme dans v7/PLAN §5.1",
        "stats": "delta = X - Y apparie par graine ; SE = sigma(ddof=1)/sqrt(n) ; "
                 "t = moyenne/SE ; p bilateral Student df=n-1 ; n=3 ; "
                 "SE d'accuracy = sqrt(p(1-p)/n_eval)",
        "pooling": "injection causale a la frontiere de mot : le latent du mot w "
                   "n'est injecte qu'aux positions posterieures a son dernier token",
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

    res["reference_v7_propre"] = {
        "ctrl_large_mean": 1.869615, "ctrl_ext_mean": 2.022815,
        "d_mlp_large_mean": 1.858707, "d_mlp_ext_mean": 2.013027,
        "d_mlp_minus_ctrl_large_10graines": -0.010748,
        "d_mlp_minus_ctrl_ext_10graines": -0.010975,
    }

    chances = compute_chances()
    res["chances"] = chances

    # --- verdict strict PLAN §5.4 ---
    have_core = all(len(evals[a]) == 3 for a in ARMS)
    verdict = {"applicable": have_core}
    if have_core:
        p_sg_ctrl = res["paired"]["sgjepa_gru_minus_ctrl"]
        p_sg_dmlp = res["paired"]["sgjepa_gru_minus_d_mlp384"]
        dl, de = p_sg_ctrl.get("bpc_large"), p_sg_ctrl.get("bpc_ext")
        dld, ded = p_sg_dmlp.get("bpc_large"), p_sg_dmlp.get("bpc_ext")
        crit_bpc = bool(dl and dl["mean"] <= -2 * dl["se"]
                        and de and de["mean"] <= de["se"])
        crit_bpc_dmlp = bool(dld and dld["mean"] <= -2 * dld["se"]
                             and ded and ded["mean"] <= ded["se"])
        degraded_ctrl = bool(de and de["mean"] > de["se"])
        degraded_dmlp = bool(ded and ded["mean"] > ded["se"])
        logical_hits = []
        logical_success = []
        logical_above_chance = []
        for mname, (kind, path, direction) in METRICS.items():
            if not (mname.startswith("retrieval_") or mname.startswith("probe_")):
                continue
            st = res["per_arm"]["sgjepa_gru"]["metrics"].get(mname)
            ctrl_st = res["per_arm"]["ctrl"]["metrics"].get(mname)
            cmp_ctrl = p_sg_ctrl.get(mname)
            if not (st and ctrl_st and cmp_ctrl):
                continue
            s0 = sorted(evals["sgjepa_gru"].keys())[0]
            if mname.startswith("probe_"):
                t = mname.split("_", 1)[1]
                ch_info = chances["probes"][t]
                ch = ch_info["majorite_test"]
                ch_rand = ch_info["hasard_aleatoire_10000"]
                degenerate = bool(ch_info["sonde_degeneree_une_classe"])
                n_eval = ch_info["n_test"]
            else:
                key = mname[len("retrieval_"):]
                ch_info = chances["retrieval"].get(key) or {}
                ch = ch_info.get("hasard_exact_tirage_uniforme")
                ch_rand = ch_info.get("hasard_aleatoire_10000")
                degenerate = bool(ch is None or key == "G3")
                n_eval = ch_info.get("n")
            se_acc = acc_se(st["mean"], n_eval)
            above_chance = (None if (ch is None or se_acc is None or degenerate)
                            else bool(st["mean"] > ch + 2 * se_acc))
            above_ctrl = bool(cmp_ctrl["mean"] >= 2 * cmp_ctrl["se"]
                              and cmp_ctrl["mean"] > 0)
            logical_hits.append({
                "metric": mname, "sgjepa_mean": st["mean"], "n_eval": n_eval,
                "se_accuracy": se_acc,
                "ctrl_mean": ctrl_st["mean"], "delta_vs_ctrl": cmp_ctrl["mean"],
                "se_vs_ctrl": cmp_ctrl["se"],
                "hasard": ch, "hasard_aleatoire_10000": ch_rand,
                "sonde_degeneree": degenerate,
                "above_chance_2se": above_chance,
                "above_ctrl_2se": above_ctrl,
            })
            if (not degenerate) and above_chance:
                logical_above_chance.append(mname)
            if (not degenerate) and above_chance and above_ctrl:
                logical_success.append(mname)
        logical_ok = bool(logical_success)
        verdict.update({
            "critere_bpc_sg_vs_ctrl": {
                "delta_large": dl["mean"] if dl else None,
                "se_large": dl["se"] if dl else None,
                "delta_ext": de["mean"] if de else None,
                "se_ext": de["se"] if de else None,
                "p_large": dl["p_value_two_sided"] if dl else None,
                "p_ext": de["p_value_two_sided"] if de else None,
                "reussi_bpc_2se": crit_bpc,
                "degrade_plus_1se_ext": degraded_ctrl,
            },
            "critere_bpc_sg_vs_dmlp": {
                "delta_large": dld["mean"] if dld else None,
                "se_large": dld["se"] if dld else None,
                "delta_ext": ded["mean"] if ded else None,
                "se_ext": ded["se"] if ded else None,
                "p_large": dld["p_value_two_sided"] if dld else None,
                "p_ext": ded["p_value_two_sided"] if ded else None,
                "reussi_bpc_2se": crit_bpc_dmlp,
                "degrade_plus_1se_ext": degraded_dmlp,
            },
            "logique_detail": logical_hits,
            "logique_succes": logical_success,
            "logique_au_dessus_hasard_2se": logical_above_chance,
            "composition_dans_critere": False,
            "composition_note": "pas de reference ctrl (couche absente) ni de hasard "
                                "explicite : composition hors critere de succes",
        })
        # Regle litterale PLAN §5.4 (aucune branche bonus pour le bpc seul).
        if crit_bpc and logical_ok:
            v = "reussi"
        elif degraded_ctrl or degraded_dmlp:
            v = "echoue"
        elif logical_ok:
            v = "partiel"
        elif (not crit_bpc) and logical_above_chance:
            v = "partiel"
        else:
            v = "echoue"
        verdict["verdict"] = v
        verdict["regle_plan_5_4"] = (
            "reussi = (bpc_large <= -2 SE vs ctrl ET bpc_ext <= +1 SE vs ctrl) "
            "ET au moins une tache logique > hasard + 2 SE(d'accuracy) ET >= ctrl + 2 SE(appariees) ; "
            "partiel = taches logiques au-dessus du hasard mais bpc non significatif "
            "ou degrade de <= 1 SE ; echoue = bpc degrade > 1 SE ou taches au niveau du hasard ; "
            "sondes degenerees (1 classe) et G3 non calculable exclus ; composition sans "
            "controle ctrl hors critere.")
        verdict["note"] = (
            "n=3 graines ; hasards retrieval explicites (tirage uniforme + 10 000 tirages) ; "
            "sondes avec majorite test, uniforme et tirage aleatoire 10 000 ; "
            "seuils de hasard a p + 2 SE binomiale ; G3 non calculable "
            "(une seule gravite dans le train).")
    res["verdict"] = verdict

    save_json(ROOT / "mesures" / "resume_sgjepa.json", res)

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
    lines.append("## Hasards calcules")
    lines.append("")
    lines.append("```json")
    lines.append(json.dumps(chances, ensure_ascii=False, indent=2))
    lines.append("```")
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
    (ROOT / "mesures" / "resultats.md").write_text("\n".join(lines) + "\n",
                                                   encoding="utf-8")
    print("[aggregate] wrote mesures/resume_sgjepa.json et mesures/resultats.md")
    print("[aggregate] verdict =", res["verdict"].get("verdict"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
