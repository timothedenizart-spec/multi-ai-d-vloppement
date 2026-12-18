"""Recalcul independant des statistiques depuis mesures/runs/*.json

Lit les JSON bruts de la branche sg-jepa-runs, recalcule moyennes, ecart-types,
deltas apparies, SE, t, p bilateraux (scipy.stats.ttest_rel), graines gagnantes,
verdict, et compare a resume_sgjepa.json / resultats.md.
Verifie aussi l'integrite des JSON d'entrainement et la reference v7 propre.
Usage : python src/verif_stats.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
AGENT = HERE.parent
WORKTREE = AGENT.parents[1]
WS = WORKTREE.parent
RUNS_AGENT = WORKTREE / "agents" / "sg-jepa-runs"
if not RUNS_AGENT.exists():
    RUNS_AGENT = WORKTREE.parent / "sg-jepa-runs" / "agents" / "sg-jepa-runs"
RD = RUNS_AGENT / "mesures" / "runs"
ARMS = ["ctrl", "d_mlp384", "sgjepa_gru"]
SEEDS = [0, 1, 2]
METRICS = {
    "bpc_large": (("bpc", "test_bpc_large"), -1),
    "bpc_ext": (("bpc", "test_bpc_ext"), -1),
    "val_bpc_full": (("bpc", "val_bpc_full"), -1),
    "val_bpc_sub256": (("bpc", "val_bpc_sub256"), -1),
    "retrieval_train_global": (("logical", "retrieval", "train_global", "acc"), +1),
    "retrieval_G1": (("logical", "retrieval", "G1", "acc"), +1),
    "retrieval_G2": (("logical", "retrieval", "G2", "acc"), +1),
    "retrieval_analogie": (("logical", "retrieval", "analogie", "acc"), +1),
    "retrieval_transformation": (("logical", "retrieval", "transformation", "acc"), +1),
    "retrieval_temps": (("logical", "retrieval", "temps", "acc"), +1),
    "retrieval_negation": (("logical", "retrieval", "negation", "acc"), +1),
    "retrieval_categorie": (("logical", "retrieval", "categorie", "acc"), +1),
    "probe_categorie": (("logical", "probes", "categorie", "acc_interne"), +1),
    "probe_ordre": (("logical", "probes", "ordre", "acc_interne"), +1),
    "probe_temps": (("logical", "probes", "temps", "acc_interne"), +1),
    "probe_negation": (("logical", "probes", "negation", "acc_interne"), +1),
    "composition_mse": (("logical", "composition", "composition_mse_moy"), -1),
    "inverse_mse": (("logical", "composition", "inverse_mse_moy"), -1),
    "noncomm_diff": (("logical", "composition", "noncomm_diff_moy"), +1),
    "pertes_latentes_mse": (("logical", "pertes_latentes", "banc_train_mse"), -1),
}


def dig(o, p):
    cur = o
    for k in p:
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return cur


def main() -> int:
    evals, trains = {}, {}
    raw = {}
    for arm in ARMS:
        evals[arm], trains[arm] = {}, {}
        for s in SEEDS:
            ev = json.loads((RD / f"eval_{arm}_s{s}.json").read_text(encoding="utf-8"))
            tr = json.loads((RD / f"{arm}_s{s}.json").read_text(encoding="utf-8"))
            evals[arm][s] = ev
            trains[arm][s] = tr
            raw[f"eval_{arm}_s{s}"] = ev
    old = json.loads((RUNS_AGENT / "mesures" / "resume_sgjepa.json").read_text(encoding="utf-8"))

    res = {"recalc": {}, "compare_published": {}, "train_integrity": {}, "ref_v7": {}}
    # ---- per arm means/std ddof0 / ddof1 ----
    means = {}
    for arm in ARMS:
        means[arm] = {}
        for m, (path, direction) in METRICS.items():
            vals = [dig(evals[arm][s], path) for s in SEEDS]
            if any(v is None for v in vals):
                continue
            a = np.array(vals, float)
            means[arm][m] = {
                "mean": float(a.mean()), "std_ddof0": float(a.std(ddof=0)),
                "std_ddof1": float(a.std(ddof=1)), "per_seed": vals,
            }
    res["recalc"]["per_arm"] = means

    # ---- paired deltas ----
    diffs = {}
    for x, y in (("d_mlp384", "ctrl"), ("sgjepa_gru", "ctrl"), ("sgjepa_gru", "d_mlp384")):
        key = f"{x}_minus_{y}"
        diffs[key] = {}
        for m, (path, direction) in METRICS.items():
            xs = [dig(evals[x][s], path) for s in SEEDS]
            ys = [dig(evals[y][s], path) for s in SEEDS]
            if any(v is None for v in xs) or any(v is None for v in ys):
                continue
            d = np.array([a - b for a, b in zip(xs, ys)], float)
            n = len(d)
            se = float(d.std(ddof=1) / math.sqrt(n))
            if se > 0:
                t = float(d.mean() / se)
                p = float(2 * stats.t.sf(abs(t), df=n - 1))
            else:
                t = None
                p = None
            diffs[key][m] = {
                "mean": float(d.mean()), "se": se, "t": t, "p": p,
                "wins": int((d * direction > 0).sum()), "n": n,
                "per_seed": [float(v) for v in d],
            }
    res["recalc"]["paired"] = diffs

    # ---- compare with resume_sgjepa.json ----
    cmpres = {"max_abs_diff_paired_mean": 0.0, "max_abs_diff_paired_se": 0.0,
              "max_abs_diff_mean": 0.0, "max_abs_diff_std0": 0.0, "mismatches": []}
    for key, pair in diffs.items():
        for m, v in pair.items():
            pub = old["paired"].get(key, {}).get(m)
            if pub is None:
                cmpres["mismatches"].append(f"missing paired {key} {m}")
                continue
            cmpres["max_abs_diff_paired_mean"] = max(cmpres["max_abs_diff_paired_mean"], abs(pub["mean"] - v["mean"]))
            cmpres["max_abs_diff_paired_se"] = max(cmpres["max_abs_diff_paired_se"], abs(pub["se"] - v["se"]))
            if pub.get("wins") != v["wins"]:
                cmpres["mismatches"].append(f"wins {key} {m}")
            if (pub.get("p_value_two_sided") is None) != (v["p"] is None):
                cmpres["mismatches"].append(f"p None {key} {m}")
            elif v["p"] is not None and abs(pub["p_value_two_sided"] - v["p"]) > 1e-12:
                cmpres["mismatches"].append(f"p {key} {m}: {pub['p_value_two_sided']} vs {v['p']}")
    for arm in ARMS:
        for m, v in means[arm].items():
            pub = old["per_arm"][arm]["metrics"].get(m)
            if pub is None:
                cmpres["mismatches"].append(f"missing mean {arm} {m}")
                continue
            cmpres["max_abs_diff_mean"] = max(cmpres["max_abs_diff_mean"], abs(pub["mean"] - v["mean"]))
            cmpres["max_abs_diff_std0"] = max(cmpres["max_abs_diff_std0"], abs(pub["std_ddof0"] - v["std_ddof0"]))
    res["compare_published"] = cmpres

    # ---- verdict recomputed independently from PLAN 5.4 ----
    d = diffs["sgjepa_gru_minus_ctrl"]
    bpc_sig = d["bpc_large"]["mean"] <= -2 * d["bpc_large"]["se"]
    ext_deg = d["bpc_ext"]["mean"] > d["bpc_ext"]["se"]
    d2 = diffs["sgjepa_gru_minus_d_mlp384"]
    bpc_sig2 = d2["bpc_large"]["mean"] <= -2 * d2["bpc_large"]["se"]
    # logical success: probes non-degenerate above chance+2SE and >= ctrl+2SE
    # chance computed from verif_bench.json
    vb = json.loads((AGENT / "mesures" / "verif_bench.json").read_text(encoding="utf-8"))
    logical = {}
    for m in ("probe_categorie", "probe_ordre", "probe_temps", "probe_negation"):
        t = m.split("_", 1)[1]
        ch = vb["splits"]["probe_stats"][t]["majority_chance"]
        deg = vb["splits"]["probe_stats"][t]["single_class_probe"]
        st = means["sgjepa_gru"][m]
        # PLAN says accuracy > chance + 2 SE. SE of accuracy is not defined by PLAN for a single run;
        # two readings: between-seed std (used by agent) or binomial se.
        if ch is None:
            above_chance_seed = False
            above_chance_binom = False
        else:
            above_chance_seed = st["mean"] > ch + 2 * st["std_ddof1"]
            n_items = vb["splits"]["probe_stats"][t]["probe_te_n"]
            binom_se = math.sqrt(ch * (1 - ch) / max(n_items, 1))
            above_chance_binom = st["mean"] > ch + 2 * binom_se
        above_ctrl = diffs["sgjepa_gru_minus_ctrl"][m]["mean"] >= 2 * diffs["sgjepa_gru_minus_ctrl"][m]["se"]
        logical[m] = {
            "sgjepa_mean": st["mean"], "chance_majority": ch, "degenerate": deg,
            "above_chance_2sd_seed": bool(above_chance_seed),
            "above_chance_2se_binomial": bool(above_chance_binom),
            "above_ctrl_2se": bool(above_ctrl),
            "would_pass_seed": bool(not deg and above_chance_seed and above_ctrl),
            "would_pass_binom": bool(not deg and above_chance_binom and above_ctrl),
        }
    logical_ok_seed = any(v["would_pass_seed"] for v in logical.values())
    logical_ok_binom = any(v["would_pass_binom"] for v in logical.values())
    # literal PLAN: reussi requires bpc AND logical
    res["verdict_recalc"] = {
        "bpc_significant_vs_ctrl": bool(bpc_sig),
        "bpc_significant_vs_dmlp": bool(bpc_sig2),
        "degraded_ext_gt_1se": bool(ext_deg),
        "logical_detail": logical,
        "logical_ok_seed_reading": bool(logical_ok_seed),
        "logical_ok_binomial_reading": bool(logical_ok_binom),
        "literal_reussi": bool(bpc_sig and logical_ok_seed),
        "literal_echoue_if_logical_at_chance": bool(not logical_ok_seed),
        "published_verdict": old["verdict"].get("verdict"),
        "note": ("PLAN 5.4 definit reussi = bpc significatif ET logique>hasard+2SE ET >=ctrl+2SE ; "
                 "echoue = bpc degrade>1SE OU taches au niveau du hasard. Ici bpc significatif "
                 "mais aucune tache logique au-dessus du controle : aucune des 3 cases ne colle "
                 "litteralement ; l'agent a code une priorite bpc -> partiel."),
    }

    # ---- training JSON integrity ----
    integ = {}
    for arm in ARMS:
        for s in SEEDS:
            t = trains[arm][s]
            ev = evals[arm][s]
            events = t["events"]
            joint = [e for e in events if e["phase"] == "joint"]
            frozen = [e for e in events if e["phase"] == "frozen"]
            checks = {
                "joint_steps_param": t.get("joint_steps"),
                "frozen_steps_param": t.get("frozen_steps"),
                "stages": list(t["stages"].keys()),
                "joint_stage_steps": t["stages"].get("joint", {}).get("steps"),
                "joint_start_batch": t["stages"].get("joint", {}).get("start_batch"),
                "frozen_stage_steps": t["stages"].get("frozen", {}).get("steps"),
                "frozen_start_batch": t["stages"].get("frozen", {}).get("start_batch"),
                "events_joint_last_batch": joint[-1]["batch"] if joint else None,
                "events_frozen_last_batch": frozen[-1]["batch"] if frozen else None,
                "events_joint_count": len(joint),
                "events_frozen_count": len(frozen),
                "params_total": t["params"].get("total"),
                "params_ok": (t["params"]["base"] + t["params"].get("couche", t["params"].get("mlp", 0))
                              == t["params"]["total"]),
                "gates": t.get("gates"),
                "peak_rss_gib": t.get("peak_rss_gib"),
                "total_seconds": t.get("total_seconds"),
                "state_hash": t.get("state_hash"),
                "threads": t.get("threads"),
                "eval_banc_sha_ok": ev["logical"].get("banc_sha_ok"),
                "eval_tokens_large": ev["bpc"].get("test_tokens_large"),
                "eval_tokens_ext": ev["bpc"].get("test_tokens_ext"),
                "eval_phrases_large": ev["bpc"].get("test_phrases_large"),
                "eval_phrases_ext": ev["bpc"].get("test_phrases_ext"),
                "eval_val_windows": ev["bpc"].get("val_windows"),
            }
            integ[f"{arm}_s{s}"] = checks
    res["train_integrity"] = integ

    # ---- reference v7 propre (0b6a833 JSONs in repo worktree) ----
    repo = WS / "repo" / "agents" / "assemblage-v7-propre" / "mesures" / "clean_eval"
    if not repo.exists():
        repo = WS / "sg-jepa-verif" / "agents" / "assemblage-v7-propre" / "mesures" / "clean_eval"
    if repo.exists():
        maxdiff = 0.0
        per = {}
        for arm, tag in (("ctrl", "v7_ctrl"), ("d_mlp384", "v7_d_mlp384")):
            per[arm] = {}
            for s in SEEDS:
                p = repo / f"clean_eval_{tag}_s{s}.json"
                v7 = json.loads(p.read_text(encoding="utf-8"))
                here_l = evals[arm][s]["bpc"]["test_bpc_large"]
                here_e = evals[arm][s]["bpc"]["test_bpc_ext"]
                v7_l = v7["clean_test_large"]["test_bpc"]
                v7_e = v7["clean_test_ext"]["test_bpc"]
                dl, de = abs(here_l - v7_l), abs(here_e - v7_e)
                maxdiff = max(maxdiff, dl, de)
                per[arm][str(s)] = {"here_large": here_l, "v7_large": v7_l,
                                    "here_ext": here_e, "v7_ext": v7_e,
                                    "abs_diff_large": dl, "abs_diff_ext": de}
        res["ref_v7"] = {
            "note": "ctrl et d_mlp384 retrainés ici vs JSON clean_eval v7-propre (0b6a833)",
            "per_arm_seed": per,
            "max_abs_diff_bpc": maxdiff,
            "checkpoints_equal_v7_weights": "verifie separement (hash state_dict) : identiques pour ctrl et d_mlp384",
        }
    else:
        res["ref_v7"] = {"error": "clean_eval v7-propre introuvable dans worktree repo"}

    (AGENT / "mesures" / "verif_stats.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "compare_published": res["compare_published"],
        "verdict_recalc": res["verdict_recalc"],
        "ref_v7_max_abs_diff": res["ref_v7"].get("max_abs_diff_bpc"),
        "bpc_means": {a: {m: round(means[a][m]["mean"], 6) for m in ("bpc_large", "bpc_ext", "val_bpc_full")} for a in ARMS},
        "paired_bpc": {k: {m: (round(v[m]["mean"], 6), round(v[m]["se"], 6), v[m]["wins"], v[m]["p"]) for m in ("bpc_large", "bpc_ext")} for k, v in diffs.items()},
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
