"""Build the result tables and apply the pre-registered verdict rules to the CSVs."""

import csv
import os
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
RES = os.path.join(ROOT, "results")


def read(name):
    path = os.path.join(RES, name)
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def agg(rows, key):
    vals = [f(r[key]) for r in rows if r[key] not in ("", None)]
    vals = [v for v in vals if v == v]
    if not vals:
        return float("nan"), float("nan"), 0
    return float(np.mean(vals)), float(np.std(vals)), len(vals)


def md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def main():
    lang = read("language.csv")
    rep = read("representation.csv")
    cost = read("cost.csv")
    coll = read("collapse.csv")

    main_lang = [r for r in lang if r["tag"] == "main"]
    arms = ["base", "base_wide", "aux", "aux_sh", "inject"]
    by_arm = defaultdict(list)
    for r in main_lang:
        by_arm[r["arm"]].append(r)

    lines = []
    # ---------- family (a): language ----------
    rows = []
    stats = {}
    for arm in arms:
        rs = by_arm.get(arm, [])
        if not rs:
            continue
        tv, tvs, n = agg(rs, "test_bpc")
        vv, vvs, _ = agg(rs, "val_bpc")
        stats[arm] = {
            "test": tv, "test_sd": tvs, "val": vv, "val_sd": vvs, "n": n,
            "params": int(float(rs[0]["params_lm"])),
            "params_total": int(float(rs[0]["params_total"])),
            "steps": int(float(rs[0]["steps_done"])),
            "lam": rs[0]["lam"],
        }
        rows.append([
            arm, stats[arm]["params"], stats[arm]["params_total"],
            f"{vv:.4f} ± {vvs:.4f}" if n > 1 else f"{vv:.4f}",
            f"{tv:.4f} ± {tvs:.4f}" if n > 1 else f"{tv:.4f}", n,
        ])
    lines.append("## (a) Langue — bits par caractère (plus bas = mieux)\n")
    lines.append(md_table(["bras", "params LM", "params total", "val bpc", "test bpc", "graines"], rows))

    d_aux = stats.get("base", {}).get("test", np.nan) - stats.get("aux", {}).get("test", np.nan)
    d_sh = stats.get("base", {}).get("test", np.nan) - stats.get("aux_sh", {}).get("test", np.nan)
    d_inj = stats.get("base", {}).get("test", np.nan) - stats.get("inject", {}).get("test", np.nan)
    d_w_aux = stats.get("base_wide", {}).get("test", np.nan) - stats.get("aux", {}).get("test", np.nan)
    d_w_sh = stats.get("base_wide", {}).get("test", np.nan) - stats.get("aux_sh", {}).get("test", np.nan)
    d_w_inj = stats.get("base_wide", {}).get("test", np.nan) - stats.get("inject", {}).get("test", np.nan)
    lines.append(
        f"\nÉcarts test (base - bras), positif = mieux : aux {d_aux:+.4f}, aux_sh {d_sh:+.4f}, "
        f"inject {d_inj:+.4f}; vs base_wide : aux {d_w_aux:+.4f}, aux_sh {d_w_sh:+.4f}, "
        f"inject {d_w_inj:+.4f}.\n"
    )

    # ---------- family (b): representations ----------
    main_rep = [r for r in rep if r["tag"] == "main"]
    rep_by_arm = defaultdict(list)
    for r in main_rep:
        rep_by_arm[r["arm"]].append(r)
    rows = []
    for arm in arms:
        rs = rep_by_arm.get(arm, [])
        if not rs:
            continue
        pa, pas, n = agg(rs, "probe_acc")
        pm, _, _ = agg(rs, "probe_majority")
        pc, pcs, _ = agg(rs, "target_cos_pred")
        cc, ccs, _ = agg(rs, "target_cos_copy")
        rows.append([
            arm, f"{pa:.4f} ± {pas:.4f}" if n > 1 else f"{pa:.4f}", f"{pm:.4f}",
            f"{pc:.4f}" if pc == pc else "-", f"{cc:.4f}" if cc == cc else "-",
        ])
    lines.append("\n## (b) Représentations — sonde linéaire gelée + prédiction de visée\n")
    lines.append(md_table(
        ["bras", "sonde POS (acc)", "classe majoritaire", "cos prédiction", "cos copie naïve"], rows))
    pred_cos = {}
    copy_cos = {}
    for arm in ("aux", "aux_sh", "inject"):
        rs = rep_by_arm.get(arm, [])
        if rs:
            pred_cos[arm] = agg(rs, "target_cos_pred")[0]
            copy_cos[arm] = agg(rs, "target_cos_copy")[0]
    probe_delta = {}
    for arm in ("base", "base_wide", "aux", "aux_sh", "inject"):
        if rep_by_arm.get(arm) and rep_by_arm.get("base"):
            probe_delta[arm] = agg(rep_by_arm[arm], "probe_acc")[0] - agg(rep_by_arm["base"], "probe_acc")[0]
    lines.append("\nSonde : écart vs base (points d'exactitude) — " + ", ".join(
        f"{a} {v:+.4f}" for a, v in probe_delta.items()))

    # ---------- family (c): collapse ----------
    main_coll = [r for r in coll if r["tag"] == "main"]
    lines.append("\n## (c) Effondrement et stabilité (latents de l'encodeur cible)\n")
    rows = []
    for arm in ("aux", "aux_sh", "inject"):
        for r in sorted([x for x in main_coll if x["arm"] == arm], key=lambda x: (x["seed"], int(x["step"]))):
            rows.append([
                arm, r["seed"], r["step"],
                f"{f(r['eff_rank_target']):.2f}", f"{f(r['eff_rank_ratio_target']):.2f}",
                f"{f(r['var_target']):.4f}", f"{f(r['std_min_target']):.4f}",
                f"{f(r['dead_frac_target']):.2f}",
                f"{f(r['target_cos_pred']):.3f}", f"{f(r['target_cos_copy']):.3f}",
            ])
    lines.append(md_table(
        ["bras", "graine", "pas", "rang eff.", "rang/dim", "var moy.", "std min",
         "dim mortes", "cos préd.", "cos copie"], rows))

    final_coll = {}
    for arm in ("aux", "aux_sh", "inject"):
        rs = [x for x in main_coll if x["arm"] == arm]
        if rs:
            last = {}
            for x in rs:
                s = int(x["step"])
                if x["seed"] not in last or s >= int(last[x["seed"]]["step"]):
                    last[x["seed"]] = x
            final_coll[arm] = {
                "ratio": float(np.mean([f(v["eff_rank_ratio_target"]) for v in last.values()])),
                "dead": float(np.mean([f(v["dead_frac_target"]) for v in last.values()])),
                "std_min": float(np.mean([f(v["std_min_target"]) for v in last.values()])),
            }
            lines.append(f"\n{arm} final : rang effectif / dimension = {final_coll[arm]['ratio']:.2f}, "
                         f"dimensions mortes = {final_coll[arm]['dead']:.2f}, std min = {final_coll[arm]['std_min']:.4f}.")

    # ---------- costs ----------
    main_cost = [r for r in cost if r["tag"] == "main"]
    cost_by_arm = defaultdict(list)
    for r in main_cost:
        cost_by_arm[r["arm"]].append(r)
    rows = []
    base_sps = agg(cost_by_arm.get("base", [{"sec_per_step": "nan"}]), "sec_per_step")[0] if cost_by_arm.get("base") else float("nan")
    for arm in arms:
        rs = cost_by_arm.get(arm, [])
        if not rs:
            continue
        sps, _, n = agg(rs, "sec_per_step")
        tot, _, _ = agg(rs, "total_sec")
        rss, _, _ = agg(rs, "max_rss_mb")
        rows.append([arm, int(float(rs[0]["params_lm"])), int(float(rs[0]["params_jepa"])),
                     int(float(rs[0]["params_total"])),
                     f"{sps:.3f}", f"{tot/60:.1f}", f"{rss:.0f}",
                     f"{sps/base_sps:.2f}x" if base_sps == base_sps else "-"])
    lines.append("\n## Coût\n")
    lines.append(md_table(["bras", "params LM", "params JEPA", "params total", "s/pas",
                           "min/run", "RSS max (MB)", "coût/pas vs base"], rows))

    # ---------- lambda sweep (read from run JSONs: they carry config.lam) ----------
    import glob as _glob
    import json as _json

    sweep = []
    for path in sorted(_glob.glob(os.path.join(RES, "runs", "*.json"))):
        with open(path, encoding="utf-8") as fh:
            d = _json.load(fh)
        cfg = d["config"]
        if cfg["arm"] != "aux_sh":
            continue
        if cfg["tag"] == "lambda" or (cfg["tag"] == "main" and cfg["seed"] == 0):
            sweep.append((cfg["lam"], d["language"], d["representation"], cfg["seed"]))
    if sweep:
        lines.append("\n## Effet du coefficient λ (bras `aux_sh`, perte auxiliaire sur les états cachés)\n")
        rows = []
        for lam, lg, rp, seed in sorted(sweep, key=lambda x: x[0]):
            pc = rp.get("target_cos_pred", "")
            rows.append([f"{lam:g}", seed, f"{f(lg['val_bpc']):.4f}", f"{f(lg['test_bpc']):.4f}",
                         f"{f(pc):.3f}" if pc != "" else "-",
                         f"{f(rp.get('eff_rank_target_final', 'nan')):.2f}", lg["params_total"]])
        lines.append(md_table(["λ", "graine", "val bpc", "test bpc", "cos prédiction",
                               "rang eff. cible", "params total"], rows))

    # ---------- verdict ----------
    lines.append("\n## Verdict selon les critères écrits avant les runs\n")
    checks = []
    gain_ok = d_aux >= 0.05 and d_w_aux >= 0.05
    gain_sh = d_sh >= 0.05 and d_w_sh >= 0.05
    gain_inj = d_inj >= 0.05 and d_w_inj >= 0.05
    checks.append(("(a) gain ≥ 0.05 bpc test vs base et vs base_wide",
                   f"aux {d_aux:+.4f} / {d_w_aux:+.4f} · aux_sh {d_sh:+.4f} / {d_w_sh:+.4f} · "
                   f"inject {d_inj:+.4f} / {d_w_inj:+.4f}",
                   gain_ok or gain_sh or gain_inj))
    tgt = {a: pred_cos.get(a, float("nan")) - copy_cos.get(a, float("nan")) for a in pred_cos}
    checks.append(("(b) prédiction > copie naïve de ≥ 0.05 en cosinus",
                   ", ".join(f"{a} {v:+.3f}" for a, v in tgt.items()) or "pas de bras JEPA",
                   any(v >= 0.05 for v in tgt.values())))
    coll_ok = all(v["ratio"] >= 0.25 and v["dead"] <= 0.5 for v in final_coll.values()) if final_coll else False
    checks.append(("(c) pas d'effondrement (rang ≥ 25 % de la dim, dim mortes ≤ 50 %)",
                   ", ".join(f"{a} rang {v['ratio']:.2f} / mortes {v['dead']:.2f}" for a, v in final_coll.items()),
                   coll_ok))
    for name, detail, ok in checks:
        lines.append(f"- {'OK ' if ok else 'NON'} — {name} : {detail}")
    n_ok = sum(1 for _, _, ok in checks if ok)
    verdict = "réussi" if n_ok == 3 else ("partiel" if n_ok >= 1 else "échoue")
    lines.append(f"\n**Compte des critères : {n_ok}/3 -> {verdict}.**")
    if not coll_ok:
        lines.append(
            "**Clause écrite d'avance : un effondrement mesuré rend le verdict « échoue », "
            "même si le compte des critères donne « partiel ».**"
        )
        verdict = "échoue"
    lines.append(f"\n**Verdict final : {verdict}.**")

    text = "\n".join(lines)
    with open(os.path.join(RES, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
