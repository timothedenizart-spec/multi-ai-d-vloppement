"""Agrégats v4 : bras a/b/c (3 graines), priorité 1, normes de gradient."""
from __future__ import annotations

import json
import math

import numpy as np

from common import ROOT, save_json


def mean_std(vals):
    a = np.asarray(vals, dtype=np.float64)
    return {"mean": float(a.mean()), "std": float(a.std()), "n": int(len(a))}


def summary(rows, keys):
    out = {}
    for k in keys:
        vals = [r.get(k) for r in rows if r.get(k) is not None]
        if vals:
            out[k] = mean_std(vals)
    return out


def load_arm_a():
    rows = []
    for s in (0, 1, 2):
        d = json.load(open(ROOT.parent / "assemblage-v3" / "mesures" / f"v3_seed{s}.json"))
        bf = d["orders"]["B"]["B_frozen"]
        rows.append({
            "seed": s,
            "val_bpc_full": bf["val_bpc_full"],
            "val_bpc_sub256": bf["val_bpc_sub256"],
            "test_bpc_e10": bf["test_bpc_e10"],
            "test_bpc_large": bf["test_bpc_large"],
            "selection": bf["selection"],
            "params": d["params"],
            "peak_rss_gib": d["totals"]["peak_rss_gib"],
            "gates": bf.get("gates"),
            "grad_events": bf.get("grad_events"),
        })
    return rows


def load_arm(arm):
    rows = []
    for s in (0, 1, 2):
        p = ROOT / "mesures" / f"arm_{arm}_s{s}.json"
        if not p.exists():
            continue
        d = json.load(open(p))
        f = d["final"]
        rows.append({
            "seed": s,
            "val_bpc_full": f["val_bpc_full"],
            "val_bpc_sub256": f["val_bpc_sub256"],
            "test_bpc_e10": f["test_bpc_e10"],
            "test_bpc_large": f["test_bpc_large"],
            "selection": f.get("selection"),
            "gates": f.get("gates"),
            "params": d["params"],
            "peak_rss_gib": d["totals"]["peak_rss_gib"],
            "peak_rss_gib_proc": d["totals"]["peak_rss_gib_proc"],
            "seconds": d["totals"]["seconds"],
            "stages": d["stages"],
        })
    return rows


def grad_ratio_c(rows):
    out = []
    for r in rows:
        ev = r.get("stages", {}).get("joint", {}).get("grad_events", {})
        picks = {}
        for name in ("step_10", "step_100", "step_300", "step_600"):
            if name not in ev:
                continue
            e = ev[name]
            soc = e.get("socle", {}).get("grad_norm", 0.0)
            gain = e.get("spec_gain", {}).get("grad_norm", 0.0)
            gate = e.get("spec_gate", {}).get("grad_norm", 0.0)
            tot = math.sqrt(gain * gain + gate * gate)
            picks[name] = {
                "socle": soc, "spec_gain": gain, "spec_gate": gate,
                "spec_gain_plus_gate_total": tot,
                "ratio_gain_plus_gate_over_socle": tot / soc if soc > 0 else None,
                "socle_over_gain_plus_gate": soc / tot if tot > 0 else None,
                "ratio_gain_over_socle": gain / soc if soc > 0 else None,
                "socle_over_gain": soc / gain if gain > 0 else None,
                "gain_nonzero": e.get("spec_gain", {}).get("nonzero_grad_elems"),
                "gain_numel": 3500 + 48,
                "ratio_mlp_over_socle": e.get("mlp", {}).get("grad_norm", 0.0) / soc if soc > 0 else None,
            }
        out.append({"seed": r["seed"], "picks": picks})
    return out


def main():
    arm_a = load_arm_a()
    arm_b = load_arm("b")
    arm_c = load_arm("c")
    res = {
        "arms": {"a": arm_a, "b": arm_b, "c": arm_c},
        "summary": {},
        "grad_ratio_c": grad_ratio_c(arm_c),
        "notes": {
            "a": "B_frozen v3 existant (PulseV3, spécialiste 8 978 params, MLP 9 457 params)",
            "b": "B_frozen v4 sans spécialiste (0 paramètre spécialiste, pas de banque, pas de routeur)",
            "c": "B_frozen v4 MLP dense 48->192->48 à porte 48 (18 816 params) + spécialiste dense "
                 "(porte vectorielle 48, out_gain 48, gain_table 350x10) ; init porte 0.8",
            "order_B": "joint 600 pas (batches 3601..4200) puis gel 800 pas (2801..3600), lr socle 1.5e-3, ponts 3e-3",
            "eval_val_full": "une évaluation finale par bras/graine (pas de courbe intermédiaire en v4)",
        },
    }
    keys_base = ("val_bpc_full", "val_bpc_sub256", "test_bpc_e10", "test_bpc_large")
    for arm, rows in (("a", arm_a), ("b", arm_b), ("c", arm_c)):
        s = summary(rows, keys_base)
        sel_vals = [r["selection"]["selection_acc"] for r in rows if r.get("selection")]
        if sel_vals:
            s["selection_acc"] = mean_std(sel_vals)
        s["params_total"] = int(rows[0]["params"]["total"]) if rows else None
        s["params"] = rows[0]["params"] if rows else None
        s["peak_rss_gib"] = mean_std([r["peak_rss_gib"] for r in rows]) if rows else None
        res["summary"][arm] = s
    # comparaisons appariées c-b, c-a, b-a (3 graines)
    def paired(xs, ys, key):
        vals = [x[key] - y[key] for x, y in zip(xs, ys)
                if x.get(key) is not None and y.get(key) is not None]
        return mean_std(vals) if vals else None
    comp = {}
    for name, x, y in (("c_minus_b", arm_c, arm_b), ("c_minus_a", arm_c, arm_a), ("b_minus_a", arm_b, arm_a)):
        if len(x) == len(y) == 3:
            comp[name] = {k: paired(x, y, k) for k in keys_base}
            sx = [r["selection"]["selection_acc"] for r in x if r.get("selection")]
            sy = [r["selection"]["selection_acc"] for r in y if r.get("selection")]
            if len(sx) == len(sy) == 3:
                comp[name]["selection_acc"] = mean_std([a - b for a, b in zip(sx, sy)])
    res["comparisons"] = comp
    # priorité 1
    pp = ROOT / "mesures" / "probe_spec.json"
    if pp.exists():
        res["priority1"] = json.load(open(pp))
    pl = ROOT / "mesures" / "probe_linear.json"
    if pl.exists():
        res["priority1_linear"] = json.load(open(pl))
    # référence v3 : ratio norme grad gain / socle au pas 600 conjoint (3 graines 0-2)
    ref = []
    for s in (0, 1, 2):
        d = json.load(open(ROOT.parent / "assemblage-v3" / "mesures" / f"v3_seed{s}.json"))
        ev = d["orders"]["B"]["B_frozen"]["grad_events"]
        for step in ("step_600", "step_800"):
            if step in ev:
                e = ev[step]
                soc = e["socle"]["grad_norm"]
                gain = e["spec_gain"]["grad_norm"]
                ref.append({"seed": s, "step": step, "ratio_gain_over_socle": gain / soc,
                            "ratio_inverse": soc / gain if gain > 0 else None,
                            "gain_norm": gain, "socle": soc,
                            "nonzero_gain": e["spec_gain"].get("nonzero_grad_elems")})
    res["v3_reference_grad_gain"] = ref
    save_json(ROOT / "mesures" / "resume_v4.json", res)
    # affichage compact
    print("=== TABLEAU BRAS (moyenne ± sigma, 3 graines) ===")
    for arm in ("a", "b", "c"):
        s = res["summary"][arm]
        if not s.get("val_bpc_full"):
            print(arm, "incomplet"); continue
        def fmt(k):
            v = s[k]; return f"{v['mean']:.6f} ± {v['std']:.6f}"
        sel = s.get("selection_acc")
        print(f"{arm}: val_full {fmt('val_bpc_full')} | test40 {fmt('test_bpc_e10')} | "
              f"large {fmt('test_bpc_large')} | val_sub {fmt('val_bpc_sub256')} | "
              f"sel {None if not sel else f'{sel['mean']*100:.2f}% ± {sel['std']*100:.2f}'} | "
              f"params {s['params_total']} | RSS {s['peak_rss_gib']['mean']:.3f} GiB")
    for name, d in comp.items():
        print(name, {k: (f"{v['mean']:+.4f} ± {v['std']:.4f}" if k != "selection_acc"
                         else f"{v['mean']*100:+.2f} ± {v['std']*100:.2f} pt") for k, v in d.items() if v})
    print("=== RATIO GRADIENT BRAS C (gain+porte dense / socle) ===")
    for r in res["grad_ratio_c"]:
        picks = r["picks"]
        for step in ("step_10", "step_100", "step_300", "step_600"):
            if step in picks:
                p = picks[step]
                print(f"c s{r['seed']} {step}: socle/(gain+gate) {p['socle_over_gain_plus_gate']:.1f}x | "
                      f"socle/gain {p['socle_over_gain']:.1f}x "
                      f"(gain {p['spec_gain']:.3e}, gate {p['spec_gate']:.3e}, socle {p['socle']:.3f}, "
                      f"gain_nz {p['gain_nonzero']}/{p['gain_numel']})")
    print("=== REFERENCE V3 ratio gain/socle ===")
    for r in ref:
        print(r)
    if "priority1" in res:
        agg = res["priority1"]["aggregate"]
        print("=== PRIORITÉ 1 (v3 B_frozen, 3 graines) ===")
        for k, e in agg["sweep"].items():
            print(f"gate_scale {k}: test40 {e['test40']['mean']:.6f} large {e['test_large']['mean']:.6f} "
                  f"val_sub {e['val_sub']['mean']:.6f}")
        print("diag:", {k: round(v["mean"], 5) for k, v in agg["diagnostics"].items()})
        for k, v in agg["lm_grad_probe"].items():
            if isinstance(v, dict):
                print("grad group", k, {kk: (f"{vv:.3e}" if isinstance(vv, float) else vv) for kk, vv in v.items()})
        if "priority1_linear" in res:
            print("linear:", res["priority1_linear"]["aggregate"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
