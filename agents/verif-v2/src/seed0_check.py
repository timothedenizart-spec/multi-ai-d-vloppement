"""Contrôle de reproduction graine 0 (environnement PC Windows de cette vérification).

Deux sources de contrôle :
1. Les JSON de réexécution graine 0 du dossier verif-assemblage (mêmes checkpoints
   work/base/base_s0.pt et work/full/v6_*_s0.pt que cette session) comparés aux JSON
   publiés v5/v6.
2. Nos évaluations fraîches des mêmes checkpoints sur les bancs publiés
   (mesures/clean_eval/clean_eval_*_s0.json -> champs old_test_large/old_test_ext)
   comparées aux valeurs publiées.

Écrit mesures/seed0_repro.json.
"""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
V6 = REPO / "agents" / "assemblage-v6"
V5 = REPO / "agents" / "assemblage-v5"
VERIF = REPO / "agents" / "verif-assemblage"
HERE = Path(__file__).resolve().parents[1]
OUT = HERE / "mesures" / "seed0_repro.json"

KEYS = ("test_bpc_large", "test_bpc_ext", "val_bpc_full", "val_bpc_sub256", "test_bpc_e10")


def published(arm):
    if arm == "d_mlp":
        d = json.loads((V6 / "mesures" / f"arm_{arm}_s0.json").read_text(encoding="utf-8"))
        f = d["final"]
        return {"metrics": {k: f[k] for k in KEYS}, "params_total": d["params"]["total"],
                "source": "v6 arm_d_mlp_s0.json"}
    d = json.loads((V5 / "mesures" / f"arm_{arm}_s0.json").read_text(encoding="utf-8"))
    ext = json.loads((V6 / "mesures" / f"testext_v5_{arm}_s0.json").read_text(encoding="utf-8"))
    f = d["final"]
    return {"metrics": {**{k: f[k] for k in KEYS if k != "test_bpc_ext"},
                        "test_bpc_ext": ext["test_bpc_ext"]},
            "params_total": d["params"]["total"],
            "source": f"v5 arm_{arm}_s0.json + testext_v5_{arm}_s0.json"}


def main():
    out = {"rerun_seed0_verif_assemblage": {}, "fresh_eval_published_bench_s0": {}}
    rdir = VERIF / "mesures" / "rerun_seed0"
    for arm in ("ctrl", "b", "d", "d_mlp"):
        r = json.loads((rdir / f"arm_{arm}_s0.json").read_text(encoding="utf-8"))
        rf = r["final"]
        pub = published(arm)
        rer = {"metrics": {k: rf[k] for k in KEYS}, "params_total": r["params"]["total"]}
        out["rerun_seed0_verif_assemblage"][arm] = {
            "rerun": rer, "published": pub,
            "delta_rerun_minus_published": {k: rer["metrics"][k] - pub["metrics"][k] for k in KEYS},
            "max_abs_delta_bpc": max(abs(rer["metrics"][k] - pub["metrics"][k]) for k in KEYS),
            "params_equal": rer["params_total"] == pub["params_total"],
        }
        # évaluation fraîche de cette session sur les bancs publiés
        ce_path = HERE / "mesures" / "clean_eval" / f"clean_eval_{arm}_s0.json"
        if ce_path.exists():
            ce = json.loads(ce_path.read_text(encoding="utf-8"))
            fresh = {"test_bpc_large": ce["old_test_large"]["test_bpc"],
                     "test_bpc_ext": ce["old_test_ext"]["test_bpc"]}
            ref = {"test_bpc_large": pub["metrics"]["test_bpc_large"],
                   "test_bpc_ext": pub["metrics"]["test_bpc_ext"]}
            out["fresh_eval_published_bench_s0"][arm] = {
                "fresh": fresh, "published": ref,
                "delta": {k: fresh[k] - ref[k] for k in ref},
                "params_total": ce["params"],
                "params_equal": ce["params"] == pub["params_total"],
            }
    bm = rdir / "base_s0_metrics.json"
    if bm.exists():
        b = json.loads(bm.read_text(encoding="utf-8"))
        out["base_s0_rerun"] = {k: b.get(k) for k in
                                ("step", "params", "val_bpc_full", "test_bpc", "elapsed_s",
                                 "peak_rss_gib", "seed", "threads")}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for arm, d in out["rerun_seed0_verif_assemblage"].items():
        print(f"{arm:6s} rerun-old max|delta| {d['max_abs_delta_bpc']:.6f} params={d['params_equal']}")
    for arm, d in out["fresh_eval_published_bench_s0"].items():
        print(f"{arm:6s} fresh-old delta large {d['delta']['test_bpc_large']:+.6f} "
              f"ext {d['delta']['test_bpc_ext']:+.6f} params={d['params_equal']}")
    print("base_s0", out.get("base_s0_rerun"))


if __name__ == "__main__":
    main()
