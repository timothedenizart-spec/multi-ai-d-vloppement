"""Compare l'exécution normale et l'exécution par étapes, et écrit les mesures.

Usage :
  .venv/bin/python agents/liquid-lnn/etapes/compare_etapes.py \
      --run .work_etapes/read4 --normal .work_etapes/normal_read4 \
      --out-mesures agents/liquid-lnn/etapes/mesures
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=".work_etapes/read4")
    ap.add_argument("--normal", default=".work_etapes/normal_read4")
    ap.add_argument("--out-mesures", default=os.path.join(HERE, "mesures"))
    a = ap.parse_args()
    os.makedirs(a.out_mesures, exist_ok=True)

    rows = []
    with open(os.path.join(a.run, "trace.jsonl"), encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    # dernière occurrence par étape (les reprises ajoutent des lignes)
    last = {}
    for r in rows:
        last[r["stage_id"]] = r
    trace_copy = os.path.join(a.out_mesures, "etapes_trace.jsonl")
    with open(trace_copy, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    cols = ["stage_id", "label", "status", "wall_s", "compute_s", "vmhwm",
            "child_peak_rss", "rss_start", "rss_end", "input_bytes",
            "output_bytes", "freed_bytes", "alloc_bytes", "note"]
    csv_path = os.path.join(a.out_mesures, "etapes_par_etape.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({
                "stage_id": r["stage_id"], "label": r.get("label", ""),
                "status": r.get("status", ""),
                "wall_s": round(r.get("wall_s") or 0.0, 4),
                "compute_s": round(r.get("compute_s") or 0.0, 4),
                "vmhwm": r.get("vmhwm"), "child_peak_rss": r.get("child_peak_rss"),
                "rss_start": r.get("rss_start"), "rss_end": r.get("rss_end"),
                "input_bytes": r.get("input_bytes"),
                "output_bytes": sum(o.get("bytes", 0) for o in r.get("outputs", [])),
                "freed_bytes": r.get("freed_bytes", 0),
                "alloc_bytes": r.get("alloc_bytes", 0),
                "note": r.get("note", ""),
            })

    summary = json.load(open(os.path.join(a.run, "summary.json"), encoding="utf-8"))
    with open(os.path.join(a.out_mesures, "etapes_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)

    normal = json.load(open(os.path.join(a.normal, "normal_metrics.json"), encoding="utf-8"))
    staged = torch.load(os.path.join(a.run, "ckpt", "export_model", "model_state.pt"),
                        map_location="cpu", weights_only=False)
    ref = torch.load(os.path.join(a.normal, "model_state.pt"),
                     map_location="cpu", weights_only=False)
    sd_a, sd_b = staged["model"], ref["model"]
    keys_same = list(sd_a.keys()) == list(sd_b.keys())
    all_equal, max_diff = True, 0.0
    for k in sd_b:
        if k not in sd_a:
            all_equal = False
            continue
        t_a, t_b = sd_a[k], sd_b[k]
        if t_a.shape != t_b.shape or not torch.equal(t_a, t_b):
            all_equal = False
        d = float((t_a.float() - t_b.float()).abs().max()) if t_a.numel() else 0.0
        max_diff = max(max_diff, d)

    init_metrics = last.get("init_model", {}).get("metrics", {})
    export_metrics = last.get("export_model", {}).get("metrics", {})
    val_m = last.get("val_final", {}).get("metrics", {})
    test_m = last.get("test_final", {}).get("metrics", {})
    train_rows = [r for r in last.values() if r["stage_id"].startswith("train_")]
    staged_compute = sum((r.get("compute_s") or 0.0) for r in last.values())
    staged_wall = sum((r.get("wall_s") or 0.0) for r in last.values())
    peak_stage = max((r.get("child_peak_rss") or 0) for r in last.values())
    max_stage_row = max(last.values(), key=lambda r: (r.get("child_peak_rss") or 0))

    res = {
        "config": {"arm": "read4", "steps": normal["steps"], "blocks": len(train_rows),
                   "steps_per_block": normal["steps"] // max(1, len(train_rows)),
                   "batch": normal["batch"], "seqlen": normal["seqlen"],
                   "seed": normal["seed"], "lr": normal["lr"],
                   "threads": normal["threads"], "params": normal["params"]},
        "invariance_poids": {
            "meme_initial_hash": init_metrics.get("weight_hash") == normal["initial_weight_hash"],
            "hash_normal": normal["weight_hash"],
            "hash_etapes": export_metrics.get("weight_hash"),
            "meme_hash": normal["weight_hash"] == export_metrics.get("weight_hash"),
            "memes_cles": keys_same, "tous_tenseurs_egaux": all_equal,
            "max_abs_diff": max_diff,
        },
        "invariance_bpc": {
            "normal_bpc_val": normal["bpc_val_full"],
            "etapes_bpc_val": val_m.get("bpc"),
            "diff_val": abs((val_m.get("bpc") or 0) - normal["bpc_val_full"]),
            "normal_bpc_test": normal["bpc_test_full"],
            "etapes_bpc_test": test_m.get("bpc"),
            "diff_test": abs((test_m.get("bpc") or 0) - normal["bpc_test_full"]),
        },
        "temps_et_memoire": {
            "normal_wall_s": normal["wall_s"],
            "normal_pic_rss_mb": normal["peak_rss_mb"],
            "normal_s_par_pas_moyen": normal["s_per_step_mean"],
            "normal_compute_train_s": normal["compute_train_s"],
            "etapes_wall_total_s": summary["wall_total_s"],
            "etapes_somme_wall_etapes_s": staged_wall,
            "etapes_somme_compute_s": staged_compute,
            "etapes_entrainement_compute_s": sum((r.get("compute_s") or 0.0) for r in train_rows),
            "etapes_pic_rss_max_mb": peak_stage / 1e6,
            "etapes_pic_rss_etape": max_stage_row["stage_id"],
            "etapes_surcout_wall": summary["wall_total_s"] / normal["wall_s"],
            "etapes_gain_pic_memoire": normal["peak_rss_mb"] - peak_stage / 1e6,
            "garde_bytes": summary["guard_bytes"],
            "plafond_bytes": summary["ceiling_bytes"],
            "marge_garde_Go": (summary["ceiling_bytes"] - summary["guard_bytes"]) / 1e9,
            "pic_sous_garde": peak_stage < summary["guard_bytes"],
        },
        "etapes": [{"stage_id": r["stage_id"], "status": r["status"],
                    "wall_s": r.get("wall_s"), "compute_s": r.get("compute_s"),
                    "vmhwm_mb": (r.get("vmhwm") or 0) / 1e6,
                    "child_peak_rss_mb": (r.get("child_peak_rss") or 0) / 1e6,
                    "input_bytes": r.get("input_bytes"),
                    "outputs_bytes": sum(o.get("bytes", 0) for o in r.get("outputs", [])),
                    "freed_bytes": r.get("freed_bytes", 0)} for r in last.values()],
    }
    out_json = os.path.join(a.out_mesures, "invariance_etapes.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    with open(os.path.join(a.out_mesures, "normal_ref.json"), "w", encoding="utf-8") as f:
        json.dump(normal, f, ensure_ascii=False, indent=1)
    print(json.dumps({"invariance_poids": res["invariance_poids"],
                      "invariance_bpc": res["invariance_bpc"],
                      "temps_et_memoire": res["temps_et_memoire"]}, indent=1))


if __name__ == "__main__":
    main()
