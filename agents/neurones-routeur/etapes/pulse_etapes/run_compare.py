"""Compare l'execution directe et l'execution par etapes+paquets.

- lance le bras direct dans un processus mesure (wait4 ru_maxrss) ;
- lance le plan d'etapes via pulse_essaim.engine ;
- compare etiquettes, decisions du routeur et predictions au bit pres ;
- ecrit mesures/etapes.csv, mesures/invariance.json, mesures/avant_apres.csv.
"""
import argparse
import csv
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from pulse_essaim import ckpt
from pulse_essaim.engine import run_plan
from pulse_essaim.measure import GUARD_BYTES
from pulse_etapes.common import load_json, save_json, sha256_file
from pulse_etapes.plan import build_plan


def run_child(cmd, cwd, log_path):
    """Lance un enfant, mesure temps et pic RSS (wait4 + /proc live)."""
    t0 = time.time()
    with open(log_path, "wb") as log:
        p = subprocess.Popen(cmd, cwd=cwd, stdout=log, stderr=subprocess.STDOUT)
        live_peak = 0
        while True:
            try:
                with open(f"/proc/{p.pid}/status") as f:
                    for line in f:
                        if line.startswith("VmRSS:"):
                            live_peak = max(live_peak, int(line.split()[1]) * 1024)
                            break
            except OSError:
                pass
            wpid, status, ru = os.wait4(p.pid, os.WNOHANG)
            if wpid == p.pid:
                break
            time.sleep(0.01)
    wall = time.time() - t0
    p.returncode = 0
    peak = max(ru.ru_maxrss * 1024, live_peak)
    exitcode = os.WEXITSTATUS(status) if os.WIFEXITED(status) else -1
    return {"wall_s": wall, "peak_rss": peak, "exitcode": exitcode}


def compare_seed(seed, out_root, force=False):
    d_dir = out_root / f"direct_s{seed}"
    s_dir = out_root / f"stages_s{seed}"
    d_dir.mkdir(parents=True, exist_ok=True)
    s_dir.mkdir(parents=True, exist_ok=True)
    # 1) direct
    if force or not (d_dir / "result.json").exists():
        r = run_child([sys.executable, "-m", "pulse_etapes.direct_cli",
                       "--seed", str(seed), "--out", str(d_dir)],
                      str(ROOT), str(d_dir / "direct.log"))
        save_json(d_dir / "mesure.json", r)
    direct_m = load_json(d_dir / "mesure.json")
    direct = load_json(d_dir / "result.json")
    # 2) etapes + paquets
    plan = build_plan(str(s_dir), seed=seed)
    trace_path = s_dir / "trace.jsonl"
    rows = []
    if trace_path.exists():
        with open(trace_path) as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
    ids = [s["id"] for s in plan["stages"]]
    old = {}
    for r in rows:
        if not r.get("resumed") and r.get("status") == "ok":
            old[r["stage_id"]] = r
    reuse = (not force) and (s_dir / "ckpt" / "finalize" / "result.json").exists() \
        and all(i in old for i in ids)
    if reuse:
        last_run = [old[i] for i in ids]
        wall_total = sum(r.get("wall_s") or 0 for r in last_run)
    else:
        t0 = time.time()
        summary = run_plan(plan, resume=not force, force=force, quiet=True)
        wall_total = time.time() - t0
        rows = []
        if trace_path.exists():
            with open(trace_path) as f:
                for line in f:
                    if line.strip():
                        rows.append(json.loads(line))
        cur = {}
        for r in rows:
            if not r.get("resumed"):
                cur[r["stage_id"]] = r
        last_run = [cur[i] for i in ids if i in cur]
    # 3) comparaison bit a bit
    staged = load_json(s_dir / "ckpt" / "finalize" / "result.json")
    dpred = np.load(d_dir / "predictions.npz")
    spred = np.load(s_dir / "ckpt" / "finalize" / "predictions.npz")
    labels_equal = (direct["tags"] == staged["tags"] and
                    direct["core"] == staged["core"])
    router_equal = (direct["router_pred"] == staged["router_pred"] and
                    direct["router_ytrue"] == staged["router_ytrue"] and
                    [r["selected"] for r in direct["routing"]] ==
                    [r["selected"] for r in staged["routing"]] and
                    direct["router_acc"] == staged["router_acc"])
    preds_equal = (all(np.array_equal(dpred[k], spred[k])
                       for k in ("task_preds", "retention_preds", "pipeline_preds"))
                   and direct["prediction_shas"] == staged["prediction_shas"])
    weights_equal = direct["weight_shas"] == staged["weight_shas"]
    metrics_equal = (direct["learning"] == staged["learning"] and
                     direct["retention"] == staged["retention"] and
                     direct["geo"] == staged["geo"] and
                     direct["routing"] == staged["routing"])
    inv = {
        "seed": seed,
        "labels_equal": bool(labels_equal),
        "router_choices_equal": bool(router_equal),
        "predictions_equal": bool(preds_equal),
        "weights_equal": bool(weights_equal),
        "metrics_equal": bool(metrics_equal),
        "all_equal": bool(labels_equal and router_equal and preds_equal and
                          weights_equal and metrics_equal),
        "labels_sha_direct": direct["labels_sha"],
        "prediction_shas_direct": direct["prediction_shas"],
        "prediction_shas_staged": staged["prediction_shas"],
    }
    if "labels_sha" in direct:
        inv["labels_sha_staged"] = staged.get("labels_sha")
    save_json(s_dir / "invariance.json", inv)
    # 4) mesures par etape (derniere execution)
    stage_rows = []
    for r in last_run:
        m = r.get("metrics") or {}
        stage_rows.append({
            "seed": seed, "stage_id": r["stage_id"], "index": r.get("index"),
            "status": r.get("status"), "wall_s": round(r.get("wall_s") or 0, 4),
            "compute_s": round(r.get("compute_s") or 0, 4),
            "peak_rss_bytes": r.get("child_peak_rss") or 0,
            "peak_rss_mb": round((r.get("child_peak_rss") or 0) / 1e6, 2),
            "rss_start_mb": round((r.get("rss_start") or 0) / 1e6, 2),
            "rss_end_mb": round((r.get("rss_end") or 0) / 1e6, 2),
            "output_bytes": sum(o["bytes"] for o in r.get("outputs", [])),
            "freed_bytes": r.get("freed_bytes") or 0,
            "packets_used": json.dumps(m.get("packets_used")) if "packets_used" in m else "",
            "max_packet_units": m.get("max_packet_units", ""),
            "note": r.get("note", ""),
        })
    direct_peak = direct_m["peak_rss"]
    max_stage_peak = max((r["peak_rss_bytes"] for r in stage_rows), default=0)
    totals = {
        "seed": seed,
        "direct_wall_s": round(direct_m["wall_s"], 4),
        "direct_peak_rss_bytes": direct_peak,
        "direct_peak_rss_mb": round(direct_peak / 1e6, 2),
        "staged_wall_s": round(wall_total, 4),
        "staged_sum_stage_wall_s": round(sum(r["wall_s"] for r in stage_rows), 4),
        "staged_sum_compute_s": round(sum(r["compute_s"] for r in stage_rows), 4),
        "staged_max_stage_peak_bytes": max_stage_peak,
        "staged_max_stage_peak_mb": round(max_stage_peak / 1e6, 2),
        "stages_ok": sum(1 for r in stage_rows if r["status"] == "ok"),
        "stages_total": len(stage_rows),
        "guard_bytes": GUARD_BYTES,
        "all_under_guard": bool(max_stage_peak < GUARD_BYTES and direct_peak < GUARD_BYTES),
    }
    return inv, stage_rows, totals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--out", default=str(ROOT / "mesures" / "runs"))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--skip-direct", action="store_true")
    a = ap.parse_args()
    out_root = Path(a.out)
    out_root.mkdir(parents=True, exist_ok=True)
    all_inv, all_stage, all_tot = [], [], []
    for seed in a.seeds:
        if a.skip_direct:
            # comparer uniquement les sorties deja presentes
            pass
        inv, rows, tot = compare_seed(seed, out_root, force=a.force)
        all_inv.append(inv)
        all_stage.extend(rows)
        all_tot.append(tot)
        print(f"[seed {seed}] all_equal={inv['all_equal']} "
              f"direct={tot['direct_wall_s']:.2f}s/{tot['direct_peak_rss_mb']:.1f}MB "
              f"staged={tot['staged_wall_s']:.2f}s/"
              f"{tot['staged_max_stage_peak_mb']:.1f}MB", flush=True)
    meas = ROOT / "mesures"
    meas.mkdir(exist_ok=True)
    save_json(meas / "invariance.json", all_inv)
    save_json(meas / "avant_apres.json", all_tot)
    with open(meas / "etapes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(all_stage[0].keys()))
        w.writeheader()
        w.writerows(all_stage)
    with open(meas / "avant_apres.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(all_tot[0].keys()))
        w.writeheader()
        w.writerows(all_tot)
    print("invariance:", json.dumps(all_inv, indent=1))
    print("totaux:", json.dumps(all_tot, indent=1))


if __name__ == "__main__":
    main()
