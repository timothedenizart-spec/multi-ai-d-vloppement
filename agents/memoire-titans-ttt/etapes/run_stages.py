"""Exécution par étapes (moteur pulse_essaim.engine) des trois axes de la brique.

Usage : python run_stages.py --axe M|R|T --run-dir DIR [--out DIR] [--fresh] [--n N]
"""
import argparse
import csv
import json
import os
import shutil
import sys

import numpy as np
import torch

import bootstrap
from bootstrap import RUNS_ROOT
from brique_etapes import (GUARD_BYTES, SEED, STEPS_R, VOCAB, compare_M, compare_R,
                           compare_T, n_mem, n_ttt, sha256_file)
from pulse_essaim.engine import run_plan

STAGE_COLS = ["etape", "libelle", "statut", "wall_s", "calcul_s", "pic_rss_Mo",
              "vmhwm_Mo", "alloc_Mo", "entree_Mo", "sortie_Mo", "libere_Mo", "resume"]


def _chunks(total, blocks):
    base = total // blocks
    rest = total % blocks
    return [base + (1 if i < rest else 0) for i in range(blocks)]


def plan_M(run_dir, n_ctx=None, n_stages=4, seed=SEED, vocab=VOCAB):
    n_ctx = n_mem() if n_ctx is None else n_ctx
    stages = [{
        "id": "init_M", "label": "mémoire M,S initiale sur disque",
        "module": "brique_stages", "func": "init_M",
        "args": {"n_ctx": n_ctx, "seed": seed, "vocab": vocab},
        "inputs": {}, "outputs": ["state.pt"], "free_inputs": False,
    }]
    prev = "ckpt/init_M/state.pt"
    start = 0
    for i, k in enumerate(_chunks(n_ctx, n_stages)):
        if k <= 0:
            continue
        sid = f"mem_{i:02d}"
        stages.append({
            "id": sid, "label": f"contextes {start}..{start + k - 1}",
            "module": "brique_stages", "func": "mem_stage",
            "args": {"start": start, "count": k, "seed": seed, "vocab": vocab},
            "inputs": {"state": prev}, "outputs": ["state.pt", "records.bin", "stage_metrics.json"],
            "free_inputs": True,
        })
        prev = f"ckpt/{sid}/state.pt"
        start += k
    return {"name": "etapes_M", "run_dir": run_dir, "guard_bytes": GUARD_BYTES,
            "stages": stages, "meta": {"n_ctx": n_ctx, "n_stages": n_stages}}


def plan_R(run_dir, steps=STEPS_R, blocks=5, seed=SEED, vocab=VOCAB):
    stages = [{
        "id": "init_R", "label": "modèle + tampons de rejeu A et B sur disque",
        "module": "brique_stages", "func": "init_R",
        "args": {"seed": seed, "vocab": vocab},
        "inputs": {}, "outputs": ["state.pt"], "free_inputs": False,
    }]
    prev = "ckpt/init_R/state.pt"
    for ph in ("A", "B", "C"):
        for i, k in enumerate(_chunks(steps, blocks)):
            if k <= 0:
                continue
            sid = f"{ph}_{i:02d}"
            stages.append({
                "id": sid, "label": f"phase {ph}, {k} pas (rejeu 10 %)",
                "module": "brique_stages", "func": "train_R",
                "args": {"phase": ph, "steps": k, "total": steps, "seed": seed},
                "inputs": {"state": prev}, "outputs": ["state.pt", "losses.json"],
                "free_inputs": True,
            })
            prev = f"ckpt/{sid}/state.pt"
        stages.append({
            "id": f"eval_{ph}", "label": f"évaluation après {ph}",
            "module": "brique_stages", "func": "eval_R",
            "args": {"which": ph},
            "inputs": {"state": prev}, "outputs": ["metrics.json"], "free_inputs": False,
        })
    return {"name": "etapes_R", "run_dir": run_dir, "guard_bytes": GUARD_BYTES,
            "stages": stages,
            "meta": {"steps": steps, "blocks": blocks, "seed": seed, "vocab": vocab}}


def plan_T(run_dir, n_blocks=None, n_stages=4, seed=SEED, vocab=VOCAB):
    n_blocks = n_ttt() if n_blocks is None else n_blocks
    stages = [{
        "id": "init_T", "label": "état TTT initial (V=0) sur disque",
        "module": "brique_stages", "func": "init_T",
        "args": {"n_blocks": n_blocks, "seed": seed, "vocab": vocab},
        "inputs": {}, "outputs": ["state.pt"], "free_inputs": False,
    }]
    prev = "ckpt/init_T/state.pt"
    start = 0
    for i, k in enumerate(_chunks(n_blocks, n_stages)):
        if k <= 0:
            continue
        sid = f"ttt_{i:02d}"
        stages.append({
            "id": sid, "label": f"blocs TTT {start}..{start + k - 1}",
            "module": "brique_stages", "func": "ttt_stage",
            "args": {"start": start, "count": k, "seed": seed, "vocab": vocab},
            "inputs": {"state": prev}, "outputs": ["state.pt", "records.bin", "stage_metrics.json"],
            "free_inputs": True,
        })
        prev = f"ckpt/{sid}/state.pt"
        start += k
    return {"name": "etapes_T", "run_dir": run_dir, "guard_bytes": GUARD_BYTES,
            "stages": stages, "meta": {"n_blocks": n_blocks, "n_stages": n_stages}}


def _last_rows(trace_path):
    rows = []
    if os.path.exists(trace_path):
        with open(trace_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    by_id = {}
    order = []
    for r in rows:
        sid = r.get("stage_id")
        if sid not in by_id:
            order.append(sid)
        by_id[sid] = r
    return [by_id[s] for s in order]


def write_stage_table(trace_path, csv_path):
    rows = _last_rows(trace_path)
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(STAGE_COLS)
        for r in rows:
            w.writerow([
                r.get("stage_id"), r.get("label", ""), r.get("status", ""),
                round(r.get("wall_s", 0.0), 4),
                round(r.get("compute_s", 0.0) or 0.0, 4),
                round((r.get("child_peak_rss") or 0) / 1e6, 2),
                round((r.get("vmhwm") or 0) / 1e6, 2),
                round((r.get("alloc_bytes") or 0) / 1e6, 3),
                round((r.get("input_bytes") or 0) / 1e6, 3),
                round(sum(o.get("bytes", 0) for o in r.get("outputs", [])) / 1e6, 3),
                round((r.get("freed_bytes") or 0) / 1e6, 3),
                bool(r.get("resumed", False)),
            ])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--axe", choices=["M", "R", "T"], required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--stages", type=int, default=4)
    a = ap.parse_args()
    out = a.out or os.path.join(a.run_dir, "resultats")
    if a.fresh and os.path.exists(a.run_dir):
        shutil.rmtree(a.run_dir)
    os.makedirs(out, exist_ok=True)
    if a.axe == "M":
        plan = plan_M(a.run_dir, n_ctx=a.n, n_stages=a.stages)
    elif a.axe == "R":
        plan = plan_R(a.run_dir, blocks=a.stages)
    else:
        plan = plan_T(a.run_dir, n_blocks=a.n, n_stages=a.stages)
    summary = run_plan(plan, resume=True, force=False, quiet=False)
    trace = os.path.join(a.run_dir, "trace.jsonl")
    shutil.copy(trace, os.path.join(out, "trace.jsonl"))
    rows = write_stage_table(trace, os.path.join(out, "stages.csv"))
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)

    peaks = [r.get("child_peak_rss") or 0 for r in rows]
    metrics = {
        "axe": a.axe, "mode": "etapes",
        "stages": len(rows), "stages_ok": sum(1 for r in rows if r.get("status") == "ok"),
        "failed_stage": summary.get("failed_stage"),
        "wall_s": summary.get("wall_total_s"),
        "peak_rss_Mo": max(peaks) / 1e6 if peaks else 0.0,
        "guard_bytes": GUARD_BYTES,
        "guard_margin_Mo": (GUARD_BYTES - (max(peaks) if peaks else 0)) / 1e6,
        "guard_killed": any(r.get("status") == "guard_killed" for r in rows),
        "guard_tripped": any(r.get("guard_tripped") for r in rows),
    }

    if a.axe == "M":
        recs = bytearray()
        mem_rows = [r for r in rows if r["stage_id"].startswith("mem_")]
        for r in mem_rows:
            p = os.path.join(a.run_dir, "ckpt", r["stage_id"], "records.bin")
            recs += open(p, "rb").read()
        final_state = torch.load(os.path.join(a.run_dir, "ckpt", mem_rows[-1]["stage_id"], "state.pt"),
                                 map_location="cpu", weights_only=False)["stream"]
        with open(os.path.join(out, "records.bin"), "wb") as f:
            f.write(recs)
        np.save(os.path.join(out, "state_M.npy"),
                final_state["M"].detach().reshape(1, 32, 32).numpy().astype(np.float32))
        np.save(os.path.join(out, "state_S.npy"),
                final_state["S"].detach().reshape(1, 32, 32).numpy().astype(np.float32))
        n_ctx = len(recs) // (32 * 32 * 4 + 128 * 4 + 8)
        import struct
        energies = [struct.unpack("<d", recs[k * (32 * 32 * 4 + 128 * 4 + 8) + (32 * 32 * 4 + 128 * 4):
                                  (k + 1) * (32 * 32 * 4 + 128 * 4 + 8)])[0] for k in range(n_ctx)]
        direct = 0.0
        for e in energies:
            direct += e
        metrics.update({
            "n_ctx": n_ctx, "records_bytes": len(recs),
            "records_sha256": sha256_file(os.path.join(out, "records.bin")),
            "energy_sum_bits": struct.pack("<d", direct).hex(),
        })
    elif a.axe == "T":
        recs = bytearray()
        ttt_rows = [r for r in rows if r["stage_id"].startswith("ttt_")]
        for r in ttt_rows:
            p = os.path.join(a.run_dir, "ckpt", r["stage_id"], "records.bin")
            recs += open(p, "rb").read()
        final_state = torch.load(os.path.join(a.run_dir, "ckpt", ttt_rows[-1]["stage_id"], "state.pt"),
                                 map_location="cpu", weights_only=False)["stream"]
        torch.save(final_state, os.path.join(out, "state_ttt.pt"))
        with open(os.path.join(out, "records.bin"), "wb") as f:
            f.write(recs)
        import struct
        n_blocks = len(recs) // (8 + VOCAB * 4)
        losses = [struct.unpack("<d", recs[k * (8 + VOCAB * 4):k * (8 + VOCAB * 4) + 8])[0]
                  for k in range(n_blocks)]
        direct = 0.0
        for x in losses:
            direct += x
        metrics.update({
            "n_blocks": n_blocks, "records_bytes": len(recs),
            "records_sha256": sha256_file(os.path.join(out, "records.bin")),
            "loss_sum_bits": struct.pack("<d", direct).hex(),
            "loss_first": losses[0], "loss_last": losses[-1],
        })
    else:
        # métriques aux points d'évaluation (mêmes clés que l'exécution normale)
        ev = {}
        for ph in ("A", "B", "C"):
            ev[ph] = json.load(open(os.path.join(a.run_dir, "ckpt", f"eval_{ph}", "metrics.json")))
        losses = []
        for r in rows:
            sid = r["stage_id"]
            if sid[:2] in ("A_", "B_", "C_"):
                p = os.path.join(a.run_dir, "ckpt", sid, "losses.json")
                if os.path.exists(p):
                    losses += json.load(open(p))["losses"]
        last_train = [r for r in rows if r["stage_id"].startswith("C_")][-1]["stage_id"]
        st = torch.load(os.path.join(a.run_dir, "ckpt", last_train, "state.pt"),
                        map_location="cpu", weights_only=False)
        torch.save(st["model"], os.path.join(out, "model_state.pt"))
        with open(os.path.join(out, "losses.json"), "w", encoding="utf-8") as f:
            json.dump(losses, f)
        from pulse.model import build, count_params
        model = build("titans", VOCAB)
        model.load_state_dict(st["model"])
        metrics.update({
            "steps": STEPS_R, "seed": SEED, "params": count_params(model),
            "a0": ev["A"]["bpc_A"], "a1": ev["B"]["bpc_A"], "a2": ev["C"]["bpc_A"],
            "b1": ev["B"]["b1"], "bit1": ev["B"]["bit1"],
            "b2": ev["C"]["b2"], "bit2": ev["C"]["bit2"],
            "c": ev["C"]["c"], "bitc": ev["C"]["bitc"],
            "losses_count": len(losses),
        })
    with open(os.path.join(out, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=1)
    print(json.dumps(metrics, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
