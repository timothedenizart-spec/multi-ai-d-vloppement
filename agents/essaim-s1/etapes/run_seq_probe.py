#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Sonde de la plus longue sequence d'entrainement sous la garde 5,80 Go.

Meme configuration S1 (lot 64, d=160, vocab 1024, un pas reel) ; chaque
essai est un plan d'etapes (init_modele + 1 pas d'entrainement) execute dans
des processus separes avec garde 5,80 Go. On double la sequence jusqu'au
premier arret par la garde, puis on affine par dichotomie.

Usage : .venv/bin/python run_seq_probe.py --train-ids <train_ids.bin>
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from pulse_essaim.engine import run_plan  # noqa: E402

OUT_DIR = os.path.join(ROOT, "mesures")
GUARD_BYTES = 5_800_000_000


def probe(seq: int, train_ids: str, batch: int = 64, d: int = 160,
          lr: float = 3e-3, seed: int = 1234, threads: int = 4,
          vocab: int = 1024) -> dict:
    run_dir = os.path.join(ROOT, "runs", "seq_probe", f"seq_{seq}")
    shutil.rmtree(run_dir, ignore_errors=True)
    cfg = {"vocab": vocab, "d": d, "batch": batch, "seq": seq, "lr": lr,
           "steps": 1, "seed": seed, "threads": threads}
    plan = {
        "name": f"s1_seq_probe_{seq}",
        "run_dir": run_dir,
        "guard_bytes": GUARD_BYTES,
        "stages": [
            {"id": "init_model", "label": "init modele",
             "module": "pulse_essaim.s1_stages", "func": "init_model_stage",
             "args": {"config": cfg, "threads": threads},
             "inputs": {}, "outputs": ["state.pt"], "free_inputs": False},
            {"id": "train_00", "label": f"1 pas, sequence {seq}",
             "module": "pulse_essaim.s1_stages", "func": "train_block_stage",
             "args": {"steps": 1, "train_ids": os.path.abspath(train_ids),
                      "threads": threads},
             "inputs": {"state": "ckpt/init_model/state.pt"},
             "outputs": ["state.pt"], "free_inputs": True},
        ],
        "meta": {"config": cfg},
    }
    summary = run_plan(plan, quiet=True)
    rows = []
    trace = os.path.join(run_dir, "trace.jsonl")
    if os.path.exists(trace):
        with open(trace, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    train_row = next((r for r in rows if r["stage_id"] == "train_00"), None)
    status = train_row["status"] if train_row else (summary.get("failed_stage") or "unknown")
    metrics = (train_row or {}).get("metrics", {}) or {}
    out = {
        "seq": seq,
        "batch": batch,
        "tokens_per_step": seq * batch,
        "status": status,
        "ok": status == "ok",
        "guard_killed": bool((train_row or {}).get("killed_by_guard")),
        "child_peak_rss": (train_row or {}).get("child_peak_rss"),
        "vmhwm": (train_row or {}).get("vmhwm"),
        "live_peak_rss": (train_row or {}).get("live_peak_rss"),
        "wall_s": (train_row or {}).get("wall_s"),
        "compute_s": metrics.get("compute_s"),
        "s_per_step": metrics.get("s_per_step"),
        "loss_first": metrics.get("loss_first"),
        "exitcode": (train_row or {}).get("exitcode"),
        "plan_wall_s": summary.get("wall_total_s"),
    }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-ids", required=True)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--start-seq", type=int, default=128)
    ap.add_argument("--tolerance", type=int, default=128)
    ap.add_argument("--max-seq", type=int, default=65536)
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    results = []
    seen = set()

    def run(seq: int) -> dict:
        seq = int(seq) // 64 * 64
        if seq in seen:
            return next(r for r in results if r["seq"] == seq)
        seen.add(seq)
        r = probe(seq, args.train_ids, batch=args.batch)
        results.append(r)
        print(f"seq={seq:6d} tokens={seq*args.batch:8d} status={r['status']:12s} "
              f"peak={ (r['child_peak_rss'] or 0)/1e6:7.1f} MB "
              f"wall={r['wall_s'] or 0:6.2f}s", flush=True)
        return r

    lo = None
    hi = None
    s = args.start_seq
    r0 = run(s)
    if not r0["ok"]:
        hi = s
    else:
        lo = s
        while lo * 2 <= args.max_seq:
            nxt = lo * 2
            r = run(nxt)
            if r["ok"]:
                lo = nxt
            else:
                hi = nxt
                break
    if lo is not None and hi is not None:
        while hi - lo > args.tolerance:
            mid = ((lo + hi) // 2) // 64 * 64
            if mid <= lo or mid >= hi:
                break
            r = run(mid)
            if r["ok"]:
                lo = mid
            else:
                hi = mid
    ok_rows = [r for r in results if r["ok"]]
    max_ok = max(ok_rows, key=lambda r: r["seq"]) if ok_rows else None
    fail_rows = [r for r in results if not r["ok"]]
    report = {
        "batch": args.batch,
        "guard_bytes": GUARD_BYTES,
        "tolerance_seq": args.tolerance,
        "essais": sorted(results, key=lambda r: r["seq"]),
        "max_seq_ok": max_ok,
        "premier_echec": min(fail_rows, key=lambda r: r["seq"]) if fail_rows else None,
        "max_tokens_par_pas": max_ok["tokens_per_step"] if max_ok else 0,
    }
    out = os.path.join(OUT_DIR, "seq_probe.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: report[k] for k in ("batch", "max_seq_ok", "premier_echec",
                                             "max_tokens_par_pas")},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
