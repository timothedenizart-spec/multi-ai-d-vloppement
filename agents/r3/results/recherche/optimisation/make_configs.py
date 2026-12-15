#!/usr/bin/env python3
"""Emit the config lists (JSONL) for each phase of the campaign."""
import json, os, sys

BASE = dict(emb=32, hid=128, batch=32, seq=64, threads=1, seed=0, ema=True,
            ema_decay=0.998, wd=0.01, clip=1.0, sched="const", eval_at=[60, 180, 600],
            log_every=50)

def cfgs():
    p1, p2, p3, p4, p5, p6 = [], [], [], [], [], []

    # P1 - optimiser x coarse LR grid, 180 s each, 1 seed
    grid = {"adamw": [1e-3, 3e-3, 1e-2],
            "lion": [3e-4, 1e-3, 3e-3],
            "sgd": [3e-2, 1e-1, 3e-1],
            "muon": [3e-3, 1e-2, 3e-2]}
    for opt, lrs in grid.items():
        for lr in lrs:
            c = dict(BASE, name=f"p1_{opt}_lr{lr:g}", opt=opt, lr=lr, seconds=180)
            p1.append(c)

    # P2 - schedules at the best LR found per optimiser (filled by hand later)
    for sched in ("const", "cosine", "warmcos"):
        p2.append(dict(BASE, name=f"p2_adamw_{sched}", opt="adamw", lr=3e-3,
                       sched=sched, seconds=180))

    # P3 - batch size x LR (zero-cost hyper-parameters)
    for b in (16, 64, 128):
        p3.append(dict(BASE, name=f"p3_b{b}", opt="adamw", lr=3e-3, batch=b, seconds=180))

    # P4 - muP transfer: hid 64 -> hid 256 (params differ on purpose)
    p4.append(dict(BASE, name="p4_h64_sp", opt="muon", hid=64, lr=3e-2, seconds=180))
    p4.append(dict(BASE, name="p4_h256_sp", opt="muon", hid=256, lr=3e-2, seconds=180))
    p4.append(dict(BASE, name="p4_h256_mup", opt="muon", hid=256, lr=3e-2,
                   muon_scale="mup", hid_ref=64, seconds=180))

    # P5 - machine cost: dtype / compile / threads / seq length
    p5.append(dict(BASE, name="p5_bf16", opt="adamw", lr=3e-3, bf16=True, seconds=180))
    p5.append(dict(BASE, name="p5_compile", opt="adamw", lr=3e-3, compile=True, seconds=180))
    p5.append(dict(BASE, name="p5_t2", opt="adamw", lr=3e-3, threads=2, seconds=180))

    # P6 - final: 3 seeds, 600 s, best recipe (filled by hand later)
    for s in (0, 1, 2):
        p6.append(dict(BASE, name=f"p6_ref_s{s}", opt="adamw", lr=3e-3, seed=s, seconds=600))
    return dict(p1=p1, p2=p2, p3=p3, p4=p4, p5=p5, p6=p6)

if __name__ == "__main__":
    out = "configs"
    os.makedirs(out, exist_ok=True)
    for k, v in cfgs().items():
        with open(os.path.join(out, k + ".jsonl"), "w") as f:
            for c in v:
                f.write(json.dumps(c) + "\n")
        print(k, len(v))
