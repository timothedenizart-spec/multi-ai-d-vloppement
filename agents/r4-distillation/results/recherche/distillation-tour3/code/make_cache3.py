#!/usr/bin/env python3
"""Precompute the teacher's logits once over data/train.txt (fp16, one row per char).

Row i holds the teacher logits for predicting character i+1, seen with 64
characters of context. A student can then distil without running the teacher at
every training step: the soft targets cost nothing at training time.
"""
import json
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "results/recherche/distillation-tour3/code")
import lab3 as L  # noqa: E402

CK = "results/recherche/distillation-tour3/teacher_t3.pt"
OUT = "results/recherche/distillation-tour3/teacher_logits_t3.f16.npy"
STRIDE = 64
B = 8

torch.set_num_threads(2)
ck = torch.load(CK, map_location="cpu", weights_only=False)
vocab = ck["vocab"]
stoi = {c: i for i, c in enumerate(vocab)}
c = ck["cfg"]
m = L.LM(len(vocab), c["d"], c["layers"], c["heads"], c["ctx"])
m.load_state_dict(ck["model"])
m.eval()
arr = L.load_ids("data/train.txt", stoi)
arr_p = np.concatenate([np.full(STRIDE, stoi["\n"], dtype=np.int16), arr])
N = len(arr) - STRIDE
out = np.lib.format.open_memmap(OUT, mode="w+", dtype=np.float16, shape=(N, len(vocab)))
starts = list(range(0, N, STRIDE))
t0 = time.time()
with torch.no_grad():
    for k in range(0, len(starts), B):
        ss = starts[k:k + B]
        xb = torch.stack([torch.from_numpy(arr_p[s:s + 2 * STRIDE].astype(np.int64)) for s in ss])
        logits = m(xb)[:, STRIDE:].float()
        for j, s in enumerate(ss):
            e = min(s + STRIDE, N)
            out[s:e] = logits[j, :e - s].numpy().astype(np.float16)
        if k % (B * 500) == 0:
            print(f"{k}/{len(starts)} {time.time() - t0:.0f}s", flush=True)
out.flush()
print(json.dumps({"rows": int(N), "dim": len(vocab), "out": OUT,
                  "MB": round(N * len(vocab) * 2 / 1e6, 1),
                  "seconds": round(time.time() - t0, 1)}))
