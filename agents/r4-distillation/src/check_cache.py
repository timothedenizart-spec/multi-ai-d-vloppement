#!/usr/bin/env python3
"""Check that the KV-cache path gives the same logits as the full forward pass."""
import sys
import time

import torch

sys.path.insert(0, "src")
import distill_lab as L  # noqa: E402

ck = torch.load("results/recherche/distillation/teacher_d224.pt", map_location="cpu", weights_only=False)
c = ck["cfg"]
m = L.LM(len(ck["vocab"]), c["d"], c["layers"], c["heads"], c["ctx"], 0.0)
m.load_state_dict(ck["model"])
m.eval()
torch.manual_seed(0)
xb = torch.randint(0, len(ck["vocab"]), (2, 40))
with torch.no_grad():
    ref = m(xb)
    got, caches = m.forward_cached(xb)
print("prefix max abs diff:", float((ref - got).abs().max()))
extra = torch.randint(0, len(ck["vocab"]), (2, 7))
with torch.no_grad():
    ref2 = m(torch.cat([xb, extra], 1))[:, -7:]
    got2, _ = m.forward_cached(extra, caches)
print("continuation max abs diff:", float((ref2 - got2).abs().max()))
t0 = time.time()
out = L.generate_batch(m, ck["vocab"], {ch: i for i, ch in enumerate(ck["vocab"])},
                       [open("data/train.txt").read()[i * 500:i * 500 + 96] for i in range(16)],
                       n=300, T=1.0, batch=16)
dt = time.time() - t0
print(f"generation {16 * 300} chars in {dt:.1f}s = {4800 / dt:.0f} chars/s")
print(repr(out[0][:200]))
