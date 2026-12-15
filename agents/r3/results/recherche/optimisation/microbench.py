#!/usr/bin/env python3
"""Throughput probe: chars/s for one training step, no learning curve.
Usage: microbench.py [--bf16] [--compile] [--threads N] [--hid H] [--batch B] [--seq L]
"""
import argparse, time, torch, torch.nn as nn
from bench_lib import ByteGRU, BatchSource

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--hid", type=int, default=128)
    p.add_argument("--emb", type=int, default=32)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--seq", type=int, default=64)
    p.add_argument("--steps", type=int, default=40)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    m = ByteGRU(a.emb, a.hid)
    if a.compile:
        m = torch.compile(m)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    src = BatchSource("data/train.bin", a.batch, a.seq, seed=1)
    lossf = nn.CrossEntropyLoss()
    x, y = src.next()
    for i in range(3):  # warmup
        opt.zero_grad(set_to_none=True)
        if a.bf16:
            with torch.autocast("cpu", dtype=torch.bfloat16):
                l = lossf(m(x).reshape(-1, 256), y.reshape(-1))
        else:
            l = lossf(m(x).reshape(-1, 256), y.reshape(-1))
        l.backward(); opt.step()
    t0 = time.perf_counter()
    for i in range(a.steps):
        x, y = src.next()
        opt.zero_grad(set_to_none=True)
        if a.bf16:
            with torch.autocast("cpu", dtype=torch.bfloat16):
                l = lossf(m(x).reshape(-1, 256), y.reshape(-1))
        else:
            l = lossf(m(x).reshape(-1, 256), y.reshape(-1))
        l.backward(); opt.step()
    dt = time.perf_counter() - t0
    cps = a.steps * a.batch * a.seq / dt
    print(f"params={sum(p.numel() for p in ByteGRU(a.emb,a.hid).parameters())} "
          f"hid={a.hid} batch={a.batch} seq={a.seq} bf16={a.bf16} compile={a.compile} "
          f"threads={a.threads} steps={a.steps} dt={dt:.2f}s "
          f"chars/s={cps:.0f} steps/s={a.steps/dt:.1f} loss={l.item():.4f}")

if __name__ == "__main__":
    main()
