#!/usr/bin/env python3
"""Interleaved confirmation of the dtype / thread claims (host speed drifts)."""
import json, statistics, torch, torch.nn as nn
from bench_lib import ByteGRU, BatchSource

LOSS = nn.CrossEntropyLoss()


def one_step(a, m, fwd, opt, src):
    x, y = src.next()
    opt.zero_grad(set_to_none=True)
    if a == "bf16":
        with torch.autocast("cpu", dtype=torch.bfloat16):
            l = LOSS(fwd(x).reshape(-1, 256), y.reshape(-1))
    else:
        l = LOSS(fwd(x).reshape(-1, 256), y.reshape(-1))
    l.backward()
    opt.step()


def probe(tag, threads, bf16, steps=30):
    torch.set_num_threads(threads)
    m = ByteGRU(32, 128)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    src = BatchSource("data/train.bin", 32, 64, seed=5)
    for _ in range(3):
        one_step(bf16, m, m, opt, src)
    import time
    t = time.perf_counter()
    for _ in range(steps):
        one_step(bf16, m, m, opt, src)
    return steps * 32 * 64 / (time.perf_counter() - t)


if __name__ == "__main__":
    tests = [("fp32_1thr", 1, False), ("bf16_1thr", 1, True), ("fp32_2thr", 2, False)]
    res = {k: [] for k, _, _ in tests}
    for rnd in range(3):
        order = tests if rnd % 2 == 0 else tests[::-1]
        for name, th, bf in order:
            res[name].append(probe(name, th, bf))
    out = {k: dict(chars_s=[round(v) for v in vs], median=round(statistics.median(vs)))
           for k, vs in res.items()}
    print(json.dumps(out, indent=1))
    open("logs/sysbench_interleaved.json", "w").write(json.dumps(out, indent=1))
