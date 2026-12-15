#!/usr/bin/env python3
"""Solo machine-cost bench: chars/s of one training step, several settings.

MUST be run alone (no other worker) so numbers are comparable.
"""
import json, time, torch, torch.nn as nn
from bench_lib import ByteGRU, BatchSource, n_params

torch.set_num_threads(1)
LOSS = nn.CrossEntropyLoss()


def probe(threads=1, bf16=False, compile_=False, batch=32, seq=64, hid=128, steps=40, reps=2):
    torch.set_num_threads(threads)
    m = ByteGRU(32, hid)
    fwd = torch.compile(m) if compile_ else m
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    src = BatchSource("data/train.bin", batch, seq, seed=3)

    def one():
        x, y = src.next()
        opt.zero_grad(set_to_none=True)
        if bf16:
            with torch.autocast("cpu", dtype=torch.bfloat16):
                l = LOSS(fwd(x).reshape(-1, 256), y.reshape(-1))
        else:
            l = LOSS(fwd(x).reshape(-1, 256), y.reshape(-1))
        l.backward()
        opt.step()
        return l.item()

    for _ in range(5):
        one()
    best = 1e9
    for _ in range(reps):
        t = time.perf_counter()
        for _ in range(steps):
            one()
        best = min(best, time.perf_counter() - t)
    cps = steps * batch * seq / best
    return dict(threads=threads, bf16=bf16, compile=compile_, batch=batch, seq=seq,
                hid=hid, params=n_params(32, hid), chars_s=round(cps),
                sec_per_step_ms=round(1000 * best / steps, 2))


if __name__ == "__main__":
    tests = [
        ("fp32 t1", dict()),
        ("bf16 t1", dict(bf16=True)),
        ("compile t1", dict(compile_=True)),
        ("compile+bf16 t1", dict(compile_=True, bf16=True)),
        ("fp32 t2", dict(threads=2)),
        ("bf16 t2", dict(threads=2, bf16=True)),
        ("fp32 seq128", dict(seq=128)),
        ("fp32 batch64", dict(batch=64)),
        ("fp32 hid256 t2", dict(hid=256, threads=2)),
    ]
    out = []
    for name, kw in tests:
        try:
            r = probe(**kw)
        except Exception as e:
            print(name, "FAILED", type(e).__name__, e, flush=True)
            continue
        r["test"] = name
        out.append(r)
        print(json.dumps(r), flush=True)
    with open("logs/sysbench.jsonl", "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
