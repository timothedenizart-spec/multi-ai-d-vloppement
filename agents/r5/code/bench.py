#!/usr/bin/env python3
"""Verification de vitesse : cache n-grammes, avant du GRU, pas d'entrainement."""
import time

import numpy as np
import torch

import common as C

ROOT = __import__("pathlib").Path(__file__).resolve().parent


def load(name):
    return np.frombuffer((ROOT / f"splits/{name}.txt").read_bytes(), dtype=np.uint8)


if __name__ == "__main__":
    torch.set_num_threads(2)
    sets = {k: load(k) for k in ("train", "val", "tune")}
    t0 = time.time()
    cache = C.NGramCache(sets["train"], max_order=5)
    t_cache = time.time() - t0
    print(f"construction cache 5 ordres : {t_cache:.2f} s")

    for order in (2, 3, 4, 5):
        t0 = time.time()
        lp = cache.logp_targets(sets["val"], order)
        dt = time.time() - t0
        print(f"ordre {order}: bpc={-lp.mean()/np.log(2):.4f}  lecture {dt*1000/len(lp):.3f} ms/position")

    for emb, hid, seq, batch in ((32, 128, 96, 32), (32, 128, 64, 64), (32, 160, 96, 32)):
        m = C.ByteGRU(emb, hid)
        opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
        tr = torch.from_numpy(sets["train"][:200_000].astype(np.int64))
        # chauffe
        for _ in range(3):
            idx = torch.randint(0, len(tr) - seq - 2, (batch,))
            x = torch.stack([tr[i:i + seq] for i in idx])
            y = torch.stack([tr[i + 1:i + seq + 1] for i in idx])
            lo, _ = m(x)
            loss = torch.nn.functional.cross_entropy(lo.reshape(-1, 256), y.reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step()
        t0 = time.time()
        n = 10
        for _ in range(n):
            idx = torch.randint(0, len(tr) - seq - 2, (batch,))
            x = torch.stack([tr[i:i + seq] for i in idx])
            y = torch.stack([tr[i + 1:i + seq + 1] for i in idx])
            lo, _ = m(x)
            loss = torch.nn.functional.cross_entropy(lo.reshape(-1, 256), y.reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step()
        dt = (time.time() - t0) / n
        print(f"emb{emb} hid{hid} seq{seq} batch{batch}: {m.n_params()} params, "
              f"{dt*1000:.0f} ms/pas, {batch*seq/dt:,.0f} car/s")

    m = C.ByteGRU(32, 128)
    C.eval_probs(m, sets["val"][:20_000])
    t0 = time.time()
    C.eval_probs(m, sets["val"])
    print(f"evaluation 100k car. : {time.time()-t0:.2f} s")

    t0 = time.time()
    lp = C.transductive_logp(sets["val"][:20_000], cache, order=4)
    print(f"cache transductif 20k car. : {time.time()-t0:.1f} s, bpc={-lp.mean()/np.log(2):.4f}")
