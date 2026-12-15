"""Etape 1: socle vs socle+adaptateur, 3 graines, meme budget."""
import argparse, json, sys, time
import numpy as np
import torch
from pulse import data, model as M, train as T, common as C


def run(seed, steps, adapter, bs, seq_len, lr):
    torch.manual_seed(seed)
    np.random.seed(seed)
    d = data.build()
    rng = np.random.default_rng(seed)
    ids = d["train"]
    starts = rng.integers(0, len(ids) - seq_len - 2, size=24)
    val_w = {"X": np.stack([ids[s:s + seq_len] for s in starts]),
             "Y": np.stack([ids[s + 1:s + seq_len + 1] for s in starts])}
    m = M.Pulse(d["vocab"], d=48, adapter=adapter)
    opt = T.make_opt(m, lr)
    res = T.train_steps(m, opt, C.lm_step_fn(d, bs, seq_len, seed + 100), steps, lr)
    ev = T.lm_eval(m, d, "val")
    te = T.lm_eval(m, d, "test")
    return {"seed": seed, "arm": "adapter" if adapter else "base", "steps": steps,
            "params": m.n_params(), "sec_per_step": res["sec_per_step"],
            "train_loss_last": res["loss_last"],
            "bpc_val": ev["bpc"], "bpc_test": te["bpc"], "top1_val": ev["top1"],
            "top1_pos": T.position_top1(m, d, "val")}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--seq_len", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.2)  # 0.5 diverged on my setup (see report)
    p.add_argument("--tag", default="step1")
    a = p.parse_args()
    out = []
    for s in [int(x) for x in a.seeds.split(",")]:
        for adapter in (False, True):
            r = run(s, a.steps, adapter, a.bs, a.seq_len, a.lr)
            print(json.dumps(r), flush=True)
            out.append(r)
    T.save_run(a.tag, out)
    base = {r["seed"]: r["bpc_val"] for r in out if r["arm"] == "base"}
    ad = {r["seed"]: r["bpc_val"] for r in out if r["arm"] == "adapter"}
    print("gains per seed:", {s: round(base[s] - ad[s], 4) for s in base})
    print("mean gain:", round(float(np.mean([base[s] - ad[s] for s in base])), 4))
