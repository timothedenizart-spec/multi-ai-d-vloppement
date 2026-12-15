"""Rappel associatif a distance croissante: avec et sans memoire Titans. 3 graines.
Entrainement sur des distances courtes (0..8), evaluation sur grille 1..1000."""
import json
import numpy as np
import torch
from pulse import data, tasks, model as M, train as T, exp2


def run(seed, mem, steps=800, lr=0.2):
    torch.manual_seed(seed)
    d = data.build()
    suite = tasks.TaskSuite(d["vocab"], seed=seed)
    rng = np.random.default_rng(seed)
    m = M.Pulse(suite.v.total(), d=48, adapter=True, mem=mem)
    opt = T.make_opt(m, lr)
    fn = lambda i: exp2.rappel_gap_batch(suite, 64, int(rng.integers(0, 8)), rng)
    r = T.train_steps(m, opt, fn, steps, lr)
    grid = exp2.grid_b(m, suite)
    rng2 = np.random.default_rng(seed + 77)
    X, Y = exp2.rappel_gap_batch(suite, 200, 2, rng2)
    with torch.no_grad():
        logits, _ = m(X)
    mt = Y != -100
    short = float((logits.argmax(-1)[mt] == Y[mt]).float().mean())
    return {"seed": seed, "mem": mem, "grid": {str(k): round(v, 3) for k, v in grid.items()},
            "short_gap2": round(short, 4), "params": m.n_params(),
            "sec_per_step": r["sec_per_step"]}


if __name__ == "__main__":
    out = []
    for s in (0, 1, 2):
        for mem in (False, True):
            r = run(s, mem)
            print(json.dumps(r), flush=True)
            out.append(r)
    T.save_run("recall", out)
    for mem in (False, True):
        rows = [r for r in out if r["mem"] == mem]
        print("mem" if mem else "base",
              {g: [r["grid"][g] for r in rows] for g in ("1", "8", "50", "200", "1000")},
              "short2", [r["short_gap2"] for r in rows])
