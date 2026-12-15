"""M3 — le plafond de 0,634 vient-il du BUDGET ou du SOCLE ?

3 taches qui echouent (B rappel, F parite, C comptage), une a la fois, aucune interference,
graine fixee : 0 pour l'init et l'ordre des donnees, 4242 pour la sonde.
1. courbe de budget : 900 / 1800 / 3600 pas, socle d48.
2. courbe de capacite : socle d96, au meilleur budget trouve au point 1, memes pas, meme donnee.
"""
import argparse, json, time
import numpy as np
import torch
from pulse import data, tasks, model as M, train as T, common as C

TASKS = ["B_rappel", "F_parite", "C_comptage"]
SEED = 0
PROBE = 4242
BUDGETS = [900, 1800, 3600]


def one(taskname, width, steps, seed=SEED, lr=0.2, bs=64):
    torch.manual_seed(seed)
    d = data.build()
    suite = tasks.TaskSuite(d["vocab"], seed=seed)
    m = M.Pulse(suite.v.total(), d=width, adapter=True, mem=True)
    opt = T.make_opt(m, lr)
    fn = C.task_step_fn(suite, taskname, bs, seed)   # meme flux de donnees a chaque essai
    t0 = time.time()
    r = T.train_steps(m, opt, fn, steps, lr)
    sec = time.time() - t0
    acc = T.score_task(m, suite, taskname, n=400, seed=PROBE)
    nparam = m.n_params()
    return {"task": taskname, "width": width, "steps": steps, "acc": round(acc, 4),
            "params": nparam, "sec": round(sec, 2),
            "sec_per_step": round(r["sec_per_step"], 5),
            "mem_bytes_w_m": nparam * 8, "loss_last": round(r["loss_last"], 4),
            "seed": seed, "probe_seed": PROBE}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="m3")
    a = p.parse_args()
    out = []
    for t in TASKS:
        curve = []
        for s in BUDGETS:
            r = one(t, 48, s)
            print(json.dumps(r), flush=True)
            curve.append(r)
            out.append(r)
        best = max(curve, key=lambda r: (r["acc"], -r["steps"]))
        print(f"# {t}: meilleur point {best['steps']} pas, acc {best['acc']}", flush=True)
        r = one(t, 96, best["steps"])
        r["ref_budget"] = best["steps"]
        print(json.dumps(r), flush=True)
        out.append(r)
    T.save_run(a.tag, out)
    print("\n=== M3 ===")
    for t in TASKS:
        rows = [r for r in out if r["task"] == t]
        print(t, [(r["width"], r["steps"], r["acc"], r["params"], r["sec"]) for r in rows])
