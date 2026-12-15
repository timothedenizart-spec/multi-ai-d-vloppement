"""M9 — replication de la normalisation dans le modele joint (temoin relance sur les memes graines).

Langue (texte, bpc validation + test) et B rappel (exactitude), 1 800 pas, joint contre joint+norm.
Ecrit apres chaque run dans runs/m9.json pour ne rien perdre.
"""
import json, sys, time
import numpy as np
import torch
from pulse import data, tasks, model as M, train as T, common as C

PROBE = 4242


def run(task, seed, norm, steps=1800):
    torch.manual_seed(seed)
    d = data.build()
    suite = tasks.TaskSuite(d["vocab"], seed=seed)
    m = M.Pulse(suite.v.total(), d=48, adapter=True, mem=True, norm_out=norm)
    fn = (C.lm_step_fn(d, 24, 128, seed + 1) if task == "langue"
          else C.task_step_fn(suite, task, 64, seed))
    t0 = time.time()
    T.train_steps(m, T.make_opt(m, 0.2), fn, steps, 0.2)
    sec = time.time() - t0
    out = {"task": task, "seed": seed, "arm": "joint+norm" if norm else "joint",
           "steps": steps, "params": m.n_params(), "sec": round(sec, 1)}
    if task == "langue":
        for split in ("val", "test"):
            ev = T.lm_eval(m, d, split)
            out["bpc_" + split] = round(ev["bpc"], 4)
            out["top1_" + split] = round(ev["top1"], 4)
    else:
        out["acc"] = round(T.score_task(m, suite, task, n=400, seed=PROBE), 4)
    return out


def append(row):
    path = "runs/m9.json"
    try:
        with open(path) as fh:
            rows = json.load(fh)
    except Exception:
        rows = []
    rows.append(row)
    with open(path, "w") as fh:
        json.dump(rows, fh, indent=1)


if __name__ == "__main__":
    plan = [("langue", 1), ("langue", 2), ("B_rappel", 1), ("B_rappel", 2)]
    for task, seed in plan:
        for norm in (False, True):
            r = run(task, seed, norm)
            print(json.dumps(r), flush=True)
            append(r)
    # graine 0 : temoin et variante relances ici pour avoir le bpc test
    for norm in (False, True):
        r = run("langue", 0, norm)
        r["note"] = "graine 0 relancee pour le bpc test"
        print(json.dumps(r), flush=True)
        append(r)
