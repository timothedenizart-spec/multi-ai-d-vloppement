"""M8 — deux mesures finales.

1. decouplage AVEC tetes standardisees (meme protocole que M6, 900 joints + 900 tete, 1 800 au total).
2. normalisation dans le modele joint, une couche LayerNorm entre l'etat cache et la lecture liee,
   entrainee avec le reste, rien de gele. Comparee au temoin joint de M6 (memes graine et budget).
"""
import copy, json, time
import numpy as np
import torch
import torch.nn as nn
from pulse import data, tasks, model as M, train as T, common as C

PROBE = 4242
HID = 32


class StdReadout(nn.Module):
    """Socle gele + entree standardisee + petite tete 48 -> 32 -> vocabulaire."""
    def __init__(self, trunk, vocab, mu, sd, hid=HID):
        super().__init__()
        self.trunk = trunk
        for p in self.trunk.parameters():
            p.requires_grad_(False)
        self.register_buffer("mu", torch.as_tensor(mu, dtype=torch.float32))
        self.register_buffer("sd", torch.as_tensor(sd, dtype=torch.float32))
        self.head = nn.Sequential(nn.Linear(trunk.d, hid), nn.Tanh(), nn.Linear(hid, vocab))
        self.d = trunk.d

    def forward(self, x, mem_state=None, keep_h=False):
        _, aux = self.trunk(x, keep_h=True)
        H = (aux["hs"] - self.mu) / self.sd
        return self.head(H), {"H": H, "hs": H, "mem": None}

    def head_params(self):
        return sum(p.numel() for p in self.head.parameters())


def lm_or_task(task, d, suite, seed):
    return (C.lm_step_fn(d, 24, 128, seed + 1) if task == "langue"
            else C.task_step_fn(suite, task, 64, seed))


def evaluate(model, task, d, suite):
    if task == "langue":
        ev = T.lm_eval(model, d, "val")
        return {"acc": round(ev["top1"], 4), "bpc": round(ev["bpc"], 4)}
    return {"acc": round(T.score_task(model, suite, task, n=400, seed=PROBE), 4)}


def decoupled_std(task, seed=0, steps_joint=900, steps_head=900, lr_head=0.02):
    torch.manual_seed(seed)
    d = data.build()
    suite = tasks.TaskSuite(d["vocab"], seed=seed)
    m = M.Pulse(suite.v.total(), d=48, adapter=True, mem=True)
    fn = lm_or_task(task, d, suite, seed)
    t0 = time.time()
    T.train_steps(m, T.make_opt(m, 0.2), fn, steps_joint, 0.2)
    trunk_sec = time.time() - t0
    X, _ = (suite.batch(task, 512, np.random.default_rng(seed + 7)) if task != "langue"
            else (np.stack([d["train"][s:s + 128] for s in
                            np.random.default_rng(seed + 7).integers(0, len(d["train"]) - 129, 512)]), None))
    with torch.no_grad():
        H = m(torch.as_tensor(X), keep_h=True)[1]["hs"].reshape(-1, 48).numpy()
    mu, sd = H.mean(0), H.std(0) + 1e-6
    rd = StdReadout(m, suite.v.total(), mu, sd)
    t1 = time.time()
    T.train_steps(rd, torch.optim.Adam(rd.head.parameters(), lr=lr_head), fn, steps_head, lr_head)
    head_sec = time.time() - t1
    ev = evaluate(rd, task, d, suite)
    return {"task": task, "arm": "decouple+std", "budget": steps_joint + steps_head, **ev,
            "params": m.n_params() + rd.head_params(), "head_params": rd.head_params(),
            "sec": round(trunk_sec + head_sec, 2), "sec_trunk": round(trunk_sec, 2),
            "sec_head": round(head_sec, 2)}


def norm_joint(task, seed=0, steps=1800):
    torch.manual_seed(seed)
    d = data.build()
    suite = tasks.TaskSuite(d["vocab"], seed=seed)
    m = M.Pulse(suite.v.total(), d=48, adapter=True, mem=True, norm_out=True)
    fn = lm_or_task(task, d, suite, seed)
    t0 = time.time()
    T.train_steps(m, T.make_opt(m, 0.2), fn, steps, 0.2)
    sec = time.time() - t0
    ev = evaluate(m, task, d, suite)
    return {"task": task, "arm": "joint+norm", "budget": steps, **ev,
            "params": m.n_params(), "sec": round(sec, 2)}


if __name__ == "__main__":
    rows = []
    for task in ("B_rappel", "C_comptage", "langue"):
        for fn in (norm_joint, decoupled_std):
            r = fn(task)
            print(json.dumps(r), flush=True)
            rows.append(r)
    T.save_run("m8", rows)
    print("\n=== M8 (temoin joint = M6, memes graine et budget) ===")
    ref = {r["task"]: r for r in json.load(open("runs/m6.json"))["compare"] if r["arm"] == "joint"}
    for task in ("B_rappel", "C_comptage", "langue"):
        j = ref[task]
        for r in [x for x in rows if x["task"] == task]:
            print(task, r["arm"], "acc", r["acc"], "bpc", r.get("bpc"), "vs joint", j["acc"],
                  j.get("bpc"), "delta", round(r["acc"] - j["acc"], 4),
                  "params", r["params"], "sec", r["sec"])
