"""M4 — on isole trois causes sur les deux taches qui echouent (B rappel, F parite).

Bras, tous a 1 800 pas, meme socle d48 (adaptateur + Titans), meme donnee :
  sgd   : temoin, SGD Nesterov lr 0,2 (identique a la piece M3)
  adam  : Adam lr 3e-3, tout le reste identique
  head  : tete de sortie decouplee (48 -> 64 -> vocab, tanh), SGD, embeddings plus lies a la sortie
  gru   : recurrence GRU a etat, cachee declaree 48, sortie liee aux embeddings, SGD

Seeds 0 et 1. Sonde 400 exemples, graine 4242. Chance : F parite 0,500 ; B rappel 0,0625.
"""
import argparse, json, math, time
import numpy as np
import torch
import torch.nn as nn
from pulse import data, tasks, model as M, train as T, common as C

TASKS = ["F_parite", "B_rappel"]
STEPS = 1800
PROBE = 4242


class HeadLM(nn.Module):
    """Socle inchange ; tete de sortie non partagee avec les embeddings."""
    def __init__(self, vocab, d=48, hid=64):
        super().__init__()
        self.trunk = M.Pulse(vocab, d=d, adapter=True, mem=True)
        self.head = nn.Sequential(nn.Linear(d, hid), nn.Tanh(), nn.Linear(hid, vocab))
        self.d = d
        self.emb = self.trunk.emb
        self.eta_p = self.trunk.eta_p

    def forward(self, x, mem_state=None, keep_h=True):
        _, aux = self.trunk(x, keep_h=True)
        return self.head(aux["hs"]), aux

    def n_params(self):
        return self.trunk.n_params() + sum(p.numel() for p in self.head.parameters())


class GRULM(nn.Module):
    """Recurrence a etat, cachee declaree 48, sortie liee aux embeddings."""
    def __init__(self, vocab, d=48, hid=48):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        nn.init.normal_(self.emb.weight, 0, 0.08)
        self.gru = nn.GRU(d, hid, batch_first=True)
        self.hid = hid

    def forward(self, x, mem_state=None, keep_h=True):
        e = self.emb(x)
        H, _ = self.gru(e)
        return H @ self.emb.weight.T, {"H": H, "hs": H, "mem": None}

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


def build(arm, vocab):
    if arm == "head":
        return HeadLM(vocab)
    if arm == "gru":
        return GRULM(vocab)
    return M.Pulse(vocab, d=48, adapter=True, mem=True)


def run(task, arm, seed, steps=STEPS, bs=64):
    torch.manual_seed(seed)
    d = data.build()
    suite = tasks.TaskSuite(d["vocab"], seed=seed)
    m = build(arm, suite.v.total())
    if arm == "adam":
        opt = torch.optim.Adam(m.parameters(), lr=3e-3)
        lr = 3e-3
    else:
        lr = 0.2
        opt = T.make_opt(m, lr)
    fn = C.task_step_fn(suite, task, bs, seed)
    t0 = time.time()
    r = T.train_steps(m, opt, fn, steps, lr)
    sec = time.time() - t0
    acc = T.score_task(m, suite, task, n=400, seed=PROBE)
    return {"task": task, "arm": arm, "seed": seed, "steps": steps, "acc": round(acc, 4),
            "params": m.n_params(), "sec": round(sec, 2),
            "sec_per_step": round(r["sec_per_step"], 5), "loss_last": round(r["loss_last"], 4),
            "chance": 0.5 if task == "F_parite" else 0.0625}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--arms", default="adam,head,gru")
    p.add_argument("--tasks", default="F_parite,B_rappel")
    p.add_argument("--seeds", default="0,1")
    p.add_argument("--tag", default="m4")
    a = p.parse_args()
    out = []
    for task in a.tasks.split(","):
        for arm in a.arms.split(","):
            for s in [int(x) for x in a.seeds.split(",")]:
                r = run(task, arm, s)
                print(json.dumps(r), flush=True)
                out.append(r)
    T.save_run(a.tag, out)
    print("\n=== M4 ===")
    for task in a.tasks.split(","):
        for arm in a.arms.split(","):
            rows = [r for r in out if r["task"] == task and r["arm"] == arm]
            if rows:
                print(task, arm, "acc", [r["acc"] for r in rows],
                      "params", rows[0]["params"], "sec", [r["sec"] for r in rows])
