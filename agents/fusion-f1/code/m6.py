"""M6 — decouplage lecture / recurrence.

1. re-injection : tete non lineaire 48->32->V entrainee sur etat fige, remise dans le modele.
2. decouplage generalise : recurrence entrainee 900 pas avec la lecture actuelle, puis GELEE,
   tete 48->32->V entrainee 900 pas sur l'etat fige. Compare a 1 800 pas joints.
"""
import copy, json, time
import numpy as np
import torch
import torch.nn as nn
from pulse import data, tasks, model as M, train as T, common as C

HID = 32
PROBE = 4242
TASKS = ["B_rappel", "C_comptage"]


class Readout(nn.Module):
    """Socle gele + petite tete non lineaire 48 -> 32 -> vocabulaire."""
    def __init__(self, trunk, vocab, hid=HID):
        super().__init__()
        self.trunk = trunk
        for p in self.trunk.parameters():
            p.requires_grad_(False)
        self.head = nn.Sequential(nn.Linear(trunk.d, hid), nn.Tanh(), nn.Linear(hid, vocab))
        self.d = trunk.d

    def forward(self, x, mem_state=None, keep_h=False):
        _, aux = self.trunk(x, keep_h=True)
        H = aux["hs"]
        return self.head(H), {"H": H, "hs": H, "mem": None}

    def head_params(self):
        return sum(p.numel() for p in self.head.parameters())


def joint(task, seed=0, steps=1800):
    torch.manual_seed(seed)
    d = data.build()
    suite = tasks.TaskSuite(d["vocab"], seed=seed)
    m = M.Pulse(suite.v.total(), d=48, adapter=True, mem=True)
    if task == "langue":
        fn = C.lm_step_fn(d, 24, 128, seed + 1)
    else:
        fn = C.task_step_fn(suite, task, 64, seed)
    t0 = time.time()
    T.train_steps(m, T.make_opt(m, 0.2), fn, steps, 0.2)
    sec = time.time() - t0
    if task == "langue":
        ev = T.lm_eval(m, d, "val")
        acc, extra = ev["top1"], {"bpc": round(ev["bpc"], 4)}
    else:
        acc, extra = T.score_task(m, suite, task, n=400, seed=PROBE), {}
    return {"task": task, "arm": "joint", "budget": steps, "acc": round(acc, 4),
            "params": m.n_params(), "sec": round(sec, 2), **extra}


def decoupled(task, seed=0, steps_joint=900, steps_head=900):
    """La recurrence est entrainee avec la lecture actuelle, puis gelee ; la tete est apprise seule."""
    torch.manual_seed(seed)
    d = data.build()
    suite = tasks.TaskSuite(d["vocab"], seed=seed)
    m = M.Pulse(suite.v.total(), d=48, adapter=True, mem=True)
    fn = C.lm_step_fn(d, 24, 128, seed + 1) if task == "langue" else C.task_step_fn(suite, task, 64, seed)
    t0 = time.time()
    T.train_steps(m, T.make_opt(m, 0.2), fn, steps_joint, 0.2)
    trunk_sec = time.time() - t0
    rd = Readout(m, suite.v.total())
    head_opt = torch.optim.Adam(rd.head.parameters(), lr=1e-2)
    t1 = time.time()
    T.train_steps(rd, head_opt, fn, steps_head, 1e-2)
    head_sec = time.time() - t1
    if task == "langue":
        ev = T.lm_eval(rd, d, "val")
        acc, extra = ev["top1"], {"bpc": round(ev["bpc"], 4)}
    else:
        acc, extra = T.score_task(rd, suite, task, n=400, seed=PROBE), {}
    return {"task": task, "arm": "decouple", "budget": steps_joint + steps_head,
            "acc": round(acc, 4), "params": m.n_params() + rd.head_params(),
            "head_params": rd.head_params(), "sec": round(trunk_sec + head_sec, 2),
            "sec_trunk": round(trunk_sec, 2), "sec_head": round(head_sec, 2), **extra}


def reinjection(seed=0, steps=1800, head_steps=900):
    """Tete entrainee sur etat fige (F parite), remise dans le modele, et deuxieme tete pour la langue."""
    torch.manual_seed(seed)
    d = data.build()
    suite = tasks.TaskSuite(d["vocab"], seed=seed)
    m = M.Pulse(suite.v.total(), d=48, adapter=True, mem=True)
    T.train_steps(m, T.make_opt(m, 0.2), C.task_step_fn(suite, "F_parite", 64, seed), steps, 0.2)
    joint_acc = T.score_task(m, suite, "F_parite", n=400, seed=PROBE)
    out = {"trunk_params": m.n_params(), "joint_acc_F": round(joint_acc, 4)}
    for name, fn, eval_fn in [
        ("tete_F", C.task_step_fn(suite, "F_parite", 64, seed),
         lambda r: T.score_task(r, suite, "F_parite", n=400, seed=PROBE)),
        ("tete_langue", C.lm_step_fn(d, 24, 128, seed + 1),
         lambda r: None)]:
        rd = Readout(copy.deepcopy(m), suite.v.total())
        t0 = time.time()
        T.train_steps(rd, torch.optim.Adam(rd.head.parameters(), lr=1e-2), fn, head_steps, 1e-2)
        sec = time.time() - t0
        accF = T.score_task(rd, suite, "F_parite", n=400, seed=PROBE)
        ev = T.lm_eval(rd, d, "val")
        out[name] = {"acc_F": round(accF, 4), "bpc_langue": round(ev["bpc"], 4),
                     "top1_langue": round(ev["top1"], 4), "sec": round(sec, 2),
                     "head_params": rd.head_params()}
        print(json.dumps({name: out[name]}), flush=True)
    # les deux tetes sur le meme socle gele, chacune sur sa tache
    rd = Readout(copy.deepcopy(m), suite.v.total())
    seq = [C.lm_step_fn(d, 24, 128, seed + 1), C.task_step_fn(suite, "F_parite", 64, seed)]
    g = np.random.default_rng(seed)
    mixed = lambda i: seq[i % 2](i)
    T.train_steps(rd, torch.optim.Adam(rd.head.parameters(), lr=1e-2), mixed, head_steps, 1e-2)
    out["tete_mixte"] = {"acc_F": round(T.score_task(rd, suite, "F_parite", n=400, seed=PROBE), 4),
                         "bpc_langue": round(T.lm_eval(rd, d, "val")["bpc"], 4),
                         "top1_langue": round(T.lm_eval(rd, d, "val")["top1"], 4),
                         "head_params": rd.head_params()}
    print(json.dumps(out["tete_mixte"]), flush=True)
    return out


if __name__ == "__main__":
    res = {"reinjection": reinjection()}
    print(json.dumps(res["reinjection"], indent=1), flush=True)
    rows = []
    for task in TASKS + ["langue"]:
        r = joint(task)
        print(json.dumps(r), flush=True)
        rows.append(r)
        r = decoupled(task)
        print(json.dumps(r), flush=True)
        rows.append(r)
    res["compare"] = rows
    T.save_run("m6", res)
    print("\n=== M6 ===")
    for task in TASKS + ["langue"]:
        j = [r for r in rows if r["task"] == task and r["arm"] == "joint"][0]
        dd = [r for r in rows if r["task"] == task and r["arm"] == "decouple"][0]
        print(task, "joint", j["acc"], "decouple", dd["acc"],
              "delta", round(dd["acc"] - j["acc"], 4),
              "params", j["params"], "->", dd["params"],
              "sec", j["sec"], "->", dd["sec"])
