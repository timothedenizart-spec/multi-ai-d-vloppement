"""M7 — les trois differences entre la sonde (1,000) et la tete re-injectee (0,495), isolees.

Sonde de reference (M5) : 48 -> 32 -> 2 sorties, 1 500 pas Adam lr 0,02, etat vivant, hors modele.
On isole, sur F parite, graine 0, sonde 400 exemples (graine 4242) :
  A. dimension de sortie : 2 sorties, 900 pas, lr 1e-2, socle gele apres 900 pas
  B. duree + lr         : 2 sorties, 1 500 pas, lr 0,02, socle gele apres 900 pas
  C. socle gele tard    : 2 sorties, 1 500 pas, lr 0,02, socle gele apres 1 800 pas
  D. controle           : 1 141 sorties (vocabulaire), 1 500 pas, lr 0,02, socle gele apres 1 800 pas
"""
import json
import numpy as np
import torch
import torch.nn as nn
from pulse import data, tasks, model as M, train as T, common as C

PROBE = 4242


def run(trunk_steps, head_steps, lr, classes, hid=32, seed=0):
    torch.manual_seed(seed)
    d = data.build()
    suite = tasks.TaskSuite(d["vocab"], seed=seed)
    m = M.Pulse(suite.v.total(), d=48, adapter=True, mem=True)
    T.train_steps(m, T.make_opt(m, 0.2), C.task_step_fn(suite, "F_parite", 64, seed),
                  trunk_steps, 0.2)
    joint = T.score_task(m, suite, "F_parite", n=400, seed=PROBE)
    for p in m.parameters():
        p.requires_grad_(False)
    idx = {int(g): i for i, g in enumerate(suite.bit)}
    net = nn.Sequential(nn.Linear(48, hid), nn.Tanh(), nn.Linear(hid, classes))
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    for _ in range(head_steps):
        X, Y = suite.batch("F_parite", 64, rng)
        with torch.no_grad():
            H = m(torch.as_tensor(X), keep_h=True)[1]["hs"]
        y = Y[:, -1]
        y = torch.as_tensor([idx[int(v)] for v in y] if classes == 2 else y)
        loss = nn.functional.cross_entropy(net(H[:, -1]), y)
        opt.zero_grad(); loss.backward(); opt.step()
    X, Y = suite.batch("F_parite", 400, np.random.default_rng(PROBE))
    with torch.no_grad():
        H = m(torch.as_tensor(X), keep_h=True)[1]["hs"]
        pred = net(H[:, -1]).argmax(-1)
    yy = [idx[int(v)] for v in Y[:, -1]] if classes == 2 else Y[:, -1]
    acc = float((pred == torch.as_tensor(yy)).float().mean())
    return {"trunk_steps": trunk_steps, "head_steps": head_steps, "lr": lr,
            "classes": classes, "acc_joint": round(joint, 4), "acc_head": round(acc, 4),
            "params_trunk": m.n_params(),
            "params_head": sum(p.numel() for p in net.parameters())}


if __name__ == "__main__":
    V = data.build()["vocab"] + 60
    arms = [
        ("A dimension 2 sorties, 900 pas, lr 1e-2", dict(trunk_steps=900, head_steps=900, lr=1e-2, classes=2)),
        ("B duree 1500 pas, lr 0,02", dict(trunk_steps=900, head_steps=1500, lr=0.02, classes=2)),
        ("C socle gele apres 1800 pas", dict(trunk_steps=1800, head_steps=1500, lr=0.02, classes=2)),
        ("D controle 1141 sorties, 1500 pas, lr 0,02", dict(trunk_steps=1800, head_steps=1500, lr=0.02, classes=V)),
    ]
    out = []
    for name, kw in arms:
        r = run(**kw)
        r["arm"] = name
        print(json.dumps(r), flush=True)
        out.append(r)
    T.save_run("m7", out)
