"""M5 — F parite : la tache est-elle bien posee, et l'information existe-t-elle dans l'etat ?

1. comptes exacts des cibles et controle d'alignement entree -> etiquette.
2. sonde interne : classifieur lineaire sur l'etat cache du temoin SGD (1 800 pas).
   Controles : la parite, le dernier bit lu, le tag de tache.
3. balayage Adam (1e-3, 3e-3, 1e-2) sur F parite et B rappel.
"""
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pulse import data, tasks, model as M, train as T, common as C

STEPS = 1800
PROBE_SEED = 4242


def counts(n=5000):
    d = data.build()
    suite = tasks.TaskSuite(d["vocab"], seed=0)
    bit0, bit1 = suite.bit
    sets = {"train (graine 0)": 0, "sonde (graine 4242)": PROBE_SEED, "sonde 2 (graine 777)": 777}
    out = {}
    for name, sd in sets.items():
        rng = np.random.default_rng(sd)
        X, Y = suite.batch("F_parite", n, rng)
        y = Y[Y != -100]
        c0 = int((y == bit0).sum())
        c1 = int((y == bit1).sum())
        # controle d'alignement : recalculer la parite depuis l'entree et la comparer a l'etiquette
        ok = bad = 0
        for i in range(len(X)):
            row = X[i]
            bits = [1 if v == bit1 else 0 for v in row if v in (bit0, bit1)]
            pos = int(np.where(Y[i] != -100)[0][-1])
            if len(bits) == 4 and Y[i][pos] == suite.bit[sum(bits) % 2]:
                ok += 1
            else:
                bad += 1
        out[name] = {"n": int(len(y)), "cible_0": c0, "cible_1": c1,
                     "part_0": round(c0 / len(y), 4), "alignement_ok": ok, "alignement_ko": bad}
    print(json.dumps(out, indent=1))
    return out


def features(model, suite, name, n, seed):
    rng = np.random.default_rng(seed)
    X, Y = suite.batch(name, n, rng)
    with torch.no_grad():
        _, aux = model(torch.as_tensor(X), keep_h=True)
    H = aux["hs"][:, -1, :].numpy()
    y = Y[:, -1]
    return H, y


def linear_probe(H, y, seed=0, steps=600, lr=0.05):
    n = len(H)
    idx = np.random.default_rng(seed).permutation(n)
    ntr = int(0.75 * n)
    tr, te = idx[:ntr], idx[ntr:]
    mu, sd = H[tr].mean(0), H[tr].std(0) + 1e-6
    Xtr = torch.as_tensor((H[tr] - mu) / sd, dtype=torch.float32)
    Xte = torch.as_tensor((H[te] - mu) / sd, dtype=torch.float32)
    ytr = torch.as_tensor((y[tr] != y[tr, None]).astype(np.int64) if False else y[tr], dtype=torch.long)
    yte = torch.as_tensor(y[te], dtype=torch.long)
    classes = torch.unique(torch.cat([ytr, yte]))
    remap = {int(c): i for i, c in enumerate(classes)}
    ytr = torch.as_tensor([remap[int(v)] for v in ytr], dtype=torch.long)
    yte = torch.as_tensor([remap[int(v)] for v in yte], dtype=torch.long)
    clf = nn.Linear(H.shape[1], len(classes))
    opt = torch.optim.Adam(clf.parameters(), lr=lr)
    for _ in range(steps):
        loss = F.cross_entropy(clf(Xtr), ytr)
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        acc = float((clf(Xte).argmax(-1) == yte).float().mean())
        acc_tr = float((clf(Xtr).argmax(-1) == ytr).float().mean())
    vals, cnt = np.unique(yte.numpy(), return_counts=True)
    majority = float(cnt.max() / cnt.sum())
    return {"acc_test": round(acc, 4), "acc_train": round(acc_tr, 4),
            "majority_baseline": round(majority, 4), "n_test": int(len(te)),
            "n_classes": int(len(classes))}


def run_witness(task="F_parite", seed=0, steps=STEPS):
    torch.manual_seed(seed)
    d = data.build()
    suite = tasks.TaskSuite(d["vocab"], seed=seed)
    m = M.Pulse(suite.v.total(), d=48, adapter=True, mem=True)
    opt = T.make_opt(m, 0.2)
    T.train_steps(m, opt, C.task_step_fn(suite, task, 64, seed), steps, 0.2)
    acc = T.score_task(m, suite, task, n=400, seed=PROBE_SEED)
    m.eval()
    res = {"task": task, "seed": seed, "steps": steps, "acc_model": round(acc, 4),
           "probes": {}}
    H, y = features(m, suite, task, 4000, seed=seed + 31)
    res["probes"]["parite (cible)"] = linear_probe(H, np.array([int(v) for v in y]))
    # controle 1 : dernier bit de l'entree (doit etre lisible si la sonde marche)
    rng = np.random.default_rng(seed + 31)
    X, _ = suite.batch(task, 4000, rng)
    bit0, bit1 = suite.bit
    lastbit = np.array([1 if row[len([v for v in row if v in (bit0, bit1)]) - 1 + 1] == bit1 else 0
                        for row in X])
    bits_pos = np.array([[i for i, v in enumerate(row) if v in (bit0, bit1)] for row in X])
    lastbit = (X[np.arange(len(X)), bits_pos[:, -1]] == bit1).astype(np.int64)
    res["probes"]["dernier bit lu (controle)"] = linear_probe(H, lastbit)
    # controle 2 : nombre de 1 (compte, sans parite)
    cnt = bits_pos.shape[1] and (X[np.arange(len(X)), bits_pos[:, 0]] * 0 + bits_pos.shape[1])
    nb = np.array([int((row[idx_] == bit1).sum()) for row, idx_ in zip(X, bits_pos)])
    res["probes"]["nombre de 1 (controle)"] = linear_probe(H, nb)
    # distribution des predictions du modele sur la sonde
    Xs, Ys = suite.batch(task, 400, np.random.default_rng(PROBE_SEED))
    with torch.no_grad():
        pred = m(torch.as_tensor(Xs))[0].argmax(-1)
    yv = torch.as_tensor(Ys)[:, -1]
    vals, cnts = np.unique(pred[:, -1].numpy(), return_counts=True)
    inv = {int(bit0): "bit0", int(bit1): "bit1"}
    res["pred_hist"] = {inv.get(int(v), str(int(v))): int(c) for v, c in zip(vals, cnts)}
    return res


def adam_sweep(seed=0, steps=STEPS):
    d = data.build()
    out = []
    for task in ("F_parite", "B_rappel"):
        for lr in (1e-3, 3e-3, 1e-2):
            torch.manual_seed(seed)
            suite = tasks.TaskSuite(d["vocab"], seed=seed)
            m = M.Pulse(suite.v.total(), d=48, adapter=True, mem=True)
            opt = torch.optim.Adam(m.parameters(), lr=lr)
            r = T.train_steps(m, opt, C.task_step_fn(suite, task, 64, seed), steps, lr)
            acc = T.score_task(m, suite, task, n=400, seed=PROBE_SEED)
            out.append({"task": task, "arm": f"adam lr {lr:g}", "seed": seed, "steps": steps,
                        "acc": round(acc, 4), "loss_last": round(r["loss_last"], 3),
                        "params": m.n_params()})
            print(json.dumps(out[-1]), flush=True)
    return out


if __name__ == "__main__":
    res = {"counts": counts(), "probe": run_witness(), "adam": adam_sweep()}
    T.save_run("m5", res)
    print("\n=== M5 ===")
    print(json.dumps(res["probe"], indent=1))
    for r in res["adam"]:
        print(r)
