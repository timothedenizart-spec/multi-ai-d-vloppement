"""Sixth pass: can regularisation or a concentrated zone close the 53-point train/test gap?

Task 5 (word length, three classes), fresh group, one learned weight per layer.
Arms: dropout on the active neurons (0.2, 0.5), L2 penalty on the gate weights, and a group
taken from 40 contiguous layers instead of 350, with the same budget.
"""
import json
import os
import time

import numpy as np

from . import config as C
from . import corpus
from .aggregate import accuracy, layer_pass
from .network import Net, softmax
from .selection import build_group, probe_batch, score_candidates
from .stages import DATA_PATH, write_report
from .taille import load_data
from .votes import restore, snapshot

IDENT_PATH = os.path.join(C.STATE, "identities.json")
ZONE = (150, 190)


class GateTrainer:
    def __init__(self, net: Net, group: dict, dropout: float = 0.0, gate_l2: float = 0.0,
                 seed: int = 0):
        self.net = net
        self.group = group
        self.layers = sorted(group)
        self.gate = np.ones(len(self.layers), dtype=np.float32)
        self.dropout = float(dropout)
        self.gate_l2 = float(gate_l2)
        self.rng = np.random.default_rng(C.SEED + 71 + seed)

    def forward(self, x: np.ndarray, train: bool = False) -> tuple:
        passes = layer_pass(self.net, self.group, x)
        g = np.exp(self.gate - self.gate.max())
        w = g / g.sum()
        out = np.zeros((x.shape[0], C.K_JOINT), dtype=np.float64)
        masks = {}
        for i, l in enumerate(self.layers):
            if l not in passes:
                continue
            a = passes[l][0]
            if train and self.dropout > 0:
                keep = (self.rng.random(a.shape) >= self.dropout).astype(np.float32)
                a = a * keep / (1.0 - self.dropout)
                masks[l] = keep / (1.0 - self.dropout)
            out += w[i] * (a @ passes[l][2])
        out += self.net.gbias
        return out.astype(np.float32), passes, w, masks

    def step(self, x: np.ndarray, y: np.ndarray, lr: float) -> dict:
        logits, passes, w, masks = self.forward(x, train=True)
        p = softmax(logits)
        b = x.shape[0]
        rows = np.arange(b)
        dl = p.copy()
        dl[rows, y] -= 1.0
        dl /= b
        eff = lr * len(self.layers)
        for i, l in enumerate(self.layers):
            if l not in passes:
                continue
            a, z, O, L_l, idx = passes[l]
            dL = (w[i] * dl).astype(np.float32)
            if l in masks:
                a = a * masks[l]
            da = dL @ O.T
            dz = da * (z > 0)
            np.add(self.net.reps[l][idx], -eff * (dz.T @ x), out=self.net.reps[l][idx])
            np.add(self.net.outw[l][idx], -eff * (a.T @ dL), out=self.net.outw[l][idx])
            grad_g = float((dl * (a @ O)).sum())
            if self.gate_l2:
                grad_g += self.gate_l2 * float(self.gate[i])
            self.gate[i] -= lr * grad_g
        # without this line the global bias keeps its old tilt and every arm predicts class 41";
        self.net.gbias -= lr * dl.sum(0)
        return {"acc": float((p.argmax(1) == y).mean())}

    def evaluate(self, x: np.ndarray, y: np.ndarray) -> float:
        lg, _, _, _ = self.forward(x)
        return float((softmax(lg).argmax(1) == y).mean())


def concentrated_group(net: Net, d5: dict, budget: int) -> dict:
    """Same budget, but every neuron comes from 40 contiguous layers (150 to 189)."""
    px, py = probe_batch(d5, C.TASK_TAILLE, "train", 48, seed=0)
    dist = {l: np.zeros(int(net.active[l]), dtype=np.float32) for l in range(C.LAYERS)}
    scored = score_candidates(net, px, py, dist, exclude=set())
    order = np.argsort(-scored["score"])
    chosen = [scored["keys"][i] for i in order if ZONE[0] <= scored["keys"][i][0] < ZONE[1]]
    chosen = chosen[:budget]
    group = {}
    for l, slot in chosen:
        group.setdefault(int(l), []).append(int(slot))
    return {l: np.asarray(sorted(set(v)), dtype=np.int64) for l, v in group.items()}


def stage_reg(arm: str) -> dict:
    d5 = load_data()
    net = Net()
    with open(IDENT_PATH) as fh:
        payload = json.load(fh)
    memory = {k: v for k, v in payload["identities"].items()
              if int(v["task"]) not in (C.TASK_PAIRE, C.TASK_TAILLE)}
    t0 = time.perf_counter()
    if arm == "zone":
        group = concentrated_group(net, d5, C.NEWGROUP_BUDGET)
        budget = C.NEWGROUP_BUDGET
    else:
        built = build_group(net, memory, C.TASK_TAILLE, d5, C.NEWGROUP_BUDGET)
        group = built["group"]
        budget = built["budget"]
    snap = snapshot(net, group)
    xg, yg = d5["taille_train_x"], d5["taille_train_y"]
    xv, yv = probe_batch(d5, C.TASK_TAILLE, "val", 1200, seed=22)
    xt, yt = probe_batch(d5, C.TASK_TAILLE, "test", 1200, seed=23)
    rng = np.random.default_rng(C.SEED + 91)
    probe_idx = rng.choice(xg.shape[0], size=1200, replace=False)
    xp, yp = xg[probe_idx], yg[probe_idx]
    dropout = 0.2 if arm == "dropout02" else (0.5 if arm == "dropout05" else 0.0)
    l2 = 0.01 if arm == "gate_l2" else 0.0
    trainer = GateTrainer(net, group, dropout=dropout, gate_l2=l2)
    curve = []
    for _ in range(400):
        idx = rng.choice(xg.shape[0], size=64, replace=False)
        curve.append(trainer.step(xg[idx], yg[idx], C.LR_SELECTIVE)["acc"])
    train_acc = trainer.evaluate(xp, yp)
    val = trainer.evaluate(xv, yv)
    test = trainer.evaluate(xt, yt)
    lg, _, _, _ = trainer.forward(xt)
    pred = softmax(lg).argmax(1)
    counts = {str(int(k)): int(v) for k, v in zip(*np.unique(pred, return_counts=True))}
    majority_rate = float(np.bincount(yt).max() / yt.size)
    out = {"arm": arm, "dropout": dropout, "gate_l2": l2,
           "group_size": int(sum(len(v) for v in group.values())), "layers": len(group),
           "budget": budget, "cycles": 400,
           "train_acc_probe": round(train_acc, 4), "val": round(val, 4),
           "test": round(test, 4), "gap_train_test": round(train_acc - test, 4),
           "predicted_counts": counts, "test_majority_rate": round(majority_rate, 4),
           "chance": round(1.0 / C.TAILLE_CLASSES, 4),
           "curve_last": curve[-1], "seconds": round(time.perf_counter() - t0, 1)}
    restore(net, snap)
    path = os.path.join(C.REPORTS, "regularisation.json")
    report = {"arms": {}, "task": C.TASK_NAMES[C.TASK_TAILLE], "zone": list(ZONE)}
    if os.path.exists(path):
        with open(path) as fh:
            report = json.load(fh)
    report.setdefault("arms", {})
    report["arms"][arm] = out
    write_report("regularisation.json", report)
    print(json.dumps(out, indent=2))
    return report
