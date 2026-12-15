"""Fifth pass: repair the collective aggregation.

The measured defect: the group prediction is a mean over the layers while the update is
multiplied by the number of layers (lr * 346), and the global bias is already tilted. Three
arms, one cause each:
  1. unit  : mean over the participating neurons, no gain compensation
  2. gate  : one learned weight per layer, instead of an equal mean
  3. bias  : a dedicated bias for the group, initialised at zero

Each arm is measured on the fourth task (a group built from zero) and on the three known
tasks (eight cycles of retraining, weights restored afterwards).
"""
import json
import os
import time

import numpy as np

from . import config as C
from . import corpus
from .network import Net, softmax
from .selection import build_group, probe_batch
from .stages import DATA_PATH, write_report
from .votes import restore, snapshot

IDENT_PATH = os.path.join(C.STATE, "identities.json")
GROUPS_PATH = os.path.join(C.STATE, "groups.json")


def layer_pass(net: Net, group: dict, X: np.ndarray) -> dict:
    out = {}
    for l, idx in group.items():
        idx = np.asarray(idx, dtype=np.int64)
        if idx.size == 0:
            continue
        z = X @ net.reps[l][idx].T
        a = np.maximum(z, 0.0)
        O = net.outw[l][idx]
        out[l] = (a, z, O, a @ O, idx)
    return out


class Agg:
    """One aggregation mode, with its own parameters and its own training step."""

    def __init__(self, net: Net, group: dict, mode: str):
        self.mode = mode
        self.n_layers = max(1, len(group))
        self.n_neurons = max(1, int(sum(len(v) for v in group.values())))
        self.gate = np.ones(self.n_layers, dtype=np.float32)
        self.layers = sorted(group)
        self.bias = np.zeros(C.K_JOINT, dtype=np.float32)
        self.net = net
        # per-neuron gate: one free weight per participating neuron, initialised so that the
        # prediction is exactly the first-pass layer mean (each neuron weighs 1 / n_layers)
        self.w_neurons = {l: np.full(len(group[l]), 1.0 / self.n_layers, dtype=np.float32)
                          for l in self.layers}

    def weights(self) -> np.ndarray:
        if self.mode == "gate":
            g = np.exp(self.gate - self.gate.max())
            return (g / g.sum()).astype(np.float32)
        if self.mode == "gate_neuron":
            return np.full(self.n_layers, 1.0 / self.n_layers, dtype=np.float32)
        if self.mode == "unit":
            return np.full(self.n_layers, 1.0 / self.n_neurons, dtype=np.float32)
        return np.full(self.n_layers, 1.0 / self.n_layers, dtype=np.float32)

    def logits(self, group: dict, X: np.ndarray) -> tuple:
        passes = layer_pass(self.net, group, X)
        w = self.weights()
        out = np.zeros((X.shape[0], C.K_JOINT), dtype=np.float64)
        for i, l in enumerate(self.layers):
            if l in passes:
                if self.mode == "gate_neuron":
                    out += (passes[l][0] * self.w_neurons[l][None, :]) @ passes[l][2]
                else:
                    out += w[i] * passes[l][3]
        # the bias follows the same scale as the aggregated activation, otherwise it wins.
        # arm 3 uses its own zero bias instead of the global one.
        if self.mode == "bias":
            out += self.bias
        elif self.mode == "unit":
            out += self.net.gbias / self.n_layers
        else:
            out += self.net.gbias
        return out.astype(np.float32), passes, w

    def step(self, group: dict, X: np.ndarray, Y: np.ndarray, lr: float) -> dict:
        logits, passes, w = self.logits(group, X)
        p = softmax(logits)
        b = X.shape[0]
        rows = np.arange(b)
        dl = p.copy()
        dl[rows, Y] -= 1.0
        dl /= b
        eff = lr * (1.0 if self.mode == "unit" else self.n_layers)
        if self.mode == "unit":
            eff = lr
        for i, l in enumerate(self.layers):
            if l not in passes:
                continue
            a, z, O, L_l, idx = passes[l]
            if self.mode == "gate_neuron":
                wn = self.w_neurons[l]
                base_da = dl @ O.T                       # (b, n)
                da = base_da * wn[None, :]
                dO = ((a * wn[None, :]).T @ dl).astype(np.float32)
                # gradient of each neuron weight: a_bj * (dl_b . O_j), summed on the batch
                self.w_neurons[l] -= lr * (a * base_da).sum(0).astype(np.float32)
            else:
                dL = (w[i] * dl).astype(np.float32)
                da = dL @ O.T
                dO = (a.T @ dL).astype(np.float32)
            dz = da * (z > 0)
            np.add(self.net.reps[l][idx], -eff * (dz.T @ X), out=self.net.reps[l][idx])
            np.add(self.net.outw[l][idx], -eff * dO, out=self.net.outw[l][idx])
            if self.mode == "gate":
                self.gate[i] -= lr * float((dl * L_l).sum())
        if self.mode == "bias":
            self.bias -= lr * dl.sum(0)
        elif self.mode == "unit":
            self.net.gbias -= lr * dl.sum(0) / self.n_layers
        else:
            self.net.gbias -= lr * dl.sum(0)
        return {"acc": float((p.argmax(1) == Y).mean()),
                "loss": float(-np.log(np.maximum(p[rows, Y], 1e-9)).mean())}

    def n_params(self) -> int:
        if self.mode == "gate_neuron":
            return int(sum(len(v) for v in self.w_neurons.values()))
        return {"unit": 0, "gate": int(self.n_layers), "bias": int(C.K_JOINT)}[self.mode]


def accuracy(net: Net, group: dict, mode: str, x: np.ndarray, y: np.ndarray) -> dict:
    a = Agg(net, group, mode)
    lg, _, _ = a.logits(group, x)
    p = softmax(lg)
    return {"acc": round(float((p.argmax(1) == y).mean()), 4),
            "predicted_classes": {str(k): int(v) for k, v in
                                  zip(*np.unique(p.argmax(1), return_counts=True))}}


def train(net: Net, group: dict, mode: str, x: np.ndarray, y: np.ndarray,
          cycles: int, lr: float = C.LR_SELECTIVE, seed: int = 0) -> dict:
    a = Agg(net, group, mode)
    rng = np.random.default_rng(C.SEED + 61 + seed)
    curve = []
    for _ in range(cycles):
        idx = rng.choice(x.shape[0], size=64, replace=False)
        m = a.step(group, x[idx], y[idx], lr)
        curve.append(round(m["acc"], 4))
    return {"agg": a, "curve": curve, "train_acc_last": curve[-1] if curve else 0.0}


def grow_on_agg(net: Net, group: dict, agg: Agg, x: np.ndarray, y: np.ndarray,
                cycles: int = 50) -> dict:
    """Growth wired on the gate: grow in layers of the group that never predict a class right."""
    from .fourth import layer_deficits
    deficits = layer_deficits(net, group, x, y)
    target = [d for d in deficits if d[2] > 0][:4]
    created, grown = 0, []
    for l, _, _, miss in target:
        start = int(net.active[l])
        got = net.grow(l, miss, "gate_stagnation")
        created += got
        if got:
            group[l] = np.unique(np.append(group[l], np.arange(start, start + got, dtype=np.int64)))
            agg.w_neurons[l] = np.append(agg.w_neurons[l],
                                         np.full(got, 1.0 / agg.n_layers, dtype=np.float32))
            grown.append(l)
    before = float("nan")
    a0 = Agg(net, group, agg.mode)
    a0.gate = agg.gate
    a0.w_neurons = agg.w_neurons
    l0, _, _ = a0.logits(group, x[:1200])
    before = float((softmax(l0).argmax(1) == y[:1200]).mean())
    for _ in range(cycles):
        agg.step(group, x[:64], y[:64], C.LR_SELECTIVE)
    l1, _, _ = agg.logits(group, x[:1200])
    after = float((softmax(l1).argmax(1) == y[:1200]).mean())
    return {"created": created, "layers": len(grown), "train_acc_before": round(before, 4),
            "train_acc_after": round(after, 4), "cycles": cycles}


def stage_aggregation(arm: str, cycles: int = 150) -> dict:
    from .fourth import load_paire_data
    data = corpus.load_datasets(DATA_PATH)
    d4 = load_paire_data()
    net = Net()
    with open(GROUPS_PATH) as fh:
        groups = json.load(fh)
    with open(IDENT_PATH) as fh:
        payload = json.load(fh)
    memory = {k: v for k, v in payload["identities"].items() if int(v["task"]) != C.TASK_PAIRE}
    t0 = time.perf_counter()
    report_path = os.path.join(C.REPORTS, "aggregation.json")
    report = {"arms": {}, "task4_majority_baseline": None}
    if os.path.exists(report_path):
        with open(report_path) as fh:
            report = json.load(fh)
    report.setdefault("arms", {})
    xt0, yt0 = probe_batch(d4, C.TASK_PAIRE, "test", 1200, seed=23)
    report["task4_majority_baseline"] = round(
        float((yt0 == np.bincount(yt0).argmax()).mean()), 4)
    # --- fourth task: group built from zero
    built = build_group(net, memory, C.TASK_PAIRE, d4, C.NEWGROUP_BUDGET)
    group = built["group"]
    snap = snapshot(net, group)
    xv, yv = probe_batch(d4, C.TASK_PAIRE, "val", 1200, seed=22)
    xt, yt = probe_batch(d4, C.TASK_PAIRE, "test", 1200, seed=23)
    before_val = accuracy(net, group, arm, xv, yv)["acc"]
    xg = d4["paire_train_x"]
    yg = d4["paire_train_y"]
    res = train(net, group, arm, xg, yg, cycles)
    after_val = accuracy(net, group, arm, xv, yv)
    after_test = accuracy(net, group, arm, xt, yt)
    growth = None
    key = f"{arm}_c{cycles}"
    baseline = float(np.bincount(yt).max() / yt.size)
    if after_test["acc"] > baseline:
        # only then is the group viable: growth gets its chance on the same aggregation
        growth = grow_on_agg(net, group, res["agg"], xg, yg, cycles=50)
        after_test = accuracy(net, group, arm, xt, yt)
        after_val = accuracy(net, group, arm, xv, yv)
    # --- the three known tasks: eight cycles under the same aggregation
    old = {}
    for task in C.TASKS:
        name = C.TASK_NAMES[task]
        g = {int(l): np.asarray(v, dtype=np.int64) for l, v in groups[name].items()}
        g_snap = snapshot(net, g)
        xv2, yv2 = probe_batch(data, task, "val", 800, seed=22)
        xt2, yt2 = probe_batch(data, task, "test", 800, seed=23)
        b_val = accuracy(net, g, arm, xv2, yv2)["acc"]
        b_test = accuracy(net, g, arm, xt2, yt2)["acc"]
        train(net, g, arm, data[f"{name}_train_x"], data[f"{name}_train_y"], 8, seed=task)
        a_val = accuracy(net, g, arm, xv2, yv2)["acc"]
        a_test = accuracy(net, g, arm, xt2, yt2)["acc"]
        restore(net, g_snap)
        old[name] = {"val_before": b_val, "val_after": a_val,
                     "test_before": b_test, "test_after": a_test,
                     "delta_val": round(a_val - b_val, 4), "delta_test": round(a_test - b_test, 4)}
    restore(net, snap)
    report["arms"][key] = {
        "cycles": int(cycles),
        "task4": {"val_before": before_val, "val": after_val["acc"],
                  "test": after_test["acc"],
                  "delta_val": round(after_val["acc"] - before_val, 4),
                  "train_acc_last": res["train_acc_last"],
                  "predicted_classes": after_test["predicted_classes"],
                  "params_added": res["agg"].n_params(),
                  "group_size": int(sum(len(v) for v in group.values())),
                  "layers": len(group),
                  "majority_baseline": round(baseline, 4)},
        "old_tasks": old,
        "max_drop_test": min(v["delta_test"] for v in old.values()),
        "growth": growth,
        "seconds": round(time.perf_counter() - t0, 1)}
    write_report("aggregation.json", report)
    print(key, json.dumps(report["arms"][key]["task4"]), flush=True)
    print("growth", json.dumps(growth), flush=True)
    print("old", json.dumps(old), flush=True)
    return report
