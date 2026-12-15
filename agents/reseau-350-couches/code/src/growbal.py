"""Last pass: growth wired on the balanced group that works (test 0.8008).

Book thresholds first (stagnation 0.005, overload 0.85). If growth hurts, the overload
threshold is raised above the measured value until growth no longer fires, and that value is
reported. Nothing else is changed.
"""
import json
import os
import time

import numpy as np

from . import config as C
from .bal import build_balanced
from .network import Net, softmax
from .reg import GateTrainer
from .selection import build_group, probe_batch
from .stages import write_report
from .votes import restore, snapshot

IDENT_PATH = os.path.join(C.STATE, "identities.json")
REPORT_PATH = os.path.join(C.REPORTS, "growth_balanced.json")


def deficit_layers(net: Net, group: dict, x: np.ndarray, y: np.ndarray) -> list:
    out = []
    for l, idx in group.items():
        a = np.maximum(x @ net.reps[l][idx].T, 0.0)
        pred = (a @ net.outw[l][idx]).argmax(1)
        miss = [int(c) for c in np.unique(y) if (pred[y == c] == c).mean() == 0.0]
        out.append((l, len(miss), miss, int(idx.size)))
    out.sort(key=lambda t: (-t[1], -t[3]))
    return out


def run(net: Net, group: dict, d5: dict, xg, yg, xv, yv, xt, yt,
        eps: float, overload: float, cycles: int = 400) -> dict:
    trainer = GateTrainer(net, group)
    rng = np.random.default_rng(C.SEED + 95)
    curve, triggers, created = [], [], 0
    checkpoints = {}
    for c in range(1, cycles + 1):
        idx = rng.choice(xg.shape[0], size=64, replace=False)
        m = trainer.step(xg[idx], yg[idx], C.LR_SELECTIVE)
        curve.append(m["acc"])
        if c % C.EVOLVE_EVERY == 0:
            passes = trainer.forward(xg[idx], train=False)[1]
            over = float(np.mean([(passes[l][0] > 0).mean() for l in passes]))
            window = curve[-10:]
            stag = float(max(window) - min(window)) if len(window) >= 10 else None
            pred = softmax(trainer.forward(xg[idx])[0]).argmax(1)
            miss = [int(v) for v in np.unique(yg[idx]) if (pred == v).sum() == 0]
            free = int(min(C.CAPACITY - int(net.active[l]) for l in group))
            reasons = []
            if stag is not None and stag < eps:
                reasons.append("stagnation")
            if over > overload:
                reasons.append("surcharge")
            if miss:
                reasons.append("classe_non_representee")
            if reasons and free > 0:
                target = deficit_layers(net, group, xg[idx], yg[idx])[:4]
                made = 0
                for l, _, miss_l, _ in target:
                    start = int(net.active[l])
                    got = net.grow(l, miss_l or miss, "+".join(reasons))
                    if got:
                        group[l] = np.unique(np.append(group[l],
                                                       np.arange(start, start + got, dtype=np.int64)))
                        made += got
                created += made
                triggers.append({"cycle": c, "created": made, "reasons": reasons,
                                 "stagnation": None if stag is None else round(stag, 4),
                                 "overload": round(over, 4), "group_size": int(sum(len(v) for v in group.values()))})
        if c in (100, 200, 300, 400):
            checkpoints[str(c)] = round(trainer.evaluate(xv, yv), 4)
    lg, _, _, _ = trainer.forward(xt)
    pred = softmax(lg).argmax(1)
    dist = {str(int(k)): int(v) for k, v in zip(*np.unique(pred, return_counts=True))}
    tr = trainer.evaluate(xg[:1200], yg[:1200])
    te = trainer.evaluate(xt, yt)
    return {"val_checkpoints": checkpoints, "val": round(trainer.evaluate(xv, yv), 4),
            "test": round(te, 4), "train_acc_probe": round(tr, 4),
            "gap_train_test": round(tr - te, 4), "predicted_counts": dist,
            "predicted_share": {k: round(v / pred.size, 4) for k, v in dist.items()},
            "created": created, "n_triggers": len(triggers), "triggers": triggers[:6],
            "group_size": int(sum(len(v) for v in group.values())),
            "overload_max_seen": max([t["overload"] for t in triggers], default=None)}


def stage_growth_balanced(mode: str = "book") -> dict:
    t0 = time.perf_counter()
    d5 = build_balanced()
    net = Net()
    with open(IDENT_PATH) as fh:
        payload = json.load(fh)
    memory = {k: v for k, v in payload["identities"].items()
              if int(v["task"]) not in (C.TASK_PAIRE, C.TASK_TAILLE)}
    built = build_group(net, memory, C.TASK_TAILLE, d5, C.NEWGROUP_BUDGET)
    group = built["group"]
    snap = snapshot(net, group)
    active_before = net.active.copy()
    created_before = int(net.meta.get("created_neurons", 0))
    xg, yg = d5["taille_train_x"], d5["taille_train_y"]
    xv, yv = probe_batch(d5, C.TASK_TAILLE, "val", 1200, seed=22)
    xt, yt = probe_batch(d5, C.TASK_TAILLE, "test", 1200, seed=23)
    report = {"mode": mode, "thresholds_book": {"stagnation": C.GROWTH_STAGNATION_EPS,
                                                "overload": C.GROWTH_OVERLOAD},
              "runs": {}}
    if os.path.exists(REPORT_PATH):
        with open(REPORT_PATH) as fh:
            report = json.load(fh)
    if mode == "book":
        eps, over = C.GROWTH_STAGNATION_EPS, C.GROWTH_OVERLOAD
    else:
        seen = [r.get("overload_max_seen") for r in report.get("runs", {}).values()
                if r.get("overload_max_seen") is not None]
        base = max(seen) if seen else 0.85
        eps, over = C.GROWTH_STAGNATION_EPS, round(base + 0.05, 2)
    out = run(net, group, d5, xg, yg, xv, yv, xt, yt, eps, over)
    out["eps"] = eps
    out["overload_threshold"] = over
    out["neurons_created_meta"] = int(net.meta.get("created_neurons", 0)) - created_before
    out["seconds"] = round(time.perf_counter() - t0, 1)
    restore(net, snap)
    net.active = active_before
    net.meta["created_neurons"] = created_before
    report["runs"][mode] = out
    write_report("growth_balanced.json", report)
    print(json.dumps({k: v for k, v in out.items() if k != "triggers"}, indent=2))
    return report
