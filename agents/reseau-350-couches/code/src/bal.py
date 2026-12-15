"""Last check: task 5 with exactly one third of each length class, every split.

Same fresh group, same learned gate, 400 cycles. Two learning rates if the clock allows.
"""
import json
import os
import random
import time

import numpy as np

from . import config as C
from . import corpus
from .encoding import RepEncoder
from .network import Net, softmax
from .reg import GateTrainer
from .selection import build_group, probe_batch
from .stages import write_report
from .votes import restore, snapshot

IDENT_PATH = os.path.join(C.STATE, "identities.json")


def build_balanced(per_split=(12000, 1200, 1200), seed: int = 0) -> dict:
    enc = RepEncoder()
    books = corpus.load_books()
    splits = {s: [b for b in books if b.split == s] for s in ("train", "val", "test")}
    out = {}
    for split, n in zip(("train", "val", "test"), per_split):
        rng = random.Random(hash((C.TASK_TAILLE, split, "bal", seed)) & 0xFFFFFFFF)
        buckets = {0: [], 1: [], 2: []}
        for book in splits[split]:
            for w, _ in book.words:
                if 2 <= len(w) <= 14:
                    buckets[corpus.taille_class(w) - C.LABEL_OFFSET[C.TASK_TAILLE]].append(w)
        per_class = n // C.TAILLE_CLASSES
        rows, labels = [], []
        for c in range(C.TAILLE_CLASSES):
            if len(buckets[c]) < per_class:
                raise RuntimeError(f"pas assez de mots de classe {c} dans {split}")
            for w in rng.choices(buckets[c], k=per_class):
                rows.append(corpus.word_ids(w))
                labels.append(C.LABEL_OFFSET[C.TASK_TAILLE] + c)
        order = rng.sample(range(len(rows)), len(rows))
        rows = [rows[i] for i in order]
        labels = np.asarray([labels[i] for i in order], dtype=np.int32)
        out[f"taille_{split}_x"] = enc.encode_matrix(corpus._pad_matrix(rows))
        out[f"taille_{split}_y"] = labels
    return out


def stage_bal() -> dict:
    t0 = time.perf_counter()
    d5 = build_balanced()
    net = Net()
    with open(IDENT_PATH) as fh:
        payload = json.load(fh)
    memory = {k: v for k, v in payload["identities"].items()
              if int(v["task"]) not in (C.TASK_PAIRE, C.TASK_TAILLE)}
    counts = {s: np.bincount(d5[f"taille_{s}_y"], minlength=44)[40:43].tolist()
              for s in ("train", "val", "test")}
    built = build_group(net, memory, C.TASK_TAILLE, d5, C.NEWGROUP_BUDGET)
    group = built["group"]
    snap = snapshot(net, group)
    xg, yg = d5["taille_train_x"], d5["taille_train_y"]
    xv, yv = probe_batch(d5, C.TASK_TAILLE, "val", 1200, seed=22)
    xt, yt = probe_batch(d5, C.TASK_TAILLE, "test", 1200, seed=23)
    rng = np.random.default_rng(C.SEED + 93)
    probe_idx = rng.choice(xg.shape[0], size=1200, replace=False)
    xp, yp = xg[probe_idx], yg[probe_idx]
    report = {"task_counts": counts, "group_size": int(sum(len(v) for v in group.values())),
              "layers": len(group), "cycles": 400, "runs": {},
              "test_majority": round(float(np.bincount(yt).max() / yt.size), 4)}
    for lr in (C.LR_SELECTIVE, 0.005):
        g = {l: np.asarray(v, dtype=np.int64).copy() for l, v in group.items()}
        snap_lr = snapshot(net, g)
        trainer = GateTrainer(net, g)
        for _ in range(400):
            idx = rng.choice(xg.shape[0], size=64, replace=False)
            trainer.step(xg[idx], yg[idx], lr)
        tr = trainer.evaluate(xp, yp)
        va = trainer.evaluate(xv, yv)
        te = trainer.evaluate(xt, yt)
        lg, _, _, _ = trainer.forward(xt)
        pred = softmax(lg).argmax(1)
        dist = {str(int(k)): int(v) for k, v in zip(*np.unique(pred, return_counts=True))}
        report["runs"][str(lr)] = {
            "lr": lr, "train_acc_probe": round(tr, 4), "val": round(va, 4),
            "test": round(te, 4), "gap_train_test": round(tr - te, 4),
            "predicted_counts": dist,
            "predicted_share": {k: round(v / pred.size, 4) for k, v in dist.items()}}
        restore(net, snap_lr)
        print(lr, json.dumps(report["runs"][str(lr)]), flush=True)
    restore(net, snap)
    report["seconds"] = round(time.perf_counter() - t0, 1)
    write_report("balanced.json", report)
    return report
