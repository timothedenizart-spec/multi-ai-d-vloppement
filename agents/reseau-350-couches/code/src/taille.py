"""Last pass: a new task whose information is certainly in the encoding.

Word length in three classes: court (<= 4 letters), moyen (5 to 7), long (>= 8). No comparison
between two words, only the characters of one word. Same fresh group, same layer gate,
400 cycles. Growth only if the test beats chance by a clear margin.
"""
import json
import os
import random
import time

import numpy as np

from . import config as C
from . import corpus
from .aggregate import accuracy, grow_on_agg, train
from .encoding import RepEncoder
from .network import Net
from .selection import build_group, probe_batch
from .stages import DATA_PATH, write_report
from .votes import restore, snapshot

IDENT_PATH = os.path.join(C.STATE, "identities.json")
TAILLE_PATH = os.path.join(C.STATE, "datasets_taille.npz")


def build_data(per_task: int = 12000, seed: int = 0) -> dict:
    enc = RepEncoder()
    books = corpus.load_books()
    splits = {s: [b for b in books if b.split == s] for s in ("train", "val", "test")}
    out = {}
    for split, max_n in (("train", per_task), ("val", per_task // 5), ("test", per_task // 5)):
        rng = random.Random(hash((C.TASK_TAILLE, split, C.SEED, seed)) & 0xFFFFFFFF)
        rows, labels = corpus.build_taille_examples(splits[split], rng, max_n)
        order = np.argsort(np.array([len(r) for r in rows]), kind="stable")
        rows = [rows[i] for i in order]
        labels = labels[order]
        mat = corpus._pad_matrix(rows)
        out[f"taille_{split}_x"] = enc.encode_matrix(mat)
        out[f"taille_{split}_y"] = labels
    return out


def load_data() -> dict:
    if os.path.exists(TAILLE_PATH):
        with np.load(TAILLE_PATH) as z:
            return {k: z[k] for k in z.files}
    d = build_data()
    np.savez_compressed(TAILLE_PATH, **d)
    return d


def stage_taille(cycles: int = 400) -> dict:
    data = corpus.load_datasets(DATA_PATH)
    d5 = load_data()
    net = Net()
    with open(IDENT_PATH) as fh:
        payload = json.load(fh)
    memory = {k: v for k, v in payload["identities"].items()
              if int(v["task"]) not in (C.TASK_PAIRE, C.TASK_TAILLE)}
    t0 = time.perf_counter()
    built = build_group(net, memory, C.TASK_TAILLE, d5, C.NEWGROUP_BUDGET)
    group = built["group"]
    snap = snapshot(net, group)
    xg, yg = d5["taille_train_x"], d5["taille_train_y"]
    xv, yv = probe_batch(d5, C.TASK_TAILLE, "val", 1200, seed=22)
    xt, yt = probe_batch(d5, C.TASK_TAILLE, "test", 1200, seed=23)
    chance = 1.0 / C.TAILLE_CLASSES
    majority = float(np.bincount(yt).max() / yt.size)
    before = accuracy(net, group, "gate", xv, yv)["acc"]
    res = train(net, group, "gate", xg, yg, cycles)
    val = accuracy(net, group, "gate", xv, yv)
    test = accuracy(net, group, "gate", xt, yt)
    report = {"task": C.TASK_NAMES[C.TASK_TAILLE], "bounds": C.TAILLE_BOUNDS,
              "classes": {"court": "<= 4", "moyen": "5 a 7", "long": ">= 8"},
              "data": {"train": int(xg.shape[0]), "val": int(xv.shape[0]),
                       "test": int(xt.shape[0])},
              "label_counts_test": np.bincount(yt, minlength=44).tolist(),
              "chance": round(chance, 4), "majority_baseline": round(majority, 4),
              "group_size": int(sum(len(v) for v in group.values())), "layers": len(group),
              "budget": built["budget"], "cycles": cycles,
              "val_before": before, "val": val["acc"], "test": test["acc"],
              "train_acc_last": res["train_acc_last"],
              "predicted_classes": test["predicted_classes"],
              "params_added": res["agg"].n_params(),
              "growth": None}
    threshold = chance + 0.05
    if test["acc"] > threshold:
        g = grow_on_agg(net, group, res["agg"], xg, yg, cycles=50)
        after = accuracy(net, group, "gate", xt, yt)
        report["growth"] = g
        report["test_after_growth"] = after["acc"]
        report["delta_test_growth"] = round(after["acc"] - test["acc"], 4)
        report["threshold"] = round(threshold, 4)
    restore(net, snap)
    report["seconds"] = round(time.perf_counter() - t0, 1)
    write_report("taille.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "label_counts_test"}, indent=2))
    return report
