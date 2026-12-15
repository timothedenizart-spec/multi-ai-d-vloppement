"""Stage runner: every stage loads the state, does its work, writes its measured report.

Stages are separate processes so that each heavy run stays under the 20 minute ceiling and
only one heavy run is active at a time.
"""
import json
import os
import time

import numpy as np

from . import config as C
from . import corpus
from .network import Net, create_state

DATA_PATH = os.path.join(C.STATE, "datasets.npz")


def _mem_kb(key: str) -> int:
    with open("/proc/self/status") as fh:
        for line in fh:
            if line.startswith(key):
                return int(line.split()[1])
    return 0


def write_report(name: str, payload: dict) -> str:
    os.makedirs(C.REPORTS, exist_ok=True)
    path = os.path.join(C.REPORTS, name)
    with open(path, "w") as fh:
        json.dump(payload, fh, indent=2)
    return path


# ---------------------------------------------------------------- data + state
def stage_data(per_task: int = 40000) -> dict:
    t0 = time.perf_counter()
    data = corpus.build_datasets(per_task=per_task)
    corpus.save_datasets(DATA_PATH, data)
    counts = {k: int(v.shape[0]) for k, v in data.items() if k.endswith("_y")}
    report = {"counts": counts, "seconds": round(time.perf_counter() - t0, 1),
              "splits": data["meta"]["splits"],
              "books": data["meta"]["books"]}
    write_report("data.json", report)
    print(json.dumps(counts, indent=2))
    print("seconds", report["seconds"])
    return report


def stage_init() -> None:
    t0 = time.perf_counter()
    create_state()
    print("state created in", round(time.perf_counter() - t0, 1), "s")
    print("VmHWM kB", _mem_kb("VmHWM:"))


def load_pool(data: dict):
    xs, ys, ts = [], [], []
    for task in C.TASKS:
        x, y = corpus.dataset_arrays(data, task, "train")
        xs.append(x)
        ys.append(y)
        ts.append(np.full(len(y), task, dtype=np.int8))
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(ts)


# ---------------------------------------------------------------- phase 1
PHASE1_JSONL = os.path.join(C.STATE, "phase1_layers.jsonl")
PHASE1_TOTALS = os.path.join(C.STATE, "phase1_totals.json")


def stage_phase1(start: int = 0, count: int | None = None, fresh: bool = False) -> dict:
    """Train a range of layers, 30 cycles each, and append the measured records."""
    data = corpus.load_datasets(DATA_PATH)
    X, Y, T = load_pool(data)
    net = Net()
    rng = np.random.default_rng(C.SEED + start)
    count = C.LAYERS - start if count is None else count
    per_layer = []
    t_start = time.perf_counter()
    total_transmissions = 0
    total_cycles = 0
    created_before = int(net.meta.get("created_neurons", 0))
    if fresh and os.path.exists(PHASE1_JSONL):
        os.remove(PHASE1_JSONL)
    for l in range(start, start + count):
        share = np.arange(l, X.shape[0], C.LAYERS)
        order = rng.permutation(share)
        ptr = 0
        acc_curve, loss_curve = [], []
        trans = 0
        layer_created = 0
        t_layer = time.perf_counter()
        for c in range(C.PHASE1_CYCLES):
            if ptr + C.PHASE1_BATCH > order.size:
                order = rng.permutation(share)
                ptr = 0
            batch = order[ptr:ptr + C.PHASE1_BATCH]
            ptr += C.PHASE1_BATCH
            m = net.cycle(l, X[batch], Y[batch], lr=C.LR_PHASE1)
            acc_curve.append(round(m["acc"], 4))
            loss_curve.append(round(m["loss"], 4))
            trans += m.get("transmissions", 0)
            total_cycles += 1
            # growth checks (spec section 7)
            if c in (9, 19, 29):
                probe = rng.choice(share, size=min(64, share.size), replace=False)
                z, a, O, W, logits, p = net.forward(l, X[probe])
                pred = p.argmax(1)
                truth = Y[probe]
                present = np.unique(truth)
                deficit = [int(cl) for cl in present if (pred[truth == cl] == cl).mean() == 0.0]
                recent = acc_curve[-10:]
                stagnant = (max(recent) - min(recent)) < 0.005 and c >= 19
                overloaded = float((a > 0).mean()) > 0.85
                reason = []
                if deficit:
                    reason.append("classes_non_representees")
                if stagnant:
                    reason.append("stagnation")
                if overloaded:
                    reason.append("surcharge")
                if reason:
                    layer_created += net.grow(l, deficit, "+".join(reason))
        total_transmissions += trans
        per_layer.append({
            "layer": l,
            "acc_first": acc_curve[0],
            "acc_last": acc_curve[-1],
            "acc_mean_last10": round(float(np.mean(acc_curve[-10:])), 4),
            "loss_last": loss_curve[-1],
            "transmissions": trans,
            "created": layer_created,
            "active_neurons": int(net.active[l]),
            "seconds": round(time.perf_counter() - t_layer, 3),
        })
        if l % 25 == 0:
            print(f"layer {l:3d} acc {acc_curve[-1]:.3f} created {layer_created} "
                  f"({time.perf_counter() - t_start:.0f}s)", flush=True)
        with open(PHASE1_JSONL, "a") as fh:
            fh.write(json.dumps(per_layer[-1]) + "\n")
    net.save()
    wall = time.perf_counter() - t_start
    totals = {"layer_cycles": 0, "transmissions": 0, "seconds": 0.0,
              "created": 0, "vmhwm_kb": 0}
    if os.path.exists(PHASE1_TOTALS):
        with open(PHASE1_TOTALS) as fh:
            totals = json.load(fh)
    totals["layer_cycles"] += total_cycles
    totals["transmissions"] += total_transmissions
    totals["seconds"] += wall
    totals["created"] += int(net.meta["created_neurons"]) - created_before
    totals["vmhwm_kb"] = max(totals.get("vmhwm_kb", 0), _mem_kb("VmHWM:"))
    with open(PHASE1_TOTALS, "w") as fh:
        json.dump(totals, fh)
    summary = {"layers": count, "start": start, "layer_cycles": total_cycles,
               "transmissions": total_transmissions,
               "seconds_per_layer_cycle": round(wall / max(1, total_cycles), 4),
               "wall_seconds": round(wall, 1),
               "mean_acc_last10": round(float(np.mean([p["acc_mean_last10"] for p in per_layer])), 4),
               "created": totals["created"]}
    print(json.dumps(summary, indent=2))
    return summary


def stage_phase1_report() -> dict:
    records = []
    with open(PHASE1_JSONL) as fh:
        for line in fh:
            records.append(json.loads(line))
    records.sort(key=lambda r: r["layer"])
    with open(PHASE1_TOTALS) as fh:
        totals = json.load(fh)
    net = Net(mode="r")
    report = {
        "layers_trained": len(records),
        "cycles_per_layer": C.PHASE1_CYCLES,
        "batch": C.PHASE1_BATCH,
        "n_neurons_initial": C.N_NEURONS,
        "capacity": C.CAPACITY,
        "neurons_created_total": int(net.meta["created_neurons"]),
        "total_neurons_live": int(net.active.sum()),
        "layer_cycles": totals["layer_cycles"],
        "transmissions_total": totals["transmissions"],
        "transmissions_per_layer_cycle": round(totals["transmissions"] / max(1, totals["layer_cycles"]), 1),
        "seconds_per_layer_cycle": round(totals["seconds"] / max(1, totals["layer_cycles"]), 4),
        "wall_seconds": round(totals["seconds"], 1),
        "mean_acc_first": round(float(np.mean([r["acc_first"] for r in records])), 4),
        "mean_acc_last10": round(float(np.mean([r["acc_mean_last10"] for r in records])), 4),
        "layers_with_growth": int(sum(1 for r in records if r["created"] > 0)),
        "vmhwm_kb": totals["vmhwm_kb"],
        "per_layer": records,
    }
    write_report("phase1.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "per_layer"}, indent=2))
    return report


# ---------------------------------------------------------------- harmonization
def stage_harmonize() -> dict:
    data = corpus.load_datasets(DATA_PATH)
    X, Y, T = load_pool(data)
    rng = np.random.default_rng(C.SEED + 1)
    idx = rng.choice(X.shape[0], size=C.HARMONIZE_BATCH, replace=False)
    net = Net()
    t0 = time.perf_counter()
    metrics = net.harmonize(X[idx], Y[idx])
    net.save()
    metrics["seconds"] = round(time.perf_counter() - t0, 1)
    metrics["probe_size"] = int(idx.size)
    write_report("harmonize.json", metrics)
    print(json.dumps(metrics, indent=2))
    return metrics


# ---------------------------------------------------------------- identities
def stage_identities(label: str = "phase1") -> dict:
    data = corpus.load_datasets(DATA_PATH)
    probes = {}
    for task in C.TASKS:
        x, y = corpus.dataset_arrays(data, task, "train")
        rng = np.random.default_rng(C.SEED + 2 + task)
        idx = rng.choice(x.shape[0], size=64, replace=False)
        probes[task] = (x[idx], y[idx])
    net = Net()
    t0 = time.perf_counter()
    task_acc = {}
    memory = net.assign_identities(probes, top_k=8, task_acc=task_acc)
    path = os.path.join(C.STATE, "identities.json")
    existing = {}
    if os.path.exists(path):
        with open(path) as fh:
            existing = json.load(fh)
    mem = existing.get("identities", {})
    mem = net.merge_memory(mem, memory, label)
    payload = {
        "identities": mem,
        "by_task": {},
        "layer_task_accuracy": {C.TASK_NAMES[t]: {"mean": round(float(np.mean(v)), 4),
                                                  "max": round(float(np.max(v)), 4),
                                                  "min": round(float(np.min(v)), 4)}
                                for t, v in task_acc.items()},
        "seconds": round(time.perf_counter() - t0, 1),
        "label": label,
    }
    for ident, rec in mem.items():
        payload["by_task"].setdefault(C.TASK_NAMES[rec["task"]], []).append(ident)
    with open(path, "w") as fh:
        json.dump(payload, fh, indent=2)
    net.save()
    summary = {
        "identities": len(mem),
        "neurons_with_identity": int(sum(len(r["neurons"]) for r in mem.values())),
        "per_task": {k: len(v) for k, v in payload["by_task"].items()},
        "layer_task_accuracy": payload["layer_task_accuracy"],
        "seconds": payload["seconds"],
    }
    write_report(f"identities_{label}.json", summary)
    print(json.dumps(summary, indent=2))
    return summary
