"""Third pass: a fourth real task, and the growth conditions of phase 2, measured.

1. The fourth task (which of two words is longer) never enters the network before the end of
   the run. The router sees it first, then the selective cycle builds a group for it.
2. The four growth conditions of the specification are instrumented cycle by cycle during a
   phase-2 training: stagnation, overload, class not represented, missing resources.
"""
import json
import os
import random
import time

import numpy as np

from . import config as C
from . import corpus
from .encoding import RepEncoder
from .network import Net, group_forward, softmax
from .router import (Router, build_identity_fingerprints, identity_fingerprint,
                     identity_templates)
from .selection import (build_group, evaluate_group, probe_batch, task_complexity,
                        train_group)
from .stages import DATA_PATH, write_report
from .votes import accuracy, evaluate_all

PAIRE_PATH = os.path.join(C.STATE, "datasets_paire.npz")
IDENT_PATH = os.path.join(C.STATE, "identities.json")
GROUPS_PATH = os.path.join(C.STATE, "groups.json")
VOTES_PATH = os.path.join(C.STATE, "votes.npz")
ROUTER2_PATH = os.path.join(C.STATE, "router_after_phase2.npz")


# ------------------------------------------------------------------ fourth task data
def build_paire_data(per_task: int = 12000) -> dict:
    encoder = RepEncoder()
    books = corpus.load_books()
    splits = {s: [b for b in books if b.split == s] for s in ("train", "val", "test")}
    data = {}
    for split, max_n in (("train", per_task), ("val", per_task // 5), ("test", per_task // 5)):
        rng = random.Random(hash((C.TASK_PAIRE, split, C.SEED)) & 0xFFFFFFFF)
        rows, labels = corpus.build_paire_examples(splits[split], rng, max_n)
        order = np.argsort(np.array([len(r) for r in rows]), kind="stable")
        rows = [rows[i] for i in order]
        labels = labels[order]
        mat = corpus._pad_matrix(rows)
        data[f"paire_{split}_x"] = encoder.encode_matrix(mat)
        data[f"paire_{split}_y"] = labels
    return data


def load_paire_data() -> dict:
    if os.path.exists(PAIRE_PATH):
        with np.load(PAIRE_PATH) as z:
            return {k: z[k] for k in z.files}
    data = build_paire_data()
    np.savez_compressed(PAIRE_PATH, **data)
    return data


# ------------------------------------------------------------------ growth conditions
def conditions(net: Net, group: dict, batch_x: np.ndarray, batch_y: np.ndarray,
               curve: list) -> dict:
    """The four conditions of the specification, each with a measured value."""
    logits, acts, _ = group_forward(net, group, batch_x)
    p = softmax(logits)
    pred = p.argmax(1)
    present = np.unique(batch_y)
    not_represented = int(sum(1 for c in present if (pred[batch_y == c] == c).mean() == 0.0))
    overload = float(np.mean([(acts[l] > 0).mean() for l in acts]))
    free = int(min(C.CAPACITY - int(net.active[l]) for l in group))
    window = curve[-10:]
    stagnation = float(max(window) - min(window)) if len(window) >= 10 else None
    return {
        "stagnation_range": stagnation,
        "stagnation_trigger": stagnation is not None and stagnation < C.GROWTH_STAGNATION_EPS,
        "overload_fraction": overload,
        "overload_trigger": overload > C.GROWTH_OVERLOAD,
        "classes_not_represented": not_represented,
        "not_represented_trigger": not_represented > 0,
        "free_slots_min": free,
        "resources_trigger": free <= 0,
        "accuracy": float((pred == batch_y).mean()),
    }


def train_instrumented(net: Net, group: dict, x: np.ndarray, y: np.ndarray,
                       cycles: int) -> dict:
    rng = np.random.default_rng(C.SEED + 51)
    curve, records, losses = [], [], []
    for c in range(cycles):
        idx = rng.choice(x.shape[0], size=64, replace=False)
        m = group_cycle_simple(net, group, x[idx], y[idx])
        curve.append(round(float(m["acc"]), 4))
        losses.append(round(float(m["loss"]), 4))
        rec = conditions(net, group, x[idx], y[idx], curve)
        rec["cycle"] = c
        records.append(rec)
    return {"curve": curve, "losses": losses, "records": records}


def group_cycle_simple(net: Net, group: dict, X: np.ndarray, Y: np.ndarray) -> dict:
    from .network import group_cycle
    return group_cycle(net, group, X, Y, C.LR_SELECTIVE)


def summarize(records: list) -> dict:
    def col(key):
        vals = [r[key] for r in records if r[key] is not None]
        return {"min": round(float(min(vals)), 4) if vals else None,
                "mean": round(float(np.mean(vals)), 4) if vals else None,
                "max": round(float(max(vals)), 4) if vals else None}
    trig = {k: int(sum(1 for r in records if r[k])) for k in
            ("stagnation_trigger", "overload_trigger", "not_represented_trigger",
             "resources_trigger")}
    return {"stagnation_range": col("stagnation_range"),
            "overload_fraction": col("overload_fraction"),
            "classes_not_represented": col("classes_not_represented"),
            "free_slots_min": col("free_slots_min"),
            "cycles_triggered": trig, "cycles": len(records)}


def scan_thresholds(records: list) -> dict:
    """Lower the closest threshold until the condition triggers, and say at which value."""
    stag = [r["stagnation_range"] for r in records if r["stagnation_range"] is not None]
    over = [r["overload_fraction"] for r in records]
    out = {"stagnation": {"book_threshold": C.GROWTH_STAGNATION_EPS,
                          "measured_min": round(float(min(stag)), 4) if stag else None,
                          "threshold_that_triggers": None},
           "overload": {"book_threshold": C.GROWTH_OVERLOAD,
                        "measured_max": round(float(max(over)), 4) if over else None,
                        "threshold_that_triggers": None}}
    for eps in C.STAGNATION_SCAN:
        if stag and min(stag) < eps:
            out["stagnation"]["threshold_that_triggers"] = eps
            break
    for thr in C.OVERLOAD_SCAN:
        if over and max(over) > thr:
            out["overload"]["threshold_that_triggers"] = thr
            break
    return out


def layer_deficits(net: Net, group: dict, x: np.ndarray, y: np.ndarray) -> list:
    """Per layer of the group: the classes it never predicts correctly."""
    out = []
    for l, idx in group.items():
        z = x @ net.reps[l][idx].T
        a = np.maximum(z, 0.0)
        lgt = a @ net.outw[l][idx]
        pred = lgt.argmax(1)
        miss = [int(c) for c in np.unique(y) if (pred[y == c] == c).mean() == 0.0]
        out.append((l, len(idx), len(miss), miss))
    out.sort(key=lambda t: (-t[2], -t[1]))
    return out


def trigger_growth(net: Net, group: dict, scan: dict, x: np.ndarray, y: np.ndarray,
                   cycles_after: int = 8) -> dict:
    """Apply the threshold found by measurement, grow, retrain, and measure the effect."""
    eps = scan["stagnation"]["threshold_that_triggers"]
    if eps is None:
        return {"triggered": False, "reason": "no condition reaches a trigger in the scan"}
    deficits = layer_deficits(net, group, x, y)
    before = int(net.meta.get("created_neurons", 0))
    target = [d for d in deficits if d[2] > 0][:8]
    created, grown = 0, []
    for l, _, _, miss in target:
        start = int(net.active[l])
        got = net.grow(l, miss, f"phase2_stagnation<{eps}")
        created += got
        if got:
            grown.append((l, start, got))
    # the new neurons join the group so that they are trained
    for l, start, got in grown:
        group[l] = np.unique(np.append(group.get(l, np.array([], dtype=np.int64)),
                                       np.arange(start, start + got, dtype=np.int64)))
    res = train_instrumented(net, group, x, y, cycles_after)
    return {"triggered": True, "threshold_used": eps, "layers_grown": len(target),
            "created": created, "created_meta": int(net.meta.get("created_neurons", 0)) - before,
            "group_size_after": int(sum(len(v) for v in group.values())),
            "curve_after": res["curve"],
            "conditions_after": summarize(res["records"])}


# ------------------------------------------------------------------ retention of old tasks
def paire_fingerprints(d4: dict, split: str, templates: dict, n: int = 120,
                       seed: int = 0) -> np.ndarray:
    x = d4[f"paire_{split}_x"]
    rng = np.random.default_rng(C.SEED + seed + C.TASK_PAIRE)
    return np.stack([identity_fingerprint(x[rng.choice(x.shape[0], 8, replace=False)], templates)
                     for _ in range(n)])


def load_vote_artifacts() -> dict:
    out = {}
    if not os.path.exists(VOTES_PATH):
        return out
    with np.load(VOTES_PATH) as z:
        names = sorted({k.rsplit("_", 1)[0] for k in z.files})
        for n in names:
            out[n] = {k[len(n) + 1:]: z[k] for k in z.files if k.startswith(n + "_")}
    return out


def retention(net: Net, groups: dict, data: dict, artifacts: dict) -> dict:
    out = {}
    for task in C.TASKS:
        name = C.TASK_NAMES[task]
        if name not in groups:
            continue
        g = {int(l): np.asarray(v, dtype=np.int64) for l, v in groups[name].items()}
        xt, yt = probe_batch(data, task, "test", 1200, seed=23)
        ref = accuracy(vote_neuron_mean(net, g, xt), yt)
        row = {"identity_alone": round(ref, 4)}
        if name in artifacts:
            a = artifacts[name]
            weights = {(int(l), int(s)): float(w) for l, s, w in zip(a["layer"], a["slot"], a["weight"])}
            gated = {(int(l), int(s)) for l, s, m in zip(a["layer"], a["slot"], a["gated"]) if m}
            sg = {(int(l), int(s)): int(j) for l, s, j in zip(a["layer"], a["slot"], a["subgroup"])}
            got = evaluate_all(net, g, {}, xt, yt, weights, gated, sg, 5)
            kept = str(a["best_rule"])
            row["kept_rule"] = kept
            row["kept_rule_test"] = round(got[kept], 4)
        out[name] = row
    return out


def vote_neuron_mean(net: Net, group: dict, X: np.ndarray) -> np.ndarray:
    from .votes import vote_neuron_mean as v
    return v(net, group, X)


# ------------------------------------------------------------------ stage
def stage_growth_audit(cycles: int = 24) -> dict:
    """The four growth conditions, cycle by cycle, on the three known phase-2 groups.
    The weights are restored after the audit, so no measured result is disturbed."""
    from .votes import restore, snapshot
    data = corpus.load_datasets(DATA_PATH)
    net = Net()
    with open(GROUPS_PATH) as fh:
        groups = json.load(fh)
    out = {"cycles": cycles, "thresholds": {"stagnation": C.GROWTH_STAGNATION_EPS,
                                             "overload": C.GROWTH_OVERLOAD},
           "tasks": {}}
    for task in C.TASKS:
        name = C.TASK_NAMES[task]
        g = {int(l): np.asarray(v, dtype=np.int64) for l, v in groups[name].items()}
        snap = snapshot(net, g)
        x, y = data[f"{name}_train_x"], data[f"{name}_train_y"]
        t0 = time.perf_counter()
        res = train_instrumented(net, g, x, y, cycles)
        restore(net, snap)
        out["tasks"][name] = {"summary": summarize(res["records"]),
                              "scan": scan_thresholds(res["records"]),
                              "curve": res["curve"],
                              "seconds": round(time.perf_counter() - t0, 1)}
        print(name, json.dumps(out["tasks"][name]["summary"]["cycles_triggered"]),
              json.dumps(out["tasks"][name]["summary"]["stagnation_range"]),
              json.dumps(out["tasks"][name]["scan"]["stagnation"]), flush=True)
    write_report("growth_audit.json", out)
    return out


def stage_router_sweep() -> dict:
    """What the rejection threshold buys: false rejects on the true test against detection
    of the fourth task, at several percentiles of the validation distance."""
    data = corpus.load_datasets(DATA_PATH)
    d4 = load_paire_data()
    net = Net()
    with open(IDENT_PATH) as fh:
        memory = json.load(fh)["identities"]
    templates = identity_templates(net, memory)
    router = Router.load(ROUTER2_PATH)

    def dist(x):
        return np.linalg.norm(x[:, None, :] - router.centroids[None, :, :], axis=2).min(1)

    xv, _ = build_identity_fingerprints(data, "val", templates, per_task=120, seed=9)
    xte, _ = build_identity_fingerprints(data, "test", templates, per_task=120, seed=9)
    x4 = paire_fingerprints(d4, "train", templates, n=120)
    dv, dt, d4s = dist(xv), dist(xte), dist(x4)
    rows = []
    for pct in (99.5, 99.0, 95.0, 90.0, 80.0, 50.0):
        thr = float(np.percentile(dv, pct))
        rows.append({"percentile": pct, "threshold": round(thr, 4),
                     "false_reject_test": round(float((dt > thr).mean()), 4),
                     "fourth_task_rejected": round(float((d4s > thr).mean()), 4)})
    out = {"calibrated": {"percentile": C.ROUTER_REJECT_PERCENTILE,
                          "threshold": round(float(router.dist_threshold), 4),
                          "false_reject_test": round(float((dt > router.dist_threshold).mean()), 4),
                          "fourth_task_rejected": round(float((d4s > router.dist_threshold).mean()), 4)},
           "sweep": rows,
           "distances": {"val_median": round(float(np.median(dv)), 4),
                         "test_median": round(float(np.median(dt)), 4),
                         "fourth_min": round(float(d4s.min()), 4),
                         "fourth_median": round(float(np.median(d4s)), 4)}}
    write_report("router_fourth_sweep.json", out)
    print(json.dumps(out, indent=2))
    return out


def stage_fourth() -> dict:
    t0 = time.perf_counter()
    data = corpus.load_datasets(DATA_PATH)
    d4 = load_paire_data()
    net = Net()
    with open(IDENT_PATH) as fh:
        payload = json.load(fh)
    memory = payload["identities"]
    with open(GROUPS_PATH) as fh:
        groups = json.load(fh)
    artifacts = load_vote_artifacts()
    report = {"task": C.TASK_NAMES[C.TASK_PAIRE], "symbol": C.TASK_SYMBOL[C.TASK_PAIRE],
              "data": {"train": int(d4["paire_train_x"].shape[0]),
                       "val": int(d4["paire_val_x"].shape[0]),
                       "test": int(d4["paire_test_x"].shape[0])}}

    # 1. what the trained router says about a task it has never seen
    templates = identity_templates(net, memory)
    router = Router.load(ROUTER2_PATH)
    xr = paire_fingerprints(d4, "train", templates, n=120)
    _, p = router.forward(xr)
    dist = np.linalg.norm(xr[:, None, :] - router.centroids[None, :, :], axis=2).min(1)
    rejected = dist > router.dist_threshold
    vote = np.bincount(p.argmax(1), minlength=len(C.TASKS))
    report["router"] = {
        "n": int(xr.shape[0]),
        "distance_threshold": round(float(router.dist_threshold), 4),
        "distance_mean": round(float(dist.mean()), 4),
        "distance_min": round(float(dist.min()), 4),
        "rejected_fraction": round(float(rejected.mean()), 4),
        "mean_confidence": round(float(p.max(1).mean()), 4),
        "decisions": {C.TASK_NAMES[C.TASKS[i]]: int(vote[i]) for i in range(len(C.TASKS))},
        "verdict": "aucune identite ne correspond" if rejected.mean() > 0.5 else "identite proposee",
    }
    print("router", json.dumps(report["router"]), flush=True)

    # 2. retention of the three known tasks before the fourth one is trained
    report["retention_before"] = retention(net, groups, data, artifacts)
    print("retention_before", json.dumps(report["retention_before"]), flush=True)

    # 3. the full cycle for the new task: selection, training, identities
    comp = task_complexity(net, memory, C.TASK_PAIRE, d4)
    # no identity exists for this task, so there is no seed group: the whole group is built
    # from the score alone, with twice the base budget and more cycles than a known task
    budget = 2 * comp["budget"]
    built = build_group(net, memory, C.TASK_PAIRE, d4, budget)
    group = built["group"]
    xtr, ytr = d4["paire_train_x"], d4["paire_train_y"]
    xv, yv = probe_batch(d4, C.TASK_PAIRE, "val", 1200, seed=22)
    xt, yt = probe_batch(d4, C.TASK_PAIRE, "test", 1200, seed=23)
    res = train_instrumented(net, group, xtr, ytr, 60)
    ev = evaluate_group(net, group, xt, yt)
    acc_before_growth = ev["acc"]
    pred_hist = np.bincount(ev["p"].argmax(1), minlength=C.K_JOINT).tolist()
    report["new_task"] = {
        "budget": built["budget"], "cycles": 60,
        "identity_size_at_start": built["base_size"],
        "predicted_classes_on_test": {str(i): int(v) for i, v in enumerate(pred_hist) if v},
        "group_size": int(sum(len(v) for v in group.values())), "layers": len(group),
        "val_after": round(evaluate_group(net, group, xv, yv)["acc"], 4),
        "test_after": round(acc_before_growth, 4),
        "curve": res["curve"],
        "seconds": round(time.perf_counter() - t0, 1),
    }
    print("new_task", json.dumps({k: v for k, v in report["new_task"].items() if k != "curve"}), flush=True)

    # 4. growth conditions, measured during the phase-2 training that just ran
    scan = scan_thresholds(res["records"])
    report["growth_conditions"] = {"summary": summarize(res["records"]), "scan": scan,
                                   "thresholds": {"stagnation": C.GROWTH_STAGNATION_EPS,
                                                  "overload": C.GROWTH_OVERLOAD},
                                   "first_cycles": res["records"][:3],
                                   "last_cycles": res["records"][-3:]}
    print("growth", json.dumps(scan), flush=True)
    growth = trigger_growth(net, group, scan, xtr, ytr)
    report["growth"] = growth
    if growth.get("triggered"):
        report["new_task"]["test_after_growth"] = round(evaluate_group(net, group, xt, yt)["acc"], 4)
        report["growth"]["delta_test"] = round(
            report["new_task"]["test_after_growth"] - acc_before_growth, 4)
    print("growth_result", json.dumps({k: v for k, v in growth.items()
                                       if k not in ("curve_after", "conditions_after")}), flush=True)

    # 5. symbolic identity for the new task
    probe_x, probe_y = probe_batch(d4, C.TASK_PAIRE, "train", 64, seed=24)
    new_mem = net.assign_identities({C.TASK_PAIRE: (probe_x, probe_y)}, top_k=6, restrict=group)
    memory = net.merge_memory(memory, new_mem, "phase2_paire")
    report["identities"] = {
        "created": len(new_mem),
        "neurons": int(sum(len(r["neurons"]) for r in new_mem.values())),
        "total_identities": len(memory),
        "neurons_with_identity": int(sum(len(r["neurons"]) for r in memory.values())),
        "symbol": C.TASK_SYMBOL[C.TASK_PAIRE],
    }

    # 6. what the three known tasks become after the fourth one
    report["retention_after"] = retention(net, groups, data, artifacts)
    report["retention_delta"] = {
        name: round(report["retention_after"][name]["kept_rule_test"]
                    - report["retention_before"][name]["kept_rule_test"], 4)
        for name in report["retention_after"]
        if "kept_rule_test" in report["retention_after"][name]
        and "kept_rule_test" in report["retention_before"].get(name, {})}
    groups[C.TASK_NAMES[C.TASK_PAIRE]] = {str(l): [int(s) for s in v] for l, v in group.items()}
    with open(GROUPS_PATH, "w") as fh:
        json.dump(groups, fh)
    payload["identities"] = memory
    with open(IDENT_PATH, "w") as fh:
        json.dump(payload, fh, indent=2)
    net.save()
    report["neurons_created_total"] = int(net.meta["created_neurons"])
    report["live_neurons"] = int(net.active.sum())
    report["seconds"] = round(time.perf_counter() - t0, 1)
    write_report("fourth_task.json", report)
    print(json.dumps({k: v for k, v in report.items()
                      if k not in ("growth_conditions", "growth", "new_task")}, indent=2))
    return report
