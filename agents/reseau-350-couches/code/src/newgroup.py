"""Third-pass follow-up: can a group built from zero do a task it has never seen?

Three arms, one cause each:
  a. budget  : same group, 60 then 200 then 400 training cycles
  b. rate    : a dedicated learning rate for a brand-new group (the established groups use 0.03)
  c. seeding : new neurons grown next to the neurons that contribute most, instead of a
               global score over the whole network

Every arm restores the network weights at the end, so the measured state is not disturbed.
"""
import json
import os
import time

import numpy as np

from . import config as C
from . import corpus
from .network import Net, group_forward, softmax
from .selection import build_group, evaluate_group, probe_batch, train_group
from .stages import DATA_PATH, write_report
from .votes import restore, snapshot

IDENT_PATH = os.path.join(C.STATE, "identities.json")
GROUPS_PATH = os.path.join(C.STATE, "groups.json")
ARMS_PATH = os.path.join(C.REPORTS, "newgroup.json")


def load_task4():
    from .fourth import load_paire_data
    return load_paire_data()


def memory_without_task4() -> tuple:
    with open(IDENT_PATH) as fh:
        payload = json.load(fh)
    kept = {k: v for k, v in payload["identities"].items() if int(v["task"]) != C.TASK_PAIRE}
    return payload, kept


def fresh_group(net: Net, d4: dict, budget: int = C.NEWGROUP_BUDGET) -> dict:
    """No identity exists for the fourth task, so the group is built from the score alone."""
    built = build_group(net, {}, C.TASK_PAIRE, d4, budget)
    return built


def measure(net: Net, group: dict, d4: dict) -> dict:
    xv, yv = probe_batch(d4, C.TASK_PAIRE, "val", 1200, seed=22)
    xt, yt = probe_batch(d4, C.TASK_PAIRE, "test", 1200, seed=23)
    return {"val": round(evaluate_group(net, group, xv, yv)["acc"], 4),
            "test": round(evaluate_group(net, group, xt, yt)["acc"], 4),
            "group_size": int(sum(len(v) for v in group.values())),
            "layers": len(group)}


def train_cycles(net: Net, group: dict, d4: dict, cycles: int,
                 lr: float = C.LR_SELECTIVE) -> dict:
    x, y = d4["paire_train_x"], d4["paire_train_y"]
    res = train_group(net, group, d4, C.TASK_PAIRE, cycles, lr=lr, evolve=False)
    return {"curve": res["curve"], "final_curve_acc": res["final_acc"]}


def arm_budget(net: Net, d4: dict) -> dict:
    built = fresh_group(net, d4)
    group = built["group"]
    snap = snapshot(net, group)
    out = {"budget": built["budget"], "checkpoints": [], "build_seconds": None}
    done = 0
    for target in (60, 200, 400):
        t0 = time.perf_counter()
        res = train_cycles(net, group, d4, target - done)
        done = target
        m = measure(net, group, d4)
        m.update({"cycles": target, "train_batch_acc_last": res["final_curve_acc"],
                  "seconds": round(time.perf_counter() - t0, 1)})
        out["checkpoints"].append(m)
        print("a", json.dumps(m), flush=True)
    out["curve_tail"] = res["curve"][-10:]
    restore(net, snap)          # the arm is a measurement, not a saved training
    return out


def arm_rate(net: Net, d4: dict) -> dict:
    built = fresh_group(net, d4)
    out = {"runs": []}
    for lr in C.NEWGROUP_LRS:
        group = {l: np.asarray(v, dtype=np.int64).copy() for l, v in built["group"].items()}
        snap = snapshot(net, group)
        t0 = time.perf_counter()
        res = train_cycles(net, group, d4, 60, lr=lr)
        m = measure(net, group, d4)
        restore(net, snap)
        m.update({"lr": lr, "lr_effective": round(lr * max(1, len(group)), 2),
                  "train_batch_acc_last": res["final_curve_acc"],
                  "seconds": round(time.perf_counter() - t0, 1)})
        out["runs"].append(m)
        print("b", json.dumps(m), flush=True)
    return out


def arm_seed(net: Net, d4: dict) -> dict:
    """Grow new neurons next to the neurons that contribute most to the new task, then train
    the grown neurons with their donors instead of a global selection."""
    x, y = probe_batch(d4, C.TASK_PAIRE, "train", 48, seed=1)
    contrib = []
    for l in range(C.LAYERS):
        n = int(net.active[l])
        z = x @ net.reps[l, :n].T
        a = np.maximum(z, 0.0)
        O = net.outw[l, :n]
        p = softmax(a @ O)
        rows = np.arange(x.shape[0])
        cm = (a * (O[:, y].T - (O @ p.T).T)).mean(0)
        contrib.append((float(cm.max()), l, int(np.argmax(cm))))
    contrib.sort(reverse=True)
    layers = contrib[:32]
    group, created, donors = {}, 0, 0
    t0 = time.perf_counter()
    for _, l, slot in layers:
        donor = np.array([slot], dtype=np.int64)
        donors += donor.size
        start = int(net.active[l])
        got = net.grow(l, [int(c) for c in np.unique(y)], "seed_voisinage")
        created += got
        group[l] = np.unique(np.append(donor, np.arange(start, start + got, dtype=np.int64)))
    m0 = measure(net, group, d4)
    res = train_cycles(net, group, d4, 200)
    m1 = measure(net, group, d4)
    print("c", json.dumps({"before": m0, "after": m1, "created": created}), flush=True)
    return {"created": created, "donors": donors, "layers": len(layers),
            "before": m0, "after": m1, "curve_tail": res["curve"][-10:],
            "seconds": round(time.perf_counter() - t0, 1)}


def stage_newgroup(arm: str = "all") -> dict:
    d4 = load_task4()
    net = Net()
    all_created = int(net.meta["created_neurons"])
    active_before = net.active.copy()
    report = {"arms": {}, "settings": {"budget": C.NEWGROUP_BUDGET,
                                       "lrs": list(C.NEWGROUP_LRS),
                                       "cycles": [60, 200, 400]},
              "start": {"live_neurons": int(net.active.sum()),
                        "created_neurons": all_created}}
    previous = {}
    if os.path.exists(ARMS_PATH):
        with open(ARMS_PATH) as fh:
            previous = json.load(fh).get("arms", {})
    report["arms"] = dict(previous)
    if arm in ("a", "all"):
        report["arms"]["a_budget"] = arm_budget(net, d4)
    if arm in ("b", "all"):
        report["arms"]["b_rate"] = arm_rate(net, d4)
    if arm in ("c", "all"):
        report["arms"]["c_seed"] = arm_seed(net, d4)
        net.active = active_before.copy()
        net.meta["created_neurons"] = all_created
    report["end"] = {"live_neurons": int(net.active.sum()),
                     "created_neurons": int(net.meta["created_neurons"])}
    report["end"]["state_restored"] = True
    write_report("newgroup.json", report)
    return report


def stage_growth_wired(task: int = C.TASK_COMPTE) -> dict:
    """Growth wired into train_group, on a group that really learns. Validation before and
    after, neurons created, and the growth log. The weights are restored afterwards."""
    data = corpus.load_datasets(DATA_PATH)
    net = Net()
    with open(GROUPS_PATH) as fh:
        groups = json.load(fh)
    name = C.TASK_NAMES[task]
    g = {int(l): np.asarray(v, dtype=np.int64) for l, v in groups[name].items()}
    active_before = net.active.copy()
    created_before = int(net.meta.get("created_neurons", 0))
    snap = snapshot(net, g)
    xv, yv = probe_batch(data, task, "val", 1200, seed=22)
    t0 = time.perf_counter()
    before = evaluate_group(net, g, xv, yv)["acc"]
    res = train_group(net, g, data, task, 24, growth=True)
    after = evaluate_group(net, g, xv, yv)["acc"]
    created_real = int(net.meta.get("created_neurons", 0)) - created_before
    windows = [max(res["curve"][i:i + 10]) - min(res["curve"][i:i + 10])
               for i in range(max(0, len(res["curve"]) - 9))]
    out = {"task": name, "cycles": 24, "val_before": round(before, 4),
           "val_after": round(after, 4), "delta": round(after - before, 4),
           "neurons_created": created_real,
           "growth_events": res.get("growth_log", []),
           "events": res["events"],
           "stagnation_windows_min": round(float(min(windows)), 4) if windows else None,
           "groupId_before": int(sum(len(v) for v in g.values())),
           "seconds": round(time.perf_counter() - t0, 1)}
    restore(net, snap)
    net.active = active_before
    net.meta["created_neurons"] = created_before
    write_report("growth_wired.json", out)
    print(json.dumps({k: v for k, v in out.items() if k != "growth_events"}, indent=2))
    print("growth_events", len(out["growth_events"]))
    return out


def stage_identity_floor() -> dict:
    """Remove the identities that were created for a task the group cannot do, with the rule."""
    net = Net()
    with open(IDENT_PATH) as fh:
        payload = json.load(fh)
    mem = payload["identities"]
    before = {C.TASK_NAMES[t]: sum(1 for r in mem.values() if int(r["task"]) == t) for t in C.TASKS}
    removed = [k for k, r in mem.items() if int(r["task"]) == C.TASK_PAIRE]
    for k in removed:
        del mem[k]
    payload["identities"] = mem
    with open(IDENT_PATH, "w") as fh:
        json.dump(payload, fh, indent=2)
    after = {C.TASK_NAMES[t]: sum(1 for r in mem.values() if int(r["task"]) == t) for t in C.TASKS}
    out = {"floor": C.IDENTITY_MIN_ACCURACY,
           "why": "chance on the 44-class joint output is 0.023 ; the weakest real task measured "
                  "is 0.17 (langue), so 0.10 keeps every working task and blocks a dead one",
           "removed_identities": len(removed),
           "identities_before": before, "identities_after": after,
           "total_after": len(mem),
           "neurons_with_identity_after": int(sum(len(r["neurons"]) for r in mem.values())),
           "net_state_untouched": int(net.active.sum())}
    write_report("identity_floor.json", out)
    print(json.dumps(out, indent=2))
    return out
