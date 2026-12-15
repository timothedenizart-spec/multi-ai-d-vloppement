"""Second pass: who votes in the second phase.

The first pass measured a dilution: the wide five-criterion group predicts worse than the
identity selection alone (compte 0.5092 against 0.7158). The neurons, the budget and the
training stay the same here. Only the aggregation of the votes changes:

  a. agreement   : the weight of an added neuron is its measured agreement with the identity vote
  b. gate        : an added neuron votes only if the validation of the group improves
  c. subgroup    : neurons vote inside their subgroup, one representative votes globally

Every rule is measured on validation (selection) and on the same test sample (report).
"""
import json
import os
import time

import numpy as np

from . import config as C
from . import corpus
from .network import Net, softmax
from .selection import (build_group, first_selection, probe_batch, task_complexity,
                        train_group)
from .stages import DATA_PATH, _mem_kb, write_report

IDENT_PATH = os.path.join(C.STATE, "identities.json")
GROUPS_PATH = os.path.join(C.STATE, "groups.json")
VOTES_PATH = os.path.join(C.STATE, "votes.npz")
ROWS = ("reps", "outw", "hist", "lrscale")
BLOCK = 256


# ------------------------------------------------------------------ state protection
def snapshot(net: Net, group: dict) -> dict:
    out = {}
    for l in group:
        idx = np.asarray(group[l], dtype=np.int64)
        if idx.size == 0:
            continue
        out[l] = {k: np.array(getattr(net, k)[l][idx], copy=True) for k in ROWS}
        out[l]["idx"] = idx
    return out


def restore(net: Net, snap: dict) -> None:
    for l, d in snap.items():
        for k in ROWS:
            getattr(net, k)[l][d["idx"]] = d[k]


# ------------------------------------------------------------------ one pass over a group
def blocks(net: Net, group: dict, X: np.ndarray, block: int = BLOCK):
    """Yield (layer, slots, activation, output weights, per-neuron logits) per block."""
    for l in sorted(group):
        idx = np.asarray(group[l], dtype=np.int64)
        if idx.size == 0:
            continue
        for start in range(0, idx.size, block):
            sub = idx[start:start + block]
            z = X @ net.reps[l][sub].T
            a = np.maximum(z, 0.0)
            O = net.outw[l][sub]
            lgt = a[:, :, None] * O[None, :, :]
            yield l, sub, a, O, lgt


def vote_neuron_mean(net: Net, group: dict, X: np.ndarray) -> np.ndarray:
    """Prediction = mean over the participating neurons (one neuron, one vote)."""
    total = np.zeros((X.shape[0], C.K_JOINT), dtype=np.float64)
    count = 0
    for _, sub, _, _, lgt in blocks(net, group, X):
        total += lgt.sum(1)
        count += sub.size
    return (total / max(1, count)).astype(np.float32)


def vote_layer_mean(net: Net, group: dict, X: np.ndarray) -> np.ndarray:
    """The first-pass rule: each layer sums its neurons, the layers are averaged."""
    per_layer = {}
    for l, sub, _, _, lgt in blocks(net, group, X):
        per_layer[l] = (per_layer.get(l, 0.0), sub.size)
        per_layer[l] = (per_layer[l][0] + lgt.sum(1), per_layer[l][1])
    total = np.zeros((X.shape[0], C.K_JOINT), dtype=np.float64)
    n = 0
    for l, (s, c) in per_layer.items():
        total += s / max(1, c)
        n += 1
    return (total / max(1, n)).astype(np.float32)


def accuracy(logits: np.ndarray, y: np.ndarray) -> float:
    return float((logits.argmax(1) == y).mean())


def _entries(group: dict) -> list:
    out = []
    for l in sorted(group):
        for slot in np.asarray(group[l], dtype=np.int64):
            out.append((int(l), int(slot)))
    return out


def subset_sum(net: Net, entries: list, X: np.ndarray) -> np.ndarray:
    """Sum of the logits of a set of neurons, layer by layer."""
    out = np.zeros((X.shape[0], C.K_JOINT), dtype=np.float64)
    by_layer = {}
    for l, slot in entries:
        by_layer.setdefault(l, []).append(slot)
    for l, slots in by_layer.items():
        sub = np.asarray(sorted(slots), dtype=np.int64)
        z = X @ net.reps[l][sub].T
        a = np.maximum(z, 0.0)
        out += (a[:, :, None] * net.outw[l][sub][None, :, :]).sum(1)
    return out


# ------------------------------------------------------------------ a. agreement weights
def agreement(net: Net, added: dict, X: np.ndarray, y: np.ndarray,
              base_vote: np.ndarray) -> tuple:
    """For every added neuron: its own accuracy and its cosine agreement with the identity vote."""
    keys, accs, cos = [], [], []
    base_norm = float(np.linalg.norm(base_vote)) + 1e-12
    for l, sub, a, O, lgt in blocks(net, added, X):
        pred = lgt.argmax(2)                       # (b, nb)
        accs.append((pred == y[:, None]).mean(0))
        T = base_vote @ O.T                        # (b, nb)
        num = (a * T).sum(0)
        # <a_j (x) O_j, base_vote> / (||a_j|| ||O_j|| ||base_vote||): a real cosine in [-1, 1]
        den = np.linalg.norm(a, axis=0) * np.linalg.norm(O, axis=1) * base_norm + 1e-12
        cos.append(num / den)
        keys.extend((l, int(s)) for s in sub)
    return keys, np.concatenate(accs), np.concatenate(cos)


# ------------------------------------------------------------------ b. validation gate
def gate_prefix(net: Net, base: dict, order: list, X: np.ndarray, y: np.ndarray,
                step: int = 250) -> dict:
    """Add the ranked neurons in blocks; keep the prefix that maximises validation accuracy."""
    base_logits = subset_sum(net, _entries(base), X)
    base_count = sum(len(v) for v in base.values())
    running = base_logits.copy()
    count = base_count
    curve = [(0, accuracy(base_logits / max(1, base_count), y))]
    for start in range(0, len(order), step):
        chunk = order[start:start + step]
        running += subset_sum(net, chunk, X)
        count += len(chunk)
        curve.append((count - base_count, accuracy(running / count, y)))
    best_n, best_acc = curve[0]
    for n, acc in curve[1:]:
        if acc > best_acc + 1e-9:
            best_n, best_acc = n, acc
    # best_n counts the added neurons that vote; the identity neurons always vote
    return {"curve": curve, "n_voting": int(best_n), "n_identity": int(base_count),
            "val_acc_of_gate": float(best_acc), "admitted": set(order[:best_n])}


# ------------------------------------------------------------------ c. subgroups
def subgroups(net: Net, added: dict, k: int = 4, iters: int = 12, seed: int = 0) -> dict:
    """Functional families: k-means on the output profiles of the added neurons."""
    keys, rows = [], []
    for l in sorted(added):
        idx = np.asarray(added[l], dtype=np.int64)
        if idx.size == 0:
            continue
        O = np.asarray(net.outw[l][idx], dtype=np.float32)
        O = O / (np.linalg.norm(O, axis=1, keepdims=True) + 1e-9)
        rows.append(O)
        keys.extend((l, int(s)) for s in idx)
    O = np.concatenate(rows)
    rng = np.random.default_rng(C.SEED + seed)
    pick = rng.choice(O.shape[0], size=k, replace=False)
    cent = O[pick].copy()
    assign = np.zeros(O.shape[0], dtype=np.int64)
    for _ in range(iters):
        d = ((O[:, None, :] - cent[None, :, :]) ** 2).sum(-1)
        assign = d.argmin(1)
        for j in range(k):
            sel = assign == j
            if sel.any():
                cent[j] = O[sel].mean(0)
    sizes = [int((assign == j).sum()) for j in range(k)]
    return {key: int(assign[i]) for i, key in enumerate(keys)}, sizes


# ------------------------------------------------------------------ all votes on one split
def evaluate_all(net: Net, group: dict, base: dict, X: np.ndarray, y: np.ndarray,
                 weights: dict, gated: set, subgroup: dict, nsg: int) -> dict:
    """One pass over the group, every vote computed from the same logits."""
    tot = np.zeros((X.shape[0], C.K_JOINT), dtype=np.float64)
    tot_w = np.zeros_like(tot)
    tot_g = np.zeros_like(tot)
    per_layer = {}
    sg_sum = np.zeros((nsg, X.shape[0], C.K_JOINT), dtype=np.float64)
    sg_cnt = np.zeros(nsg, dtype=np.int64)
    cnt = cnt_w = cnt_g = 0
    wsum = 0.0
    for l, sub, a, O, lgt in blocks(net, group, X):
        tot += lgt.sum(1)
        cnt += sub.size
        per_layer[l] = per_layer.get(l, np.zeros((X.shape[0], C.K_JOINT))) + lgt.sum(1)
        w = np.array([weights.get((l, int(s)), 0.0) for s in sub])
        tot_w += (lgt * w[None, :, None]).sum(1)
        wsum += float(w.sum())
        g = np.array([(l, int(s)) in gated for s in sub])
        if g.any():
            tot_g += lgt[:, g].sum(1)
            cnt_g += int(g.sum())
        for j in range(nsg):
            mv = np.array([subgroup.get((l, int(s)), -1) == j for s in sub])
            if mv.any():
                sg_sum[j] += lgt[:, mv].sum(1)
                sg_cnt[j] += int(mv.sum())
    out = {"wide_neuron_mean": accuracy(tot / max(1, cnt), y),
           "n_neurons": int(cnt)}
    layer_total = np.zeros((X.shape[0], C.K_JOINT), dtype=np.float64)
    n_layers = 0
    for l, s in per_layer.items():
        layer_total += s / max(1, len(group[l]))
        n_layers += 1
    out["wide_layer_mean"] = accuracy(layer_total / max(1, n_layers), y)
    out["agreement"] = accuracy(tot_w / max(1e-9, wsum), y) if wsum > 0 else 0.0
    out["agreement_weight_sum"] = round(float(wsum), 1)
    out["gate"] = accuracy(tot_g / max(1, cnt_g), y) if cnt_g else 0.0
    out["gate_voting"] = int(cnt_g)
    rep = []
    for j in range(nsg):
        if sg_cnt[j]:
            rep.append(sg_sum[j] / sg_cnt[j])
    out["subgroup"] = accuracy(np.mean(rep, axis=0), y) if rep else 0.0
    out["subgroup_voting"] = int(sum(1 for v in subgroup.values() if v >= 0))
    return out


# ------------------------------------------------------------------ stage
def load_memory() -> dict:
    with open(IDENT_PATH) as fh:
        return json.load(fh)


def stage_votes(only: int | None = None) -> dict:
    """Measure the three corrections on the three tasks; keep the best per task on validation.

    One task per call keeps every run under the time ceiling; results are merged."""
    data = corpus.load_datasets(DATA_PATH)
    net = Net()
    payload = load_memory()
    memory = payload["identities"]
    groups = {}
    if os.path.exists(GROUPS_PATH):
        with open(GROUPS_PATH) as fh:
            groups = json.load(fh)
    previous = {}
    prev_path = os.path.join(C.REPORTS, "vote_variants.json")
    if os.path.exists(prev_path):
        with open(prev_path) as fh:
            previous = json.load(fh)
    report = {"tasks": dict(previous.get("tasks", {})), "protocol": {}, "retention": {}}
    artifacts = {}
    if os.path.exists(VOTES_PATH):
        with np.load(VOTES_PATH) as z:
            names = sorted({k.rsplit("_", 1)[0] for k in z.files})
            for n in names:
                artifacts[n] = {k[len(n) + 1:]: z[k] for k in z.files if k.startswith(n + "_")}
    t_all = time.perf_counter()
    for task in ([only] if only is not None else C.TASKS):
        name = C.TASK_NAMES[task]
        t0 = time.perf_counter()
        xv, yv = probe_batch(data, task, "val", 800, seed=22)
        xt, yt = probe_batch(data, task, "test", 1200, seed=23)
        comp = task_complexity(net, memory, task, data)
        built = build_group(net, memory, task, data, comp["budget"])
        group = built["group"]
        # the identity group is selected on a training probe: no test example touches selection
        xprobe, _ = probe_batch(data, task, "train", 48, seed=0)
        base = first_selection(net, memory, task, xprobe)
        snap = snapshot(net, group)
        # reference 1: identity selection alone, untrained
        base_logits = vote_neuron_mean(net, base, xt)
        ref_untrained = accuracy(base_logits, yt)
        # reference 2: identity selection alone, trained for the same number of cycles
        g0 = {l: np.asarray(v, dtype=np.int64).copy() for l, v in base.items()}
        train_group(net, g0, data, task, C.PHASE2_CYCLES, evolve=False)
        ref_trained = accuracy(vote_neuron_mean(net, g0, xt), yt)
        restore(net, snap)
        # the wide group is trained once, and kept: all three rules vote on these weights
        train_group(net, group, data, task, C.PHASE2_CYCLES)
        base_vote_val = vote_neuron_mean(net, base, xv)
        base_set = {(l, int(s)) for l, v in base.items() for s in v}
        added = {l: np.array([int(s) for s in v if (int(l), int(s)) not in base_set],
                             dtype=np.int64) for l, v in group.items()}
        added = {l: v for l, v in added.items() if v.size}
        keys, solo, cos = agreement(net, added, xv, yv, base_vote_val)
        # the identity neurons keep weight 1: the added neurons are weighted by their agreement
        # with the identity vote, which is exactly the defect we are correcting
        weights = {key: 1.0 for key in base_set}
        weights.update({key: float(max(0.0, c)) for key, c in zip(keys, cos)})
        order = [keys[i] for i in np.argsort(-solo)]
        gate = gate_prefix(net, base, order, xv, yv)
        sgmap, sg_sizes = subgroups(net, added, k=4)
        # identity neurons form subgroup 0 (always voting), added families start at 1
        all_sg = {(l, int(s)): 0 for l, v in base.items() for s in v}
        all_sg.update({key: j + 1 for key, j in sgmap.items()})
        all_gated = set(gate["admitted"]) | base_set
        val = evaluate_all(net, group, base, xv, yv, weights, all_gated, all_sg, 5)
        test = evaluate_all(net, group, base, xt, yt, weights, all_gated, all_sg, 5)
        rules = ("wide_layer_mean", "wide_neuron_mean", "agreement", "gate", "subgroup")
        # choose on validation, never on test
        best = max(rules, key=lambda r: (val[r], -rules.index(r)))
        report["tasks"][name] = {
            "budget": built["budget"], "group_size": built["group_size"],
            "identity_size": built["base_size"], "layers": len(group),
            "ref_identity_untrained": round(ref_untrained, 4),
            "ref_identity_trained": round(ref_trained, 4),
            "val": {r: round(val[r], 4) for r in rules},
            "test": {r: round(test[r], 4) for r in rules},
            "delta_test_vs_identity_trained": {r: round(test[r] - ref_trained, 4) for r in rules},
            "delta_test_vs_wide_layer_mean": {r: round(test[r] - test["wide_layer_mean"], 4)
                                              for r in rules},
            "agreement": {"mean_weight": round(float(np.mean(cos)), 4),
                          "negative_fraction": round(float((cos <= 0).mean()), 4),
                          "voting": int(sum(1 for c in cos if c > 0)) + len(base_set)}, 
            "gate": {"n_voting": gate["n_voting"], "n_added": len(keys),
                     "fraction_voting": round(gate["n_voting"] / max(1, len(keys)), 4),
                     "val_acc_at_gate": round(gate["val_acc_of_gate"], 4),
                     "curve": [[int(n), round(a, 4)] for n, a in gate["curve"]]},
            "subgroups": {"sizes": sg_sizes, "n_representatives": 5},
            "best_on_validation": best,
            "seconds": round(time.perf_counter() - t0, 1),
        }
        print(name, json.dumps({k: report["tasks"][name][k] for k in
                                ("ref_identity_untrained", "ref_identity_trained", "val", "test",
                                 "best_on_validation")}), flush=True)
        groups[name] = {str(l): [int(s) for s in v] for l, v in group.items()}
        keys_all = sorted(weights)
        artifacts[name] = {
            "layer": np.array([k[0] for k in keys_all], dtype=np.int32),
            "slot": np.array([k[1] for k in keys_all], dtype=np.int32),
            "weight": np.array([weights[k] for k in keys_all], dtype=np.float32),
            "gated": np.array([k in all_gated for k in keys_all], dtype=bool),
            "subgroup": np.array([all_sg.get(k, -1) for k in keys_all], dtype=np.int8),
            "best_rule": np.asarray(best),
        }
        # identities updated on the trained group (spec section 12)
        probe_x, probe_y = probe_batch(data, task, "train", 64, seed=24)
        new_mem = net.assign_identities({task: (probe_x, probe_y)}, top_k=6, restrict=group)
        memory = net.merge_memory(memory, new_mem, f"votes_{name}")
    # retention: every measured task re-measured after all the selective phases run so far
    for task in C.TASKS:
        name = C.TASK_NAMES[task]
        if name not in report["tasks"] or name not in groups:
            continue
        g = {int(l): np.asarray(v, dtype=np.int64) for l, v in groups[name].items()}
        xt, yt = probe_batch(data, task, "test", 1200, seed=23)
        weights = {(int(l), int(s)): float(w) for l, s, w in zip(
            artifacts[name]["layer"], artifacts[name]["slot"], artifacts[name]["weight"])}
        gated = {(int(l), int(s)) for l, s, m in zip(
            artifacts[name]["layer"], artifacts[name]["slot"], artifacts[name]["gated"]) if m}
        sg = {(int(l), int(s)): int(j) for l, s, j in zip(
            artifacts[name]["layer"], artifacts[name]["slot"], artifacts[name]["subgroup"])}
        got = evaluate_all(net, g, {}, xt, yt, weights, gated, sg, 5)
        best = str(artifacts[name]["best_rule"])
        report["retention"][name] = {
            "identity_untrained": report["tasks"][name]["ref_identity_untrained"],
            "wide_first_pass_rule": round(got["wide_layer_mean"], 4),
            "best_rule": best,
            "best_rule_test": round(got[best], 4),
            "delta_vs_identity_untrained": round(got[best] - report["tasks"][name]["ref_identity_untrained"], 4),
            "delta_vs_wide_first_pass_rule": round(got[best] - got["wide_layer_mean"], 4),
        }
    np.savez_compressed(VOTES_PATH, **{f"{k}_{n}": v for k, d in artifacts.items()
                                       for n, v in d.items()})
    payload["identities"] = memory
    with open(IDENT_PATH, "w") as fh:
        json.dump(payload, fh, indent=2)
    with open(GROUPS_PATH, "w") as fh:
        json.dump(groups, fh)
    net.save()
    report["identities_total"] = len(memory)
    report["neurons_with_identity"] = int(sum(len(r["neurons"]) for r in memory.values()))
    report["neurons_created_total"] = int(net.meta["created_neurons"])
    report["vmhwm_kb"] = _mem_kb("VmHWM:")
    report["seconds"] = round(time.perf_counter() - t_all, 1)
    report["protocol"] = {
        "same_neurons_all_rules": True,
        "same_budget": {n: v["budget"] for n, v in report["tasks"].items()},
        "same_training_cycles": C.PHASE2_CYCLES,
        "selected_on": "validation, never on test",
        "test_sample": "1200 examples per task, seed 23",
        "tasks_done": sorted(report["tasks"]),
    }
    write_report("vote_variants.json", report)
    print(json.dumps({"retention": report["retention"], "seconds": report["seconds"]}, indent=2))
    return report
