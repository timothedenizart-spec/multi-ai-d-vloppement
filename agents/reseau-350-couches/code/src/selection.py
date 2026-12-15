"""Selection: first selection (identity + 25 % neighbours) and the second selective phase
(five-criterion score, training group, evolutionary add/remove, exploration, budget).

Spec sections 10 and 11.
"""
import numpy as np

from . import config as C
from .network import Net, group_cycle, group_forward, softmax


def probe_batch(data, task: int, split: str = "train", n: int = 64, seed: int = 0):
    name = C.TASK_NAMES[task]
    x = data[f"{name}_{split}_x"]
    y = data[f"{name}_{split}_y"]
    rng = np.random.default_rng(C.SEED + seed + task)
    idx = rng.choice(x.shape[0], size=min(n, x.shape[0]), replace=False)
    return x[idx], y[idx]


def identity_neurons(memory: dict, task: int) -> list:
    out = []
    for ident, rec in memory.items():
        if rec["task"] == task:
            out.extend(tuple(p) for p in rec["neurons"])
    return sorted(set(out))


def _min_distance(net: Net, assigned: list) -> dict:
    """For every neuron, distance to the closest assigned neuron of its own layer."""
    by_layer = {}
    for l, slot in assigned:
        by_layer.setdefault(l, []).append(slot)
    dist = {}
    for l in range(C.LAYERS):
        n = int(net.active[l])
        if l in by_layer:
            ref = net.pos[l][np.asarray(by_layer[l])]
            d = np.sqrt(((net.pos[l, :n][:, None, :] - ref[None, :, :]) ** 2).sum(-1)).min(1)
        else:
            d = np.full(n, 10.0, dtype=np.float32)
        dist[l] = d
    return dist


def first_selection(net: Net, memory: dict, task: int, probe_x: np.ndarray) -> dict:
    """Assigned neurons (identity) + 25 % of the neighbourhood, others stay inactive."""
    assigned = identity_neurons(memory, task)
    if not assigned:
        return {}
    dist = _min_distance(net, assigned)
    xbar = probe_x.mean(0)
    cand = []
    assigned_set = set(assigned)
    for l in range(C.LAYERS):
        n = int(net.active[l])
        d = dist[l]
        compat = np.abs(net.reps[l, :n] @ xbar)
        for slot in range(n):
            if (l, slot) in assigned_set:
                continue
            cand.append((float(d[slot]), -float(compat[slot]), l, slot))
    cand.sort()
    k = int(round(C.NEIGHBOR_FRACTION * len(assigned)))
    neighbours = [(l, slot) for _, _, l, slot in cand[:k]]
    group = {}
    for l, slot in assigned + neighbours:
        group.setdefault(l, []).append(slot)
    return {l: np.array(sorted(set(v)), dtype=np.int64) for l, v in group.items()}


def _standardize(v: np.ndarray) -> np.ndarray:
    med = np.median(v)
    iqr = np.percentile(v, 75) - np.percentile(v, 25) + 1e-9
    return (v - med) / iqr


def score_candidates(net: Net, probe_x: np.ndarray, probe_y: np.ndarray,
                     dist: dict, exclude: set) -> dict:
    """Five criteria per neuron: functional relevance, success history, neuronal proximity,
    learning potential, uncertainty. Returns arrays keyed by criterion."""
    rel, hist, prox, pot, unc = [], [], [], [], []
    keys = []
    for l in range(C.LAYERS):
        n = int(net.active[l])
        W = net.reps[l, :n]
        z = probe_x @ W.T
        a = np.maximum(z, 0.0)
        O = net.outw[l, :n]
        p = softmax(a @ O + net.outb[l])
        rows = np.arange(probe_x.shape[0])
        dl = p.copy()
        dl[rows, probe_y] -= 1.0
        dl /= probe_x.shape[0]
        dz = (dl @ O.T) * (z > 0)
        g = dz.T @ probe_x
        gnorm = np.linalg.norm(g, axis=1)
        wnorm = np.linalg.norm(W, axis=1) + 1e-6
        po = softmax(O * 4.0)
        ent = -(po * np.log(po + 1e-9)).sum(1) / np.log(C.K_JOINT)
        rel.append(np.abs(a).mean(0))
        hist.append(net.hist[l, :n, 0])
        prox.append(-dist[l])
        pot.append(gnorm / wnorm)
        unc.append(ent)
        keys.append((l, n))
    rel = np.concatenate(rel)
    hist = np.concatenate(hist)
    prox = np.concatenate(prox)
    pot = np.concatenate(pot)
    unc = np.concatenate(unc)
    flat = []
    for l, n in keys:
        for slot in range(n):
            if (l, slot) not in exclude:
                flat.append((l, slot))
    mask = np.ones(rel.size, dtype=bool)
    drop = np.zeros(rel.size, dtype=bool)
    off = 0
    for l, n in keys:
        for slot in range(n):
            if (l, slot) in exclude:
                drop[off + slot] = True
        off += n
    mask = ~drop
    crit = {"relevant": rel[mask], "history": hist[mask], "proximity": prox[mask],
            "potential": pot[mask], "uncertainty": unc[mask]}
    score = np.zeros(crit["relevant"].size, dtype=np.float64)
    for name, w in C.SCORE_WEIGHTS.items():
        score += w * _standardize(crit[name])
    return {"score": score, "criteria": crit, "keys": flat}


def build_group(net: Net, memory: dict, task: int, data: dict, budget: int,
                exploration_share: float = C.EXPLORATION_SHARE, seed: int = 0) -> dict:
    """Training group = identity neurons + 25 % neighbours + new neurons + retained existing."""
    probe_x, probe_y = probe_batch(data, task, "train", 48, seed)
    base = first_selection(net, memory, task, probe_x)
    assigned = identity_neurons(memory, task)
    dist = _min_distance(net, assigned)
    exclude = {(l, int(s)) for l, idx in base.items() for s in idx}
    scored = score_candidates(net, probe_x, probe_y, dist, exclude)
    order = np.argsort(-scored["score"])
    n_explore = int(round(exploration_share * budget))
    n_exploit = budget - n_explore
    chosen = [scored["keys"][i] for i in order[:n_exploit]]
    # exploration: low-experience neurons, sampled at random, never the top scored ones
    exp = np.concatenate([net.hist[l, :int(net.active[l]), 2] for l in range(C.LAYERS)])
    med = float(np.median(exp))
    rng = np.random.default_rng(C.SEED + 77 + task + seed)
    low = [i for i, (l, slot) in enumerate(scored["keys"])
           if net.hist[l, slot, 2] < med and i not in set(order[:n_exploit].tolist())]
    if low:
        pick = rng.choice(np.asarray(low), size=min(n_explore, len(low)), replace=False)
        chosen += [scored["keys"][i] for i in pick]
    group = {l: list(idx) for l, idx in base.items()}
    for l, slot in chosen:
        group.setdefault(l, []).append(slot)
    group = {l: np.array(sorted(set(v)), dtype=np.int64) for l, v in group.items()}
    return {"group": group, "base_size": int(sum(len(v) for v in base.values())),
            "group_size": int(sum(len(v) for v in group.values())),
            "assigned": len(assigned), "scored_pool": len(scored["keys"]),
            "budget": int(budget), "exploration": int(n_explore),
            "criteria_means": {k: float(np.mean(v)) for k, v in scored["criteria"].items()}}


def task_complexity(net: Net, memory: dict, task: int, data: dict) -> dict:
    """Budget adapts to the measured difficulty of the task."""
    xv, yv = probe_batch(data, task, "val", 400, seed=5)
    group = first_selection(net, memory, task, xv)
    if not group:
        return {"val_acc": 0.0, "budget": C.BUDGET_BASE, "complexity": 1.0}
    logits, _, _ = group_forward(net, group, xv)
    acc = float((logits.argmax(1) == yv).mean())
    complexity = 1.0 + (1.0 - acc)
    budget = int(min(C.BUDGET_MAX, max(500, C.BUDGET_BASE * complexity)))
    return {"val_acc": round(acc, 4), "complexity": round(complexity, 4), "budget": budget}


def growth_state(net: Net, group: dict, bx: np.ndarray, by: np.ndarray, curve: list) -> dict:
    """The four conditions of the specification, measured on the current batch."""
    logits, acts, _ = group_forward(net, group, bx)
    p = softmax(logits)
    pred = p.argmax(1)
    present = np.unique(by)
    deficit = [int(c) for c in present if (pred[by == c] == c).mean() == 0.0]
    overload = float(np.mean([(acts[l] > 0).mean() for l in acts])) if acts else 0.0
    free = int(min(C.CAPACITY - int(net.active[l]) for l in group)) if group else 0
    window = curve[-10:]
    stagnation = float(max(window) - min(window)) if len(window) >= 10 else None
    reasons = []
    if stagnation is not None and stagnation < C.GROWTH_STAGNATION_EPS:
        reasons.append("stagnation")
    if overload > C.GROWTH_OVERLOAD:
        reasons.append("surcharge")
    if deficit:
        reasons.append("classe_non_representee")
    return {"stagnation": stagnation, "overload": overload, "deficit": deficit,
            "free_slots": free, "reasons": reasons, "can_grow": free > 0}


def train_group(net: Net, group: dict, data: dict, task: int, cycles: int,
                lr: float = C.LR_SELECTIVE, evolve: bool = True,
                seed: int = 0, growth: bool = False) -> dict:
    """Collective training of the group, cycle by cycle, with evolutionary add/remove
    and, when asked, the real growth of the specification wired in."""
    x, y = data[f"{C.TASK_NAMES[task]}_train_x"], data[f"{C.TASK_NAMES[task]}_train_y"]
    rng = np.random.default_rng(C.SEED + 31 + task + seed)
    curve, losses = [], []
    events = {"added": 0, "removed": 0, "grown": 0}
    growth_log = []
    for c in range(cycles):
        idx = rng.choice(x.shape[0], size=64, replace=False)
        m = group_cycle(net, group, x[idx], y[idx], lr)
        curve.append(round(m["acc"], 4))
        losses.append(round(m["loss"], 4))
        grew = False
        if growth and (c + 1) % C.EVOLVE_EVERY == 0:
            state = growth_state(net, group, x[idx], y[idx], curve)
            if state["reasons"] and state["can_grow"]:
                miss = state["deficit"] or list(range(C.K_JOINT))
                starts = sorted(group, key=lambda l: -len(group[l]))[:4]
                created = 0
                for l in starts:
                    start = int(net.active[l])
                    got = net.grow(l, miss, "+".join(state["reasons"]))
                    if got:
                        group[l] = np.unique(np.append(group[l], np.arange(start, start + got,
                                                                          dtype=np.int64)))
                        created += got
                events["grown"] += created
                grew = created > 0
                growth_log.append({"cycle": c + 1, "created": created, "layers": len(starts),
                                   "reasons": state["reasons"],
                                   "stagnation": state["stagnation"],
                                   "overload": round(state["overload"], 4),
                                   "group_size": int(sum(len(v) for v in group.values()))})
        # the contributions of this cycle are aligned with the group before growth, so the
        # evolutionary add/remove is skipped on the cycle that grew the group
        if evolve and not grew and (c + 1) % C.EVOLVE_EVERY == 0:
            contrib = m["contrib"]
            flat = [(l, int(s), float(contrib[l][j])) for l, idxs in group.items()
                    for j, s in enumerate(idxs)]
            flat.sort(key=lambda t: t[2])
            n_drop = int(round(C.EVOLVE_DROP_FRACTION * len(flat)))
            for l, slot, _ in flat[:n_drop]:
                keep = group[l][group[l] != slot]
                if keep.size:
                    group[l] = keep
                else:
                    del group[l]
                events["removed"] += 1
            # add the best neurons that are not in the group yet
            probe_x, probe_y = probe_batch(data, task, "train", 32, seed + c)
            assigned = []
            dist = _min_distance(net, assigned) if assigned else {
                l: np.zeros(int(net.active[l]), dtype=np.float32) for l in range(C.LAYERS)}
            exclude = {(l, int(s)) for l, idxs in group.items() for s in idxs}
            scored = score_candidates(net, probe_x, probe_y, dist, exclude)
            order = np.argsort(-scored["score"])[:n_drop]
            for i in order:
                l, slot = scored["keys"][i]
                group[l] = np.append(group.get(l, np.array([], dtype=np.int64)), slot)
                group[l] = np.unique(group[l])
                events["added"] += 1
    return {"curve": curve, "losses": losses, "events": events, "growth_log": growth_log,
            "final_acc": curve[-1] if curve else 0.0,
            "mean_last5": round(float(np.mean(curve[-5:])), 4) if curve else 0.0,
            "group_size": int(sum(len(v) for v in group.values()))}


def evaluate_group(net: Net, group: dict, x: np.ndarray, y: np.ndarray) -> dict:
    logits, _, _ = group_forward(net, group, x)
    p = softmax(logits)
    acc = float((p.argmax(1) == y).mean())
    return {"acc": acc, "loss": float(-np.log(np.maximum(p[np.arange(len(y)), y], 1e-9)).mean()),
            "p": p}
