"""Etapes (workers) pour le reseau 350 couches, sa selection et ses specialistes.

Chaque worker recoit ses entrees par checkpoint disque et ecrit ses sorties sur disque.
L'ordre des additions est celui de l'execution normale :

- reseau complet : logits += a @ outw[l, :n] + outb[l], couche par couche croissante,
  accumulation float32 dans le meme ordre ;
- groupe specialiste : total float64 += (a[:, :, None] * O[None, :, :]).sum(1),
  couches croissantes, blocs de 256 neurons dans l'ordre de group[l] ;
- selection : memes operations que src.selection.first_selection / score_candidates,
  criteres par couche puis concatenation dans l'ordre des couches.
"""
import json
import os
import time

import numpy as np

from pulse_essaim import ckpt

from .common import (load_json, load_net, probe_arrays, save_npz_atomic, sha256_array,
                     src_config, timer)

BLOCK = 256


# --------------------------------------------------------------------------- #
# Sonde d'entree (identique pour l'execution normale et l'execution par etapes)
# --------------------------------------------------------------------------- #
def prepare_probe(ctx):
    a = ctx["args"]
    C = src_config(a["state_dir"])
    x, y = probe_arrays(a["state_dir"], a["task"], a.get("split", "test"),
                        a.get("n", 64), a.get("seed", 23))
    out_x = os.path.join(ctx["out_dir"], "x.npy")
    out_y = os.path.join(ctx["out_dir"], "y.npy")
    bx = ckpt.save_npy(out_x, np.ascontiguousarray(x, dtype=np.float32))
    by = ckpt.save_npy(out_y, np.ascontiguousarray(y))
    return {
        "outputs": ["x.npy", "y.npy"],
        "metrics": {
            "task": a["task"], "task_name": C.TASK_NAMES[a["task"]],
            "split": a.get("split", "test"), "n": int(x.shape[0]),
            "x_shape": list(x.shape), "x_dtype": str(x.dtype),
            "y_dtype": str(y.dtype),
            "x_sha256": sha256_array(np.ascontiguousarray(x, dtype=np.float32)),
            "y_sha256": sha256_array(np.ascontiguousarray(y)),
            "x_bytes": bx, "y_bytes": by,
        },
    }


# --------------------------------------------------------------------------- #
# 1. Reseau complet : 350 couches x 4096, par paquets de couches
# --------------------------------------------------------------------------- #
def network_packet(ctx):
    a = ctx["args"]
    C, net = load_net(a["state_dir"])
    x = np.load(ctx["inputs"]["x"])
    x = np.ascontiguousarray(x, dtype=np.float32)
    l0, l1 = int(a["layer_start"]), int(a["layer_end"])
    t0 = timer()
    if "logits" in ctx["inputs"]:
        logits = np.ascontiguousarray(np.load(ctx["inputs"]["logits"]), dtype=np.float32)
        continued = True
    else:
        logits = np.tile(net.gbias, (x.shape[0], 1))
        continued = False
    weight_layers = 0
    neurons = 0
    for l in range(l0, l1):
        n = int(net.active[l])
        z = x @ net.reps[l, :n].T
        act = np.maximum(z, 0.0)
        logits += act @ net.outw[l, :n] + net.outb[l]
        weight_layers += 1
        neurons += n
    compute = timer() - t0
    out_logits = os.path.join(ctx["out_dir"], "logits.npy")
    nbytes = ckpt.save_npy(out_logits, logits)
    weight_bytes = int(sum((int(net.active[l]) * C.DIM_INTERNAL + int(net.active[l]) * C.K_JOINT)
                           * 4 for l in range(l0, l1)))
    metrics = {
        "layer_start": l0, "layer_end": l1, "layers": weight_layers,
        "neurons": neurons, "continued": continued,
        "compute_s": compute, "alloc_bytes": int(logits.nbytes),
        "weight_bytes_touched": weight_bytes, "output_bytes": nbytes,
        "logits_dtype": str(logits.dtype), "logits_shape": list(logits.shape),
        "logits_sum": float(logits.astype(np.float64).sum()),
        "logits_sha256": sha256_array(logits),
    }
    return {"outputs": ["logits.npy"], "metrics": metrics,
            "alloc_bytes": int(logits.nbytes),
            "note": f"couches {l0}..{l1-1}, poids lus dans les memmaps de state/"}


# --------------------------------------------------------------------------- #
# 2. Specialistes : groupe entraine (groups.json), vote par neurone
# --------------------------------------------------------------------------- #
def group_packet(ctx):
    a = ctx["args"]
    C, net = load_net(a["state_dir"])
    group_name = a["group"]
    groups = load_json(os.path.join(C.STATE, "groups.json"))
    if group_name not in groups:
        raise KeyError(f"groupe absent: {group_name}")
    group = {int(l): np.asarray(v, dtype=np.int64) for l, v in groups[group_name].items()}
    x = np.ascontiguousarray(np.load(ctx["inputs"]["x"]), dtype=np.float32)
    l0, l1 = int(a["layer_start"]), int(a["layer_end"])
    if "total" in ctx["inputs"]:
        total = np.load(ctx["inputs"]["total"]).astype(np.float64)
        count = int(np.load(ctx["inputs"]["count"])[0])
        continued = True
    else:
        total = np.zeros((x.shape[0], C.K_JOINT), dtype=np.float64)
        count = 0
        continued = False
    t0 = timer()
    layers = 0
    for l in range(l0, l1):
        if l not in group:
            continue
        idx = group[l]
        if idx.size == 0:
            continue
        for start in range(0, idx.size, BLOCK):
            sub = idx[start:start + BLOCK]
            z = x @ net.reps[l][sub].T
            act = np.maximum(z, 0.0)
            O = net.outw[l][sub]
            lgt = act[:, :, None] * O[None, :, :]
            total += lgt.sum(1)
            count += int(sub.size)
        layers += 1
    compute = timer() - t0
    out_total = os.path.join(ctx["out_dir"], "total.npy")
    out_count = os.path.join(ctx["out_dir"], "count.npy")
    ckpt.save_npy(out_total, total)
    ckpt.save_npy(out_count, np.asarray([count], dtype=np.int64))
    outputs = ["total.npy", "count.npy"]
    metrics = {
        "group": group_name, "layer_start": l0, "layer_end": l1,
        "layers_touched": layers, "neurons_counted": int(count),
        "continued": continued, "compute_s": compute,
        "alloc_bytes": int(total.nbytes),
    }
    if a.get("final"):
        logits = (total / max(1, count)).astype(np.float32)
        out_logits = os.path.join(ctx["out_dir"], "logits.npy")
        lbytes = ckpt.save_npy(out_logits, logits)
        outputs.append("logits.npy")
        metrics.update({
            "logits_dtype": str(logits.dtype), "logits_shape": list(logits.shape),
            "logits_sum": float(logits.astype(np.float64).sum()),
            "logits_sha256": sha256_array(logits), "output_bytes": lbytes,
        })
        if "y" in ctx["inputs"]:
            y = np.load(ctx["inputs"]["y"])
            metrics["accuracy"] = float((logits.argmax(1) == y).mean())
            metrics["y_sha256"] = sha256_array(np.ascontiguousarray(y))
    return {"outputs": outputs, "metrics": metrics,
            "alloc_bytes": int(total.nbytes),
            "note": f"groupe {group_name}, couches {l0}..{l1-1}, blocs de {BLOCK}"}


# --------------------------------------------------------------------------- #
# 3. Selection : premiere selection (identites + 25 % voisins) par couches
# --------------------------------------------------------------------------- #
def selection_prepare(ctx):
    a = ctx["args"]
    C = src_config(a["state_dir"])
    from src.selection import identity_neurons

    x, y = probe_arrays(a["state_dir"], a["task"], "train", a.get("n", 48),
                        a.get("seed", 0))
    payload = load_json(os.path.join(C.STATE, "identities.json"))
    memory = payload["identities"]
    assigned = identity_neurons(memory, a["task"])
    al = np.asarray([p[0] for p in assigned], dtype=np.int32)
    as_ = np.asarray([p[1] for p in assigned], dtype=np.int32)
    x = np.ascontiguousarray(x, dtype=np.float32)
    y = np.ascontiguousarray(y)
    out = ctx["out_dir"]
    sizes = {
        "x.npy": ckpt.save_npy(os.path.join(out, "x.npy"), x),
        "y.npy": ckpt.save_npy(os.path.join(out, "y.npy"), y),
        "assigned_layers.npy": ckpt.save_npy(os.path.join(out, "assigned_layers.npy"), al),
        "assigned_slots.npy": ckpt.save_npy(os.path.join(out, "assigned_slots.npy"), as_),
    }
    return {
        "outputs": ["x.npy", "y.npy", "assigned_layers.npy", "assigned_slots.npy"],
        "metrics": {
            "task": a["task"], "task_name": C.TASK_NAMES[a["task"]],
            "n": int(x.shape[0]), "identities_assigned": int(al.size),
            "identity_layers": int(len(set(al.tolist()))),
            "x_sha256": sha256_array(x), "y_sha256": sha256_array(y),
            "output_bytes": sizes,
        },
    }


def _by_layer(al: np.ndarray, as_: np.ndarray) -> dict:
    out = {}
    for l, s in zip(al.tolist(), as_.tolist()):
        out.setdefault(l, []).append(s)
    return out


def selection_neighbors_packet(ctx):
    a = ctx["args"]
    C, net = load_net(a["state_dir"])
    x = np.ascontiguousarray(np.load(ctx["inputs"]["x"]), dtype=np.float32)
    al = np.load(ctx["inputs"]["assigned_layers"])
    as_ = np.load(ctx["inputs"]["assigned_slots"])
    by_layer = _by_layer(al, as_)
    xbar = x.mean(0)
    k = int(round(C.NEIGHBOR_FRACTION * al.size))
    l0, l1 = int(a["layer_start"]), int(a["layer_end"])
    t0 = timer()
    d_parts, nc_parts, l_parts, s_parts = [], [], [], []
    scanned = 0
    for l in range(l0, l1):
        n = int(net.active[l])
        if l in by_layer:
            ref = net.pos[l][np.asarray(by_layer[l])]
            d = np.sqrt(((net.pos[l, :n][:, None, :] - ref[None, :, :]) ** 2).sum(-1)).min(1)
        else:
            d = np.full(n, 10.0, dtype=np.float32)
        compat = np.abs(net.reps[l, :n] @ xbar)
        assigned_here = set(by_layer.get(l, []))
        slots = np.asarray([s for s in range(n) if s not in assigned_here], dtype=np.int64)
        scanned += int(slots.size)
        if slots.size == 0:
            continue
        d_s = d[slots].astype(np.float64)
        nc_s = -compat[slots].astype(np.float64)
        order = np.lexsort((slots, nc_s, d_s))
        take = min(k, slots.size)
        sel = order[:take]
        d_parts.append(d_s[sel])
        nc_parts.append(nc_s[sel])
        l_parts.append(np.full(take, l, dtype=np.int32))
        s_parts.append(slots[sel].astype(np.int32))
    compute = timer() - t0
    out = os.path.join(ctx["out_dir"], "cand.npz")
    nbytes = save_npz_atomic(
        out,
        d=np.concatenate(d_parts) if d_parts else np.zeros(0, dtype=np.float64),
        nc=np.concatenate(nc_parts) if nc_parts else np.zeros(0, dtype=np.float64),
        layer=np.concatenate(l_parts) if l_parts else np.zeros(0, dtype=np.int32),
        slot=np.concatenate(s_parts) if s_parts else np.zeros(0, dtype=np.int32),
    )
    metrics = {
        "layer_start": l0, "layer_end": l1, "layers": l1 - l0,
        "k_neighbours": k, "neurons_scanned": scanned,
        "candidates_kept": int(sum(p.size for p in s_parts)),
        "compute_s": compute, "output_bytes": nbytes,
    }
    return {"outputs": ["cand.npz"], "metrics": metrics, "alloc_bytes": nbytes,
            "note": "top k local par couche ; le tri global exact est fait a la fusion"}


def selection_neighbors_finalize(ctx):
    a = ctx["args"]
    C, net = load_net(a["state_dir"])
    items = [ctx["inputs"][k] for k in sorted(ctx["inputs"]) if k.startswith("p")]
    d = np.concatenate([np.load(p)["d"] for p in items])
    nc = np.concatenate([np.load(p)["nc"] for p in items])
    layer = np.concatenate([np.load(p)["layer"] for p in items])
    slot = np.concatenate([np.load(p)["slot"] for p in items])
    al = np.load(ctx["inputs"]["assigned_layers"])
    as_ = np.load(ctx["inputs"]["assigned_slots"])
    t0 = timer()
    k = int(round(C.NEIGHBOR_FRACTION * al.size))
    order = np.lexsort((slot, layer, nc, d))
    sel = order[:k]
    neighbours = [(int(layer[i]), int(slot[i])) for i in sel]
    group = {}
    for l, s in zip(al.tolist(), as_.tolist()):
        group.setdefault(int(l), []).append(int(s))
    for l, s in neighbours:
        group.setdefault(int(l), []).append(int(s))
    base = {int(l): sorted(set(v)) for l, v in group.items()}
    base = {l: v for l, v in sorted(base.items())}
    out_base = os.path.join(ctx["out_dir"], "base.json")
    # ckpt.save_json ecrit deja de facon atomique
    b = ckpt.save_json(out_base, {str(l): v for l, v in base.items()})
    compute = timer() - t0
    metrics = {
        "k_neighbours": k, "candidates_total": int(d.size),
        "neighbours_kept": len(neighbours),
        "base_size": int(sum(len(v) for v in base.values())),
        "identity_size": int(al.size), "layers": len(base),
        "compute_s": compute, "output_bytes": b,
        "neighbours_sha256": sha256_array(np.asarray(neighbours, dtype=np.int64)),
    }
    return {"outputs": ["base.json"], "metrics": metrics, "alloc_bytes": b,
            "note": "premiere selection : identites + 25 % voisins, tri global identique a first_selection"}


# --------------------------------------------------------------------------- #
# 4. Selection : cinq criteres (score_candidates), par paquets de couches
# --------------------------------------------------------------------------- #
def selection_score_packet(ctx):
    a = ctx["args"]
    C, net = load_net(a["state_dir"])
    from src.network import softmax

    x = np.ascontiguousarray(np.load(ctx["inputs"]["x"]), dtype=np.float32)
    y = np.load(ctx["inputs"]["y"])
    al = np.load(ctx["inputs"]["assigned_layers"])
    as_ = np.load(ctx["inputs"]["assigned_slots"])
    by_layer = _by_layer(al, as_)
    base = {int(k): set(v) for k, v in load_json(ctx["inputs"]["base"]).items()}
    l0, l1 = int(a["layer_start"]), int(a["layer_end"])
    t0 = timer()
    rel_p, hist_p, prox_p, pot_p, unc_p = [], [], [], [], []
    lay_p, slot_p = [], []
    rows = np.arange(x.shape[0])
    for l in range(l0, l1):
        n = int(net.active[l])
        if l in by_layer:
            ref = net.pos[l][np.asarray(by_layer[l])]
            d = np.sqrt(((net.pos[l, :n][:, None, :] - ref[None, :, :]) ** 2).sum(-1)).min(1)
        else:
            d = np.full(n, 10.0, dtype=np.float32)
        W = net.reps[l, :n]
        z = x @ W.T
        act = np.maximum(z, 0.0)
        O = net.outw[l, :n]
        p = softmax(act @ O + net.outb[l])
        dl = p.copy()
        dl[rows, y] -= 1.0
        dl /= x.shape[0]
        dz = (dl @ O.T) * (z > 0)
        g = dz.T @ x
        gnorm = np.linalg.norm(g, axis=1)
        wnorm = np.linalg.norm(W, axis=1) + 1e-6
        po = softmax(O * 4.0)
        ent = -(po * np.log(po + 1e-9)).sum(1) / np.log(C.K_JOINT)
        rel = np.abs(act).mean(0)
        hist = net.hist[l, :n, 0]
        prox = -d
        pot = gnorm / wnorm
        unc = ent
        keep = np.ones(n, dtype=bool)
        if l in base:
            keep[np.asarray(sorted(base[l]), dtype=np.int64)] = False
        rel_p.append(np.asarray(rel[keep]))
        hist_p.append(np.asarray(hist[keep]))
        prox_p.append(np.asarray(prox[keep]))
        pot_p.append(np.asarray(pot[keep]))
        unc_p.append(np.asarray(unc[keep]))
        slots = np.nonzero(keep)[0].astype(np.int32)
        slot_p.append(slots)
        lay_p.append(np.full(slots.size, l, dtype=np.int32))
    compute = timer() - t0
    out = os.path.join(ctx["out_dir"], "crit.npz")
    nbytes = save_npz_atomic(
        out,
        rel=np.concatenate(rel_p) if rel_p else np.zeros(0, dtype=np.float32),
        hist=np.concatenate(hist_p) if hist_p else np.zeros(0, dtype=np.float32),
        prox=np.concatenate(prox_p) if prox_p else np.zeros(0, dtype=np.float32),
        pot=np.concatenate(pot_p) if pot_p else np.zeros(0, dtype=np.float32),
        unc=np.concatenate(unc_p) if unc_p else np.zeros(0, dtype=np.float32),
        layer=np.concatenate(lay_p) if lay_p else np.zeros(0, dtype=np.int32),
        slot=np.concatenate(slot_p) if slot_p else np.zeros(0, dtype=np.int32),
    )
    metrics = {
        "layer_start": l0, "layer_end": l1, "layers": l1 - l0,
        "criteria_count": int(sum(p.size for p in slot_p)),
        "compute_s": compute, "output_bytes": nbytes,
    }
    return {"outputs": ["crit.npz"], "metrics": metrics, "alloc_bytes": nbytes,
            "note": "criteres par couche, ordre couche puis slot comme score_candidates"}


def selection_score_finalize(ctx):
    a = ctx["args"]
    C = src_config(a["state_dir"])
    from src.selection import _standardize

    items = [ctx["inputs"][k] for k in sorted(ctx["inputs"])]
    t0 = timer()
    crit = {}
    for name in ("rel", "hist", "prox", "pot", "unc"):
        crit[name] = np.concatenate([np.load(p)[name] for p in items])
    layer = np.concatenate([np.load(p)["layer"] for p in items])
    slot = np.concatenate([np.load(p)["slot"] for p in items])
    crit_named = {"relevant": crit["rel"], "history": crit["hist"],
                  "proximity": crit["prox"], "potential": crit["pot"],
                  "uncertainty": crit["unc"]}
    score = np.zeros(crit["rel"].size, dtype=np.float64)
    for name, w in C.SCORE_WEIGHTS.items():
        score += w * _standardize(crit_named[name])
    out = ctx["out_dir"]
    sizes = {
        "score.npy": ckpt.save_npy(os.path.join(out, "score.npy"), score),
        "keys_layers.npy": ckpt.save_npy(os.path.join(out, "keys_layers.npy"), layer.astype(np.int32)),
        "keys_slots.npy": ckpt.save_npy(os.path.join(out, "keys_slots.npy"), slot.astype(np.int32)),
    }
    compute = timer() - t0
    metrics = {
        "n_keys": int(score.size), "compute_s": compute,
        "score_sum": float(score.astype(np.float64).sum()),
        "score_sha256": sha256_array(score),
        "keys_sha256": sha256_array(np.stack([layer.astype(np.int32), slot.astype(np.int32)], axis=1)),
        "output_bytes": sizes,
    }
    return {"outputs": ["score.npy", "keys_layers.npy", "keys_slots.npy"],
            "metrics": metrics, "alloc_bytes": int(score.nbytes + layer.nbytes + slot.nbytes),
            "note": "concatenation dans l'ordre des couches puis standardisation et score"}
