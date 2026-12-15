"""Execution normale (un seul processus, sans etapes) pour la reference d'invariance.

Usage :
  python -m etapes_reseau.baseline network  --state-dir STATE --x X.npy --y Y.npy --out DIR
  python -m etapes_reseau.baseline group    --state-dir STATE --group langue --x X.npy --y Y.npy --out DIR
  python -m etapes_reseau.baseline selection --state-dir STATE --task 0 --x X.npy --y Y.npy --out DIR
"""
import argparse
import json
import os
import time

import numpy as np

from pulse_essaim import ckpt

from .common import (hwm_bytes, load_json, load_net, rss_bytes, sha256_array, timer,
                     write_json)


def run_network(state_dir, x_path, y_path, out_dir):
    C, net = load_net(state_dir)
    x = np.ascontiguousarray(np.load(x_path), dtype=np.float32)
    y = np.load(y_path)
    os.makedirs(out_dir, exist_ok=True)
    t0 = timer()
    logits = np.tile(net.gbias, (x.shape[0], 1))
    for l in range(C.LAYERS):
        n = int(net.active[l])
        z = x @ net.reps[l, :n].T
        act = np.maximum(z, 0.0)
        logits += act @ net.outw[l, :n] + net.outb[l]
    elapsed = timer() - t0
    ckpt.save_npy(os.path.join(out_dir, "logits.npy"), logits)
    res = {
        "kind": "network", "mode": "normal_single_process",
        "work_seconds": elapsed, "wall_seconds": elapsed,
        "vmhwm_bytes": hwm_bytes(), "rss_bytes": rss_bytes(),
        "logits_shape": list(logits.shape), "logits_dtype": str(logits.dtype),
        "logits_sum": float(logits.astype(np.float64).sum()),
        "logits_sha256": sha256_array(logits),
        "accuracy": float((logits.argmax(1) == y).mean()),
        "x_sha256": sha256_array(x),
    }
    write_json(os.path.join(out_dir, "normal.json"), res)
    return res


def run_group(state_dir, group_name, x_path, y_path, out_dir):
    C, net = load_net(state_dir)
    from src.votes import vote_neuron_mean

    x = np.ascontiguousarray(np.load(x_path), dtype=np.float32)
    y = np.load(y_path)
    groups = load_json(os.path.join(C.STATE, "groups.json"))
    group = {int(l): np.asarray(v, dtype=np.int64) for l, v in groups[group_name].items()}
    os.makedirs(out_dir, exist_ok=True)
    t0 = timer()
    logits = vote_neuron_mean(net, group, x)
    elapsed = timer() - t0
    ckpt.save_npy(os.path.join(out_dir, "logits.npy"), logits)
    res = {
        "kind": "group", "group": group_name, "mode": "normal_single_process",
        "group_size": int(sum(len(v) for v in group.values())),
        "layers": len(group),
        "work_seconds": elapsed, "wall_seconds": elapsed,
        "vmhwm_bytes": hwm_bytes(), "rss_bytes": rss_bytes(),
        "logits_shape": list(logits.shape), "logits_dtype": str(logits.dtype),
        "logits_sum": float(logits.astype(np.float64).sum()),
        "logits_sha256": sha256_array(logits),
        "accuracy": float((logits.argmax(1) == y).mean()),
        "x_sha256": sha256_array(x),
    }
    write_json(os.path.join(out_dir, "normal.json"), res)
    return res


def run_selection(state_dir, task, x_path, y_path, out_dir):
    C, net = load_net(state_dir)
    from src.selection import (_min_distance, first_selection, identity_neurons,
                               score_candidates)

    x = np.ascontiguousarray(np.load(x_path), dtype=np.float32)
    y = np.load(y_path)
    payload = load_json(os.path.join(C.STATE, "identities.json"))
    memory = payload["identities"]
    os.makedirs(out_dir, exist_ok=True)
    t0 = timer()
    assigned = identity_neurons(memory, task)
    t_a = timer()
    base = first_selection(net, memory, task, x)
    t_b = timer()
    dist = _min_distance(net, assigned)
    exclude = {(l, int(s)) for l, idx in base.items() for s in idx}
    scored = score_candidates(net, x, y, dist, exclude)
    t_c = timer()
    elapsed = t_c - t0
    base_json = {str(l): [int(s) for s in v] for l, v in sorted(base.items())}
    write_json(os.path.join(out_dir, "base.json"), base_json)
    ckpt.save_npy(os.path.join(out_dir, "score.npy"), scored["score"])
    ckpt.save_npy(os.path.join(out_dir, "keys_layers.npy"),
                  np.asarray([k[0] for k in scored["keys"]], dtype=np.int32))
    ckpt.save_npy(os.path.join(out_dir, "keys_slots.npy"),
                  np.asarray([k[1] for k in scored["keys"]], dtype=np.int32))
    keys = np.stack([
        np.asarray([k[0] for k in scored["keys"]], dtype=np.int32),
        np.asarray([k[1] for k in scored["keys"]], dtype=np.int32)], axis=1)
    res = {
        "kind": "selection", "task": task, "mode": "normal_single_process",
        "assigned": len(assigned),
        "base_size": int(sum(len(v) for v in base.values())),
        "n_keys": int(len(scored["keys"])),
        "work_seconds": elapsed, "first_selection_seconds": t_b - t_a,
        "score_seconds": t_c - t_b,
        "wall_seconds": elapsed,
        "vmhwm_bytes": hwm_bytes(), "rss_bytes": rss_bytes(),
        "score_sum": float(scored["score"].astype(np.float64).sum()),
        "score_sha256": sha256_array(scored["score"]),
        "keys_sha256": sha256_array(keys),
        "x_sha256": sha256_array(x), "y_sha256": sha256_array(np.ascontiguousarray(y)),
    }
    write_json(os.path.join(out_dir, "normal.json"), res)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["network", "group", "selection"])
    ap.add_argument("--state-dir", required=True)
    ap.add_argument("--x", required=True)
    ap.add_argument("--y", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--group", default="langue")
    ap.add_argument("--task", type=int, default=0)
    a = ap.parse_args()
    if a.kind == "network":
        r = run_network(a.state_dir, a.x, a.y, a.out)
    elif a.kind == "group":
        r = run_group(a.state_dir, a.group, a.x, a.y, a.out)
    else:
        r = run_selection(a.state_dir, a.task, a.x, a.y, a.out)
    print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
