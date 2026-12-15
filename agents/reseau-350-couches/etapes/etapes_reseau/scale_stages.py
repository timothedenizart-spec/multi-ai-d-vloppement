"""Montee en taille au-dela de N=4096 : poids sur disque, etapes par paquets.

Les fichiers de poids de test sont crees hors du depot (repertoire temporaire) puis
supprimes. Le mode naif copie les poids en memoire anonyme (keep.append) pour montrer
l'arret de la garde avant l'OOM.
"""
import os
import time

import numpy as np

from pulse_essaim import ckpt
from pulse_essaim.measure import free_disk_bytes

from .common import sha256_array, timer

DIM = 350
K_JOINT = 44


def make_scale_weights(weights_dir, width, layers=350, dim=DIM, k=K_JOINT, seed=1234,
                       disk_guard_bytes=2_000_000_000):
    """Ecrit reps.npy (layers, width, dim) et outw.npy (layers, width, k) sur disque."""
    os.makedirs(weights_dir, exist_ok=True)
    total = layers * width * dim * 4 + layers * width * k * 4
    free = free_disk_bytes(weights_dir)
    if free < total + disk_guard_bytes:
        return {"created": False, "disk_guard": True, "requested_bytes": total,
                "free_disk_bytes": free, "disk_guard_bytes": disk_guard_bytes}
    t0 = timer()
    rng = np.random.default_rng(seed)
    reps = np.lib.format.open_memmap(os.path.join(weights_dir, "reps.npy"), mode="w+",
                                     dtype=np.float32, shape=(layers, width, dim))
    outw = np.lib.format.open_memmap(os.path.join(weights_dir, "outw.npy"), mode="w+",
                                     dtype=np.float32, shape=(layers, width, k))
    # deux matrices aleatoires reutilisees : ecriture reelle de toutes les pages
    tr = (rng.standard_normal((width, dim), dtype=np.float32) * np.float32(0.02))
    to = (rng.standard_normal((width, k), dtype=np.float32) * np.float32(0.02))
    for l in range(layers):
        reps[l] = tr
        outw[l] = to
    reps.flush()
    outw.flush()
    del reps, outw, tr, to
    return {"created": True, "disk_guard": False, "requested_bytes": total,
            "free_disk_before": free, "free_disk_after": free_disk_bytes(weights_dir),
            "write_seconds": timer() - t0, "width": width, "layers": layers,
            "neurons": layers * width,
            "bytes_reps": layers * width * dim * 4,
            "bytes_outw": layers * width * k * 4}


def scale_packet(ctx):
    a = ctx["args"]
    wdir = a["weights_dir"]
    width = int(a["width"])
    l0, l1 = int(a["layer_start"]), int(a["layer_end"])
    x = np.ascontiguousarray(np.load(ctx["inputs"]["x"]), dtype=np.float32)
    if "logits" in ctx["inputs"]:
        logits = np.ascontiguousarray(np.load(ctx["inputs"]["logits"]), dtype=np.float32)
        continued = True
    else:
        logits = np.zeros((x.shape[0], K_JOINT), dtype=np.float32)
        continued = False
    reps = np.load(os.path.join(wdir, "reps.npy"), mmap_mode="r")
    outw = np.load(os.path.join(wdir, "outw.npy"), mmap_mode="r")
    bias = np.linspace(-0.01, 0.01, K_JOINT, dtype=np.float32)
    t0 = timer()
    for l in range(l0, l1):
        z = x @ reps[l].T
        act = np.maximum(z, 0.0)
        logits += act @ outw[l] + bias
    compute = timer() - t0
    out = os.path.join(ctx["out_dir"], "logits.npy")
    nb = ckpt.save_npy(out, logits)
    weight_bytes = (l1 - l0) * (width * DIM + width * K_JOINT) * 4
    metrics = {
        "layer_start": l0, "layer_end": l1, "layers": l1 - l0, "width": width,
        "continued": continued, "compute_s": compute,
        "weight_bytes_touched": int(weight_bytes), "output_bytes": nb,
        "logits_sum": float(logits.astype(np.float64).sum()),
        "logits_sha256": sha256_array(logits),
    }
    return {"outputs": ["logits.npy"], "metrics": metrics,
            "alloc_bytes": int(logits.nbytes + weight_bytes),
            "note": f"poids sur disque {wdir}, {l1-l0} couches de largeur {width}"}


def scale_naive(ctx):
    """Tout en memoire anonyme : copies gardees dans keep (comme b5 naive_all)."""
    a = ctx["args"]
    wdir = a["weights_dir"]
    width = int(a["width"])
    layers = int(a.get("layers", 350))
    x = np.ascontiguousarray(np.load(ctx["inputs"]["x"]), dtype=np.float32)
    reps = np.load(os.path.join(wdir, "reps.npy"), mmap_mode="r")
    outw = np.load(os.path.join(wdir, "outw.npy"), mmap_mode="r")
    bias = np.linspace(-0.01, 0.01, K_JOINT, dtype=np.float32)
    logits = np.zeros((x.shape[0], K_JOINT), dtype=np.float32)
    keep = []
    t0 = timer()
    for l in range(layers):
        w = np.array(reps[l], dtype=np.float32, copy=True)
        o = np.array(outw[l], dtype=np.float32, copy=True)
        keep.append((w, o))
        z = x @ w.T
        act = np.maximum(z, 0.0)
        logits += act @ o + bias
    compute = timer() - t0
    out = os.path.join(ctx["out_dir"], "logits.npy")
    nb = ckpt.save_npy(out, logits)
    return {
        "outputs": ["logits.npy"],
        "metrics": {"layers": layers, "width": width, "compute_s": compute,
                    "weight_bytes_kept": int(sum(w.nbytes + o.nbytes for w, o in keep)),
                    "output_bytes": nb, "logits_sum": float(logits.astype(np.float64).sum())},
        "alloc_bytes": int(sum(w.nbytes + o.nbytes for w, o in keep)),
        "note": "tout d'un coup, poids copies et gardes en RAM",
    }
