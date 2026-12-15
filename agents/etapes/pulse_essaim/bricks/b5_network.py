"""Brique 5 : grand reseau 350 couches x 4096 neurones (512 liens par neurone).

Reference : 1 433 600 neurones, 2,9 Go de poids. Ici les poids ne sont pas stockes :
chaque couche les regenere deterministiquement (graine = seed + numero de couche).
Seule l'activation (petit vecteur) passe de stage en stage par checkpoint disque.

- stage_layer : une couche = un processus (pic RSS constant, ~60 Mo).
- naive_all   : tout le reseau en une fois (tous les poids restent en RAM -> sature).
"""
import os
import time

import numpy as np

from pulse_essaim import ckpt
from pulse_essaim.measure import rss_bytes

LINKS = 512


def _layer_weight(seed, layer, width, links=LINKS):
    rng = np.random.default_rng(seed + layer)
    w = rng.standard_normal((width, links), dtype=np.float32)
    w *= np.float32(0.05)
    return w


def _one_layer(x, w):
    h = np.tanh(w @ x)
    width = w.shape[0]
    groups = width // x.shape[0]
    if groups >= 1 and width == groups * x.shape[0]:
        nxt = h.reshape(groups, x.shape[0]).mean(axis=0)
    else:
        nxt = h[: x.shape[0]].copy()
    return h, nxt.astype(np.float32)


def stage_layer(ctx):
    a = ctx["args"]
    layer = a["layer"]
    width = a["width"]
    seed = a["seed"]
    if "x" in ctx["inputs"] and os.path.exists(ctx["inputs"]["x"]):
        x = ckpt.load_npy(ctx["inputs"]["x"]).astype(np.float32)
        input_bytes = os.path.getsize(ctx["inputs"]["x"])
    else:
        x = (np.random.default_rng(seed).standard_normal(LINKS).astype(np.float32) * 0.1)
        input_bytes = 0
    t0 = time.time()
    w = _layer_weight(seed, layer, width)
    # biais reel : un petit vecteur par couche (350 x 4096 x 4 = 5,7 Mo au total)
    b = (np.random.default_rng(seed + 100000 + layer).standard_normal(width, dtype=np.float32) * 0.01)
    h = np.tanh(w @ x + b)
    groups = width // x.shape[0]
    nxt = h.reshape(groups, x.shape[0]).mean(axis=0).astype(np.float32)
    compute = time.time() - t0
    alloc = int(w.nbytes + h.nbytes + nxt.nbytes + b.nbytes)
    out = os.path.join(ctx["out_dir"], "x.npy")
    out_bytes = ckpt.save_npy(out, nxt)
    metrics = {
        "layer": layer, "width": width, "links": LINKS,
        "weight_bytes": int(w.nbytes), "bias_bytes": int(b.nbytes),
        "alloc_bytes": alloc, "compute_s": compute,
        "x_in_l2": float(np.linalg.norm(x)), "x_out_l2": float(np.linalg.norm(nxt)),
        "h_mean_abs": float(np.mean(np.abs(h))),
        "rss_before": rss_bytes(), "rss_after": rss_bytes(),
    }
    return {"metrics": metrics, "alloc_bytes": alloc, "outputs": ["x.npy"],
            "note": "poids regeneres par PRNG (pas de checkpoint poids)"}


def naive_all(ctx):
    """Tout le reseau en une seule etape : tous les poids restent vivants en RAM."""
    a = ctx["args"]
    layers = a["layers"]
    width = a["width"]
    seed = a["seed"]
    x = (np.random.default_rng(seed).standard_normal(LINKS).astype(np.float32) * 0.1)
    t0 = time.time()
    keep = []  # c'est ce qui tue : on garde chaque matrice de poids
    total = 0
    for layer in range(layers):
        w = _layer_weight(seed, layer, width)
        b = (np.random.default_rng(seed + 100000 + layer).standard_normal(width, dtype=np.float32) * 0.01)
        keep.append((w, b))
        total += w.nbytes + b.nbytes
        h = np.tanh(w @ x + b)
        groups = width // x.shape[0]
        x = h.reshape(groups, x.shape[0]).mean(axis=0).astype(np.float32)
    compute = time.time() - t0
    out = os.path.join(ctx["out_dir"], "x.npy")
    ckpt.save_npy(out, x)
    return {
        "metrics": {"layers": layers, "width": width, "weights_alive_bytes": total,
                    "compute_s": compute, "x_out_l2": float(np.linalg.norm(x)),
                    "rss_after": rss_bytes()},
        "alloc_bytes": total, "outputs": ["x.npy"], "note": "tout d'un coup, poids gardes",
    }


# --------------------------- construction des plans ------------------------ #
def make_staged_plan(run_dir, layers, width, seed=1234, base_input=None):
    stages = []
    for l in range(layers):
        sid = f"lay_0_{l}" if layers == 1 else f"lay_{l}"
        inputs = {"x": base_input} if (l == 0 and base_input) else ({"x": f"ckpt/{stages[-1]['id']}/x.npy"} if l > 0 else {})
        stages.append({
            "id": sid, "label": f"couche {l+1}/{layers} largeur {width}",
            "module": "pulse_essaim.bricks.b5_network", "func": "stage_layer",
            "args": {"layer": l, "width": width, "seed": seed},
            "inputs": inputs, "outputs": ["x.npy"], "free_inputs": True,
        })
    return {
        "name": f"b5_staged_L{layers}_W{width}", "run_dir": run_dir,
        "guard_bytes": 5_800_000_000, "stages": stages,
        "meta": {"layers": layers, "width": width, "links": LINKS,
                 "neurons": layers * width,
                 "weight_bytes_total": layers * width * LINKS * 4 + layers * width * 4},
    }


def make_naive_plan(run_dir, layers, width, seed=1234):
    return {
        "name": f"b5_naive_L{layers}_W{width}", "run_dir": run_dir,
        "guard_bytes": 5_800_000_000,
        "stages": [{
            "id": "tout_d_un_coup", "label": "reseau complet en une etape",
            "module": "pulse_essaim.bricks.b5_network", "func": "naive_all",
            "args": {"layers": layers, "width": width, "seed": seed},
            "inputs": {}, "outputs": ["x.npy"], "free_inputs": False,
        }],
        "meta": {"layers": layers, "width": width, "links": LINKS,
                 "neurons": layers * width,
                 "weight_bytes_total": layers * width * LINKS * 4 + layers * width * 4},
    }
