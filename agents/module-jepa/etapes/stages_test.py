"""Petites etapes de controle (sans torch) pour tester moteur, garde et reprise."""

import os
import time

import numpy as np

from pulse_essaim import ckpt
from pulse_essaim.measure import rss_bytes


def alloc_probe(ctx):
    """Alloue et touche des pages pour declencher la garde memoire (test a seuil reduit)."""
    mb = int(ctx["args"].get("mb", 300))
    t0 = time.time()
    arr = np.ones(mb * 1024 * 1024, dtype=np.uint8)
    arr[::4096] = 1
    time.sleep(float(ctx["args"].get("hold_s", 0.2)))
    val = int(arr[0]) + int(arr[-1])
    out = os.path.join(ctx["out_dir"], "probe.json")
    ckpt.save_json(out, {"mb": mb, "val": val, "rss_after": rss_bytes()})
    return {
        "metrics": {"mb": mb, "rss_after": rss_bytes(), "compute_s": time.time() - t0},
        "alloc_bytes": mb * 1024 * 1024,
        "outputs": ["probe.json"],
        "note": "allocation volontaire pour test de garde",
    }


def emit(ctx):
    """Ecrit un petit JSON avec une valeur derivee de l'entree (chaine de reprise de test)."""
    v = int(ctx["args"].get("value", 0))
    if "prev" in ctx["inputs"]:
        v += int(ckpt.load_json(ctx["inputs"]["prev"])["value"])
    out = os.path.join(ctx["out_dir"], "emit.json")
    ckpt.save_json(out, {"value": v, "stage": ctx["spec"]["id"]})
    return {
        "metrics": {"value": v, "rss_after": rss_bytes()},
        "alloc_bytes": 0,
        "outputs": ["emit.json"],
        "note": "etape de test",
    }
