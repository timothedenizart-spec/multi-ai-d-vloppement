#!/usr/bin/env python3
"""Brique R5 — regles symboliques, apprentissage sans gradient, evaluation.

Deux structures de regles, construites en une passe sur TRAIN, sans gradient :
  - cache de n-grammes d'octets ordre 1..5 (comptes, interpolation Jelinek-Mercer) ;
  - magasin de motifs d'ordre 1 : mot precedent -> distribution du mot suivant
    (top-5, compte >= 3).

Le meme code sert a l'execution directe (reference) et aux etapes / paquets.
Aucun poids de modele, aucun gradient.
"""
import base64
import json
import os
import pathlib
import sys

import numpy as np


def _code_dir():
    here = pathlib.Path(__file__).resolve().parent
    cands = [here.parent, here.parent / "code", here.parent.parent / "code",
             here.parent.parent / "results" / "recherche" / "sans-gradient"]
    for c in cands:
        if (c / "common.py").exists() and (c / "exp4_store.py").exists():
            return c
    raise FileNotFoundError("common.py / exp4_store.py introuvables")


CODE_DIR = _code_dir()
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import common as C  # noqa: E402
import exp4_store as S  # noqa: E402

SETS = ("tune", "val", "shift", "leak", "unseen")


def splits_dir(data_dir=None):
    if data_dir:
        d = pathlib.Path(data_dir)
        if (d / "train.txt").exists():
            return d
    here = pathlib.Path(__file__).resolve().parent
    for c in (here.parent / "splits", here.parent / "data", here.parent.parent / "splits"):
        if (c / "train.txt").exists():
            return c
    raise FileNotFoundError("splits introuvables (train.txt absent)")


def load_set(name, sp):
    return np.frombuffer((pathlib.Path(sp) / f"{name}.txt").read_bytes(), dtype=np.uint8)


# ------------------------------------------------------------------ regles
def build_rules(train, max_order=5, keep=5, min_count=3):
    cache = C.NGramCache(train, max_order=max_order)
    store = S.WordStore(order=1, keep=keep, min_count=min_count)
    store.build(train)
    return cache, store


def _b64(b):
    return base64.b64encode(b).decode("ascii")


def save_rules(dirpath, cache, store):
    os.makedirs(dirpath, exist_ok=True)
    z = {"total": np.array([cache.total], dtype=np.float64),
         "alpha": np.array([cache.alpha], dtype=np.float64),
         "max_order": np.array([cache.max_order], dtype=np.int64)}
    for k, (uniq, cnt) in cache.tables.items():
        z[f"uniq{k}"] = uniq.astype(np.uint64)
        z[f"cnt{k}"] = cnt.astype(np.float64)
    tmp = os.path.join(dirpath, "regles.npz.tmp")
    with open(tmp, "wb") as f:
        np.savez(f, **z)
    os.replace(tmp, os.path.join(dirpath, "regles.npz"))
    mag = {"order": store.order, "keep": store.keep, "min_count": store.min_count,
           "table": [[_b64(k[0]), [[_b64(w), int(c)] for w, c in d.items()], int(tot)]
                     for k, (d, tot) in store.table.items()]}
    tmpj = os.path.join(dirpath, "magasin.json.tmp")
    with open(tmpj, "w", encoding="utf-8") as f:
        json.dump(mag, f)
    os.replace(tmpj, os.path.join(dirpath, "magasin.json"))


def load_rules(regles_path, magasin_path):
    z = np.load(regles_path)
    cache = C.NGramCache.__new__(C.NGramCache)
    cache.alpha = float(z["alpha"][0])
    cache.total = float(z["total"][0])
    cache.max_order = int(z["max_order"][0])
    cache.tables = {k: (z[f"uniq{k}"].astype(np.uint64), z[f"cnt{k}"].astype(np.float64))
                    for k in range(1, cache.max_order + 1)}
    uni = cache.lookup(1, np.arange(256, dtype=np.uint64))
    cache.p1 = (uni + 0.5) / (cache.total + 128.0)
    with open(magasin_path, "r", encoding="utf-8") as f:
        mag = json.load(f)
    store = S.WordStore.__new__(S.WordStore)
    store.order, store.keep, store.min_count = int(mag["order"]), int(mag["keep"]), int(mag["min_count"])
    table = {}
    for kb, outs, tot in mag["table"]:
        d = {base64.b64decode(w): int(c) for w, c in outs}
        table[(base64.b64decode(kb),)] = (d, int(tot))
    store.table = table
    return cache, store


# --------------------------------------------------------------- evaluation
def store_metrics(v, store):
    """Score du magasin de motifs seul, sans modele ni gradient.

    coverage : part des mots dont le mot precedent a une regle ;
    top1 : part des mots couverts ou la sortie la plus frequente est le mot reel ;
    bits_per_word_covered : -log2 P_magasin(mot) moyen sur les mots couverts.
    """
    ws = S.words_of(v)
    bits = 0.0
    n = cov = correct = 0
    for i in range(store.order, len(ws)):
        _s, _e, w = ws[i]
        ctx = tuple(ws[j][2] for j in range(i - store.order, i))
        ent = store.table.get(ctx)
        n += 1
        if ent is None:
            continue
        d, tot = ent
        cov += 1
        if max(d, key=d.get) == w:
            correct += 1
        bits += -np.log2(max(d.get(w, 0) / tot, 1e-12))
    return {"n_words": int(n), "coverage": cov / max(1, n), "top1": correct / max(1, cov),
            "bits_per_word_covered": bits / max(1, cov)}


def seq_losses(p):
    """Pertes par position, dans l'ordre, et somme sequentielle (float64)."""
    arr = np.asarray(p, dtype="<f8")
    losses = -np.log2(arr + 1e-12)
    acc = 0.0
    for x in losses:
        acc += float(x)
    return acc


def make_compute(cache, v, order=5, delay=0.0):
    """Fonction de calcul d'un paquet : renvoie les p (float64 LE) des positions du paquet."""
    import time

    def compute(units):
        out = bytearray()
        for a, b in units:
            lo = max(0, int(a) - (order - 1))
            p = cache.prob_targets(v[lo:int(b)], order)
            out += p[int(a) - lo:].astype("<f8").tobytes()
        if delay:
            time.sleep(delay)
        return bytes(out)

    return compute


def direct_eval(cache, store, sets):
    """Execution normale : un seul processus, tout en memoire, sans paquets."""
    import hashlib
    import struct

    out = {}
    for name in SETS:
        v = sets[name]
        p = cache.prob_targets(v, 5)
        bpc = seq_losses(p) / len(v)
        out[name] = {
            "bpc": bpc,
            "bpc_hex": struct.pack("<d", bpc).hex(),
            "p_sha256": hashlib.sha256(p.astype("<f8").tobytes()).hexdigest(),
            "magasin": store_metrics(v, store),
        }
    return out
