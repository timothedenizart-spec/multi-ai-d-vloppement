"""Tâche synthétique de rappel associatif : paires clé→valeur, puis requêtes.

Vocabulaire : clés 0-47, valeurs 48-95, bruit 96-103, marqueur 104.
Épisode : 8 paires écrites une fois, ``d`` pas de bruit, puis 8 requêtes
(``marqueur, clé`` → la cible est la valeur). La perte ne porte que sur les
positions de réponse. Chance = 1/48 = 2,08 %.
"""
from __future__ import annotations

import numpy as np

KEY0, VAL0, NOISE0, QMARK = 0, 48, 96, 104
NK, NV, NN = 48, 48, 8
VOCAB = 105
N_PAIRS = 8


def make_episode(gen: np.random.Generator, d: int, n_pairs: int = N_PAIRS):
    keys = gen.choice(NK, n_pairs, replace=False) + KEY0
    vals = gen.integers(0, NV, n_pairs) + VAL0
    seq = []
    write_at = []
    for k, v in zip(keys, vals):
        write_at.append(len(seq))
        seq.append(int(k))
        seq.append(int(v))
    seq.extend(int(x) for x in gen.integers(0, NN, d) + NOISE0)
    targets_at, tgt_ids = [], []
    for k, v in zip(keys, vals):
        seq.append(QMARK)
        targets_at.append(len(seq))  # position de l'entrée = la clé
        seq.append(int(k))
        tgt_ids.append(int(v))
    # jeton de remplissage : donne une cible à la dernière position de requête
    # (la sortie à cette position n'est pas comptée dans la perte)
    seq.append(NOISE0)
    full = np.asarray(seq, dtype=np.int64)
    x, y = full[:-1], full[1:]
    y = y.copy()
    mask = np.zeros_like(y, dtype=bool)
    mask_w = np.zeros_like(y, dtype=bool)
    for p, t in zip(targets_at, tgt_ids):
        y[p] = t
        mask[p] = True
    for p in write_at:          # étayage : prédire la valeur juste après la clé
        mask_w[p] = True
    return x, y, mask, mask_w


def make_batch(gen, batch: int, d_lo: int, d_hi: int):
    """Batch d'épisodes à distances aléatoires (distances = pas de bruit)."""
    ds = gen.integers(d_lo, d_hi + 1, batch)
    return _pack([make_episode(gen, int(d)) for d in ds], batch)


def make_eval(gen, d: int, batch: int):
    return _pack([make_episode(gen, d) for _ in range(batch)], batch)


def _pack(eps, batch: int):
    T = max(e[0].shape[0] for e in eps)
    x = np.zeros((batch, T), dtype=np.int64)
    y = np.zeros((batch, T), dtype=np.int64)
    m = np.zeros((batch, T), dtype=bool)
    mw = np.zeros((batch, T), dtype=bool)
    for i, (xi, yi, mi, mwi) in enumerate(eps):
        L = xi.shape[0]
        x[i, :L], y[i, :L], m[i, :L], mw[i, :L] = xi, yi, mi, mwi
    return x, y, m, mw
