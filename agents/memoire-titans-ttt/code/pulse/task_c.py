"""Tâche C : comptage mod 10 — différente de A (langue) et de B (rappel associatif).

Entrée : un chiffre cible ``d`` (0-9), puis 12 chiffres tirés au hasard, puis un
marqueur. Cible : le nombre de fois où ``d`` apparaît dans les 12 chiffres,
modulo 10. La perte ne porte que sur la position de réponse.

Vocabulaire : chiffres 0-9, marqueur 10 → ``VOCAB_C = 11``.
"""
from __future__ import annotations

import numpy as np

QMARK = 10
VOCAB_C = 11
N_DIGITS = 12


def make_count_batch(gen: np.random.Generator, batch: int):
    d = gen.integers(0, 10, size=batch)
    digits = gen.integers(0, 10, size=(batch, N_DIGITS))
    target = ((digits == d[:, None]).sum(1) % 10).astype(np.int64)
    x = np.concatenate([d[:, None], digits, np.full((batch, 1), QMARK)], axis=1)
    seq = np.concatenate([x, target[:, None]], axis=1)
    xin, y = seq[:, :-1], seq[:, 1:]
    m = np.zeros_like(y, dtype=bool)
    m[:, seq.shape[1] - 2] = True          # position du marqueur -> réponse
    return xin, y, m


def make_count_eval(gen: np.random.Generator, batch: int):
    return make_count_batch(gen, batch)
