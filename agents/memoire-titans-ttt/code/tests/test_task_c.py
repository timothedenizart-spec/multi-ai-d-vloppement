"""Tests de la tâche C (comptage mod 10) et du tampon de la tâche B."""
from __future__ import annotations

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bench.retention3 import AssocBuffer  # noqa: E402
from pulse.assoc_data import N_PAIRS  # noqa: E402
from pulse.task_c import N_DIGITS, QMARK, VOCAB_C, make_count_batch  # noqa: E402


class TestTacheC(unittest.TestCase):
    def test_formes_et_masque(self):
        gen = np.random.default_rng(0)
        x, y, m = make_count_batch(gen, 16)
        self.assertEqual(x.shape, y.shape)
        self.assertEqual(x.shape[0], 16)
        self.assertEqual(x.shape[1], N_DIGITS + 2)  # cible + chiffres + marqueur
        self.assertEqual(int(m.sum()), 16)          # une seule position de réponse
        self.assertTrue((x[m] == QMARK).all())      # la réponse suit le marqueur
        self.assertTrue((x >= 0).all() and (x < VOCAB_C).all())
        self.assertTrue((y[m] >= 0).all() and (y[m] < 10).all())

    def test_cible_est_le_bon_comptage(self):
        gen = np.random.default_rng(1)
        x, y, m = make_count_batch(gen, 64)
        for i in range(x.shape[0]):
            d = int(x[i, 0])
            digits = x[i, 1: 1 + N_DIGITS]
            attendu = int((digits == d).sum() % 10)
            self.assertEqual(int(y[i, m[i]][0]), attendu)

    def test_deterministe_par_graine(self):
        a = make_count_batch(np.random.default_rng(7), 8)
        b = make_count_batch(np.random.default_rng(7), 8)
        for u, v in zip(a, b):
            self.assertTrue(np.array_equal(u, v))


class TestTamponTacheB(unittest.TestCase):
    def test_echantillons_et_taille(self):
        buf = AssocBuffer(4).fill(np.random.default_rng(0))
        self.assertEqual(len(buf.items), 4)
        x, y, m = buf.sample(3, np.random.default_rng(1))
        self.assertEqual(x.shape[0], 3)
        self.assertEqual(int(m.sum()), 3 * N_PAIRS)
        self.assertGreater(buf.nbytes, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
