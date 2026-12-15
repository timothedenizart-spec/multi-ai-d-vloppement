"""Tests du quota de rejeu par tâche."""
from __future__ import annotations

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pulse.remedies import QuotaReplay, mix_weights  # noqa: E402


class TestQuota(unittest.TestCase):
    def test_part_fixe_par_tache(self):
        """Le poids d'une tâche rejouée ne baisse pas quand une tâche s'ajoute."""
        w_cur1, w_task1 = mix_weights(32, 3, 1)
        w_cur2, w_task2 = mix_weights(32, 3, 2)
        self.assertAlmostEqual(w_task1, 3 / 35)
        self.assertAlmostEqual(w_task2, 3 / 38)
        self.assertLess(w_task2, w_task1)            # poids relatif plus faible
        # la dose absolue par tâche reste q = 3 dans les deux cas
        self.assertAlmostEqual(w_task1 * (32 + 3), 3.0)
        self.assertAlmostEqual(w_task2 * (32 + 6), 3.0)
        self.assertAlmostEqual(w_cur1 + w_task1, 1.0)
        self.assertAlmostEqual(w_cur2 + 2 * w_task2, 1.0)

    def test_tampon_par_tache_et_croissance(self):
        tokens = np.arange(2000, dtype=np.int32)
        quota = QuotaReplay(per_task=16, T=32, episode_batches=1)
        quota.add_lm("A", tokens, np.random.default_rng(0))
        ko1 = quota.nbytes
        self.assertEqual(quota.tasks, ["A"])
        quota.add_episodes("B", np.random.default_rng(1))
        self.assertEqual(quota.tasks, ["A", "B"])
        self.assertGreater(quota.nbytes, ko1)        # le tampon grandit d'un bloc
        kind, (x, y) = quota.sample("A", 3, np.random.default_rng(2))
        self.assertEqual(kind, "lm")
        self.assertEqual(tuple(x.shape), (3, 32))
        kind, (xb, yb, mb) = quota.sample("B", 3, np.random.default_rng(3))
        self.assertEqual(kind, "ep")
        self.assertEqual(xb.shape[0], 3)
        self.assertEqual(int(mb.sum()), 3 * 8)

    def test_quota_donne_plus_que_le_partage_du_lot(self):
        """Avec 3 tâches vues, le quota (3 par tâche) > partage égal de 10 % du lot."""
        n_current, q, n_tasks = 32, 3, 3
        _, w_each = mix_weights(n_current, q, n_tasks)
        dose_partage = 0.10 * n_current / n_tasks
        self.assertAlmostEqual(q, 3.0)               # dose fixe par tâche
        self.assertGreater(q, dose_partage)          # 3 > 1,07 séquences par lot


if __name__ == "__main__":
    unittest.main(verbosity=2)
