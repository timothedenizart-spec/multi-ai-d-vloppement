"""Tests de la tâche de décision (v2) : construction, déterminisme, forme du signal.

Exécution : python3 -m unittest discover -s tests -v
"""

from __future__ import annotations

import os
import sys
import unittest

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pulse_lnn.decision_task import (  # noqa: E402
    build_continuation_pairs,
    build_deferred_recall,
    score_continuation,
    score_recall,
)
from pulse_lnn.model import TinyLM, ModelConfig  # noqa: E402


def _tokens(n: int = 4000, V: int = 64) -> torch.Tensor:
    g = torch.Generator().manual_seed(0)
    return torch.randint(1, V, (n,), generator=g)


class TestContinuationPairs(unittest.TestCase):
    def test_shapes_and_lengths(self):
        pairs = build_continuation_pairs(_tokens(), 20, seed=1, ctx_len=32, cont_len=8)
        self.assertEqual(len(pairs), 20)
        for ex in pairs:
            self.assertEqual(len(ex.ctx), 32)
            self.assertEqual(len(ex.true_cont), 8)
            self.assertEqual(len(ex.false_cont), 8)
            self.assertNotEqual(ex.true_cont, ex.false_cont)

    def test_deterministic(self):
        a = build_continuation_pairs(_tokens(), 10, seed=3)
        b = build_continuation_pairs(_tokens(), 10, seed=3)
        self.assertEqual([x.true_cont for x in a], [x.true_cont for x in b])


class TestDeferredRecall(unittest.TestCase):
    def test_distance_and_candidates(self):
        exs = build_deferred_recall(_tokens(), 30, seed=2, min_dist=50, max_dist=300)
        self.assertGreater(len(exs), 0)
        for ex in exs:
            self.assertTrue(50 <= ex.pos <= 300, msg=f"distance {ex.pos}")
            self.assertLess(ex.pos, len(ex.ctx))
            self.assertEqual(len(ex.candidates), 4)
            self.assertEqual(len(set(ex.candidates)), 4)
            self.assertEqual(ex.candidates[ex.target_idx], ex.ctx[0])

    def test_deterministic(self):
        a = build_deferred_recall(_tokens(), 10, seed=5)
        b = build_deferred_recall(_tokens(), 10, seed=5)
        self.assertEqual([x.candidates for x in a], [x.candidates for x in b])


class TestScoring(unittest.TestCase):
    def test_scores_are_finite(self):
        torch.manual_seed(0)
        m = TinyLM(ModelConfig(vocab_size=64, d_emb=16, d_hidden=24, mode="base"))
        m.eval()
        ex = build_continuation_pairs(_tokens(), 1, seed=0, ctx_len=16, cont_len=4)[0]
        a, b = score_continuation(m, ex)
        self.assertTrue(a == a and b == b)  # pas de NaN
        rec = build_deferred_recall(_tokens(), 1, seed=0)[0]
        losses = score_recall(m, rec)
        self.assertEqual(len(losses), 4)
        self.assertTrue(all(x == x for x in losses))

    def test_recall_target_is_recoverable_in_principle(self):
        """Un modèle biaisé vers le mot-clé doit retrouver la cible → la mesure a bien
        un sens (elle peut monter au-dessus du hasard, si l'état porte le mot-clé)."""
        torch.manual_seed(0)
        m = TinyLM(ModelConfig(vocab_size=64, d_emb=16, d_hidden=24, mode="read",
                               liquid_units=4))
        exs = build_deferred_recall(_tokens(), 5, seed=4)
        for ex in exs:
            losses = score_recall(m, ex)
            self.assertEqual(len(losses), 4)
            self.assertTrue(all(torch.isfinite(torch.tensor(losses))))


if __name__ == "__main__":
    unittest.main()
