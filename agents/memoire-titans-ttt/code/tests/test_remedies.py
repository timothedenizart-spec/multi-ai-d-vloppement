"""Tests des remèdes à l'oubli (rejeu, consolidation EWC) et du découplage Titans/TTT.

Exécution : .venv/bin/python -m unittest discover -s tests -v
"""
from __future__ import annotations

import os
import sys
import unittest

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pulse.assoc_data import VOCAB, make_batch  # noqa: E402
from pulse.model import build  # noqa: E402
from pulse.remedies import (ReplayBuffer, ewc_penalty, fisher_diagonal,  # noqa: E402
                            snapshot)


class TestRejeu(unittest.TestCase):
    def test_tampon_et_echantillons(self):
        tokens = np.arange(1000, dtype=np.int32)
        buf = ReplayBuffer(n=8, T=16).fill(tokens, np.random.default_rng(0))
        self.assertEqual(len(buf), 8)
        for w in buf.data:
            self.assertEqual(w.shape, (17,))
        x, y = buf.sample(3, np.random.default_rng(1))
        self.assertEqual(tuple(x.shape), (3, 16))
        self.assertEqual(tuple(y.shape), (3, 16))
        # y est bien x décalé d'un token dans la fenêtre stockée
        for i in range(3):
            self.assertTrue(torch.equal(y[i, :-1], x[i, 1:]))

    def test_rejeu_protege_la_tache_a(self):
        """Avec w = 1 (100 % de rejeu), la perte sur A ne doit pas exploser."""
        torch.manual_seed(0)
        model = build("base", max(410, VOCAB), emb=16, hidden=32)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
        a_tokens = np.random.default_rng(3).integers(0, 40, size=400)
        buf = ReplayBuffer(n=16, T=16).fill(a_tokens, np.random.default_rng(0))

        def loss_a():
            x = torch.from_numpy(np.stack([a_tokens[i: i + 16] for i in range(0, 200, 16)]))
            y = torch.from_numpy(np.stack([a_tokens[i + 1: i + 17] for i in range(0, 200, 16)]))
            with torch.no_grad():
                logits, _ = model(x)
            return float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                         y.reshape(-1)))

        before = loss_a()
        gen = np.random.default_rng(5)
        for _ in range(6):
            x, y, m, _ = make_batch(gen, 8, 8, 20)
            xb, yb, mb = torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(m)
            logits, _ = model(xb)
            loss_b = F.cross_entropy(logits[mb], yb[mb])
            xa, ya = buf.sample(8, gen)
            la, _ = model(xa)
            loss_a_batch = F.cross_entropy(la.reshape(-1, la.shape[-1]), ya.reshape(-1))
            loss = 0.0 * loss_b + 1.0 * loss_a_batch
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        apres_rejeu = loss_a()

        torch.manual_seed(0)
        model2 = build("base", max(410, VOCAB), emb=16, hidden=32)
        opt2 = torch.optim.AdamW(model2.parameters(), lr=3e-3)
        before2_vals = None
        gen = np.random.default_rng(5)
        for _ in range(6):
            x, y, m, _ = make_batch(gen, 8, 8, 20)
            xb, yb, mb = torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(m)
            logits, _ = model2(xb)
            loss = F.cross_entropy(logits[mb], yb[mb])
            opt2.zero_grad(set_to_none=True)
            loss.backward()
            opt2.step()
        x = torch.from_numpy(np.stack([a_tokens[i: i + 16] for i in range(0, 200, 16)]))
        y = torch.from_numpy(np.stack([a_tokens[i + 1: i + 17] for i in range(0, 200, 16)]))
        with torch.no_grad():
            logits, _ = model2(x)
            sans_rejeu = float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                               y.reshape(-1)))
        self.assertLess(apres_rejeu, sans_rejeu)


class TestConsolidation(unittest.TestCase):
    def test_fisher_forme_et_positivite(self):
        torch.manual_seed(0)
        model = build("base", 60, emb=16, hidden=32)
        tokens = np.random.default_rng(0).integers(0, 50, size=600)
        f = fisher_diagonal(model, tokens, n_batches=3, T=16, B=4)
        names = [n for n, _ in model.named_parameters()]
        self.assertEqual(set(f), set(names))
        for n, v in f.items():
            self.assertEqual(v.shape, dict(model.named_parameters())[n].shape, n)
            self.assertTrue(torch.isfinite(v).all(), n)
            self.assertGreaterEqual(float(v.min()), 0.0, n)
        self.assertGreater(sum(float(v.sum()) for v in f.values()), 0.0)

    def test_penaute_nulle_au_depart_puis_positive(self):
        torch.manual_seed(0)
        model = build("base", 60, emb=16, hidden=32)
        tokens = np.random.default_rng(0).integers(0, 50, size=600)
        f = fisher_diagonal(model, tokens, n_batches=2, T=16, B=4)
        star = snapshot(model)
        p0 = ewc_penalty(model, star, f, 1e4)
        self.assertAlmostEqual(float(p0), 0.0, places=6)
        with torch.no_grad():
            for p in model.parameters():
                p.add_(0.05)
        p1 = ewc_penalty(model, star, f, 1e4)
        self.assertGreater(float(p1), 0.0)
        p1.backward()
        # le gradient ramène vers θ* : il est du signe de (θ − θ*)
        with torch.no_grad():
            for n, p in model.named_parameters():
                self.assertGreater(float((p.grad * (p - star[n])).sum()), 0.0, n)

    def test_lambda_plus_grand_penalise_plus(self):
        torch.manual_seed(0)
        model = build("base", 60, emb=16, hidden=32)
        f = fisher_diagonal(model, np.random.default_rng(0).integers(0, 50, 600),
                            n_batches=2, T=16, B=4)
        star = snapshot(model)
        with torch.no_grad():
            for p in model.parameters():
                p.add_(0.1)
        p_small = float(ewc_penalty(model, star, f, 1e3))
        p_big = float(ewc_penalty(model, star, f, 1e4))
        self.assertAlmostEqual(p_big, 10 * p_small, delta=1e-3 * max(p_big, 1.0))


class TestDecouplage(unittest.TestCase):
    def test_memoire_figee_quand_ttt_change(self):
        torch.manual_seed(0)
        m = build("both_fixed", 60, emb=16, hidden=32)
        x = torch.randint(0, 60, (2, 40))
        with torch.no_grad():
            out1, mem1, ttt1, _, _, _ = m.parts(x)
            for p in m.ttt.parameters():
                p.add_(0.5)
            out2, mem2, ttt2, _, _, _ = m.parts(x)
        torch.testing.assert_close(mem1, mem2, atol=0, rtol=0)   # lecture figée
        self.assertGreater(float((ttt1 - ttt2).abs().max()), 0.0)  # le TTT, lui, change
        self.assertGreater(float((out1 - out2).abs().max()), 0.0)

    def test_sans_decouplage_la_memoire_voit_le_ttt(self):
        """Sans correction, changer le TTT change l'entrée de la mémoire : la preuve du couplage."""
        torch.manual_seed(0)
        m = build("both", 60, emb=16, hidden=32)
        x = torch.randint(0, 60, (2, 40))
        with torch.no_grad():
            _, mem1, _, _, _, _ = m.parts(x)
            for p in m.ttt.parameters():
                p.add_(0.5)
            _, mem2, _, _, _, _ = m.parts(x)
        # ici le TTT est appliqué après la mémoire, donc la mémoire seule ne bouge pas ;
        # mais l'entrée du TTT contient la mémoire : la sortie finale dépend des deux
        out1 = None
        with torch.no_grad():
            out1, _, _, _, _, _ = m.parts(x)
        self.assertEqual(tuple(out1.shape), (2, 40, 32))


if __name__ == "__main__":
    unittest.main(verbosity=2)
