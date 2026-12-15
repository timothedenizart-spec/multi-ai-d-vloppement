"""Tests unitaires (unittest) du prototype P.U.L.E.S. mémoire/TTT.

Exécution : .venv/bin/python -m unittest discover -s tests -v
"""
from __future__ import annotations

import math
import os
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pulse.assoc_data import N_PAIRS, VOCAB, make_episode  # noqa: E402
from pulse.bpe import BPE  # noqa: E402
from pulse.model import GRULM, build, count_params  # noqa: E402
from pulse.titans import TitansMemory  # noqa: E402
from pulse.ttt import TTTAdapter  # noqa: E402


class TestTitans(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_ecriture_puis_lecture(self):
        """Après une écriture, M k doit s'aligner sur la valeur v."""
        mem = TitansMemory(8, d_k=4, d_v=4, variant="none", eta=0.5)
        h = torch.randn(2, 1, 8).repeat(1, 5, 1)  # même entrée à chaque pas
        y, st = mem(h)
        self.assertEqual(tuple(y.shape), (2, 5, 8))
        M = st["M"]
        k = torch.nn.functional.normalize(mem.Wk(h), dim=-1)[:, -1]
        v = mem.Wv(h)[:, -1]
        read = torch.einsum("bkv,bk->bv", M, k)
        cos = torch.nn.functional.cosine_similarity(read, v)
        self.assertGreater(float(cos.mean()), 0.5)

    def test_etat_transporte_egal_continu(self):
        """Traiter 2 blocs avec état == traiter le flux entier (Titans)."""
        mem = TitansMemory(8, d_k=4, d_v=4, variant="momentum", eta=0.1)
        h = torch.randn(1, 12, 8)
        y_full, st_full = mem(h)
        y1, s1 = mem(h[:, :6])
        y2, s2 = mem(h[:, 6:], s1)
        torch.testing.assert_close(y_full, torch.cat([y1, y2], dim=1), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(st_full["M"], s2["M"], atol=1e-5, rtol=1e-5)

    def test_porte_oublie_decroit(self):
        """Avec Wk=0 (aucune écriture), la porte d'oubli doit décroître M."""
        mem = TitansMemory(8, d_k=4, d_v=4, variant="gate", eta=0.5, gate_init=0.5)
        h = torch.randn(1, 3, 8)
        _, st = mem(h)
        n0 = float(st["M"].norm())
        self.assertGreater(n0, 0.0)
        with torch.no_grad():
            mem.Wk.weight.zero_()
            mem.Wv.weight.zero_()
        h2 = torch.randn(1, 4, 8)
        _, st2 = mem(h2, st)
        n1 = float(st2["M"].norm())
        alpha = float(torch.sigmoid(mem.Wf.bias).mean())
        attendu = n0 * alpha ** 4
        self.assertLess(n1, n0)
        self.assertAlmostEqual(n1, attendu, delta=0.25 * max(attendu, 1e-6))

    def test_momentum_change_la_trajectoire(self):
        torch.manual_seed(1)
        a = TitansMemory(8, d_k=4, d_v=4, variant="none", eta=0.1)
        b = TitansMemory(8, d_k=4, d_v=4, variant="momentum", eta=0.1, mu=0.9)
        b.load_state_dict(a.state_dict(), strict=False)
        h = torch.randn(2, 10, 8)
        _, sa = a(h)
        _, sb = b(h)
        self.assertGreater(float((sa["M"] - sb["M"]).abs().max().detach()), 1e-4)

    def test_independance_du_batch(self):
        for variant in ("none", "momentum", "gate"):
            mem = TitansMemory(8, d_k=4, d_v=4, variant=variant, eta=0.1)
            h = torch.randn(3, 9, 8)
            y, _ = mem(h)
            y0, _ = mem(h[:1])
            torch.testing.assert_close(y[0], y0[0], atol=1e-5, rtol=1e-5)

    def test_gradient_atteint_tous_les_parametres(self):
        mem = TitansMemory(8, d_k=4, d_v=4, variant="momentum", eta=0.1)
        y, _ = mem(torch.randn(2, 6, 8))
        y.sum().backward()
        for n, p in mem.named_parameters():
            self.assertIsNotNone(p.grad, n)
            self.assertGreater(float(p.grad.abs().sum()), 0.0, n)


class TestTTT(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_pas_de_fuite_du_futur(self):
        """Changer les tokens >= p ne doit pas changer les sorties < p."""
        m = GRULM(60, emb=16, hidden=32, use_ttt=True, ttt_block=8, ttt_inner=2)
        x = torch.randint(0, 60, (2, 40))
        x2 = x.clone()
        p = 21
        x2[:, p:] = torch.randint(0, 60, (2, 40 - p))
        with torch.no_grad():
            h1, hn1 = m.gru(m.emb(x))
            h2, _ = m.gru(m.emb(x2))
            y1, _ = m.ttt(h1)
            y2, _ = m.ttt(h2)
        torch.testing.assert_close(h1[:, :p], h2[:, :p], atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(y1[:, :p], y2[:, :p], atol=1e-6, rtol=1e-6)
        self.assertGreater(float((y1[:, p:] - y2[:, p:]).abs().max()), 1e-5)

    def test_formes_et_gradient(self):
        m = TTTAdapter(32, rank=8, block=8, n_inner=2)
        h = torch.randn(2, 20, 32, requires_grad=True)
        y, V = m(h)
        self.assertEqual(tuple(y.shape), (2, 20, 32))
        self.assertEqual(tuple(V.shape), (2, 8, 32))
        y.sum().backward()
        self.assertGreater(float(m.U.grad.abs().sum()), 0.0)
        self.assertGreater(float(h.grad.abs().sum()), 0.0)

    def test_poids_rapides_apprennent(self):
        """Sur une structure répétée, V doit devenir non nul (apprentissage en ligne)."""
        m = TTTAdapter(16, rank=4, block=4, n_inner=2, lr=0.1)
        h = torch.randn(1, 64, 16)
        with torch.no_grad():
            _, V = m(h)
        self.assertGreater(float(V.norm()), 1e-6)


class TestSocleEtDonnees(unittest.TestCase):
    def test_formes_et_etat_modele(self):
        for arm in ("base", "titans", "ttt", "both"):
            m = build(arm, 50, emb=16, hidden=32)
            x = torch.randint(0, 50, (3, 17))
            logits, st = m(x)
            self.assertEqual(tuple(logits.shape), (3, 17, 50))
            self.assertTrue(torch.isfinite(logits).all())
            logits2, st2 = m(x, st)
            self.assertEqual(tuple(logits2.shape), (3, 17, 50))

    def test_parametres_par_bras(self):
        p = {a: count_params(build(a, 410)) for a in ("base", "titans", "ttt", "both")}
        self.assertLess(p["titans"], p["both"])
        self.assertLess(p["ttt"], p["both"])
        for a in ("titans", "ttt", "both"):
            self.assertGreater(p[a], p["base"])
            self.assertLess(abs(p[a] - p["base"]) / p["base"], 0.20)

    def test_bpe_et_table_caracteres(self):
        b = BPE().train("le chat est un chat. Le chat dort. " * 50, n_merges=30)
        ids = b.encode("le chat")
        self.assertTrue(all(0 <= i < len(b.vocab) for i in ids))
        self.assertIn(" ", b.vocab)
        n_chars = np.array([max(len(t.replace("</w>", "")), 1) for t in b.vocab])
        chars = float(n_chars[ids].sum())
        self.assertGreaterEqual(chars, 7.0)  # "le chat" = 7 caractères

    def test_episode_assoc_coherent(self):
        gen = np.random.default_rng(0)
        x, y, m, mw = make_episode(gen, 12)
        self.assertEqual(x.shape, y.shape)
        self.assertEqual(int(m.sum()), N_PAIRS)
        self.assertTrue((x >= 0).all() and (x < VOCAB).all())
        self.assertTrue((y[m] >= 48).all() and (y[m] < 96).all())
        # chaque cible est bien une valeur et la position précédente est une clé
        for p in np.flatnonzero(m):
            self.assertTrue(0 <= x[p] < 48)

    def test_bpc_uniforme(self):
        """Une prédiction uniforme sur V tokens donne log2(V) bits par caractère."""
        V = 32
        logits = torch.zeros(4, V)
        y = torch.randint(0, V, (4,))
        nll = torch.nn.functional.cross_entropy(logits, y, reduction="none")
        bpc = float(nll.mean()) / math.log(2)
        self.assertAlmostEqual(bpc, math.log2(V), places=4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
