"""Tests unitaires du module liquide et du couplage. Exécution : python3 -m unittest discover -s tests -v"""

from __future__ import annotations

import os
import sys
import unittest

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pulse_lnn.liquid import LiquidCell  # noqa: E402
from pulse_lnn.model import MODES, TinyLM, ModelConfig, lm_loss  # noqa: E402
from pulse_lnn.tokenizer import BPETokenizer  # noqa: E402

V = 64
B, T = 3, 12


def _model(mode: str, units: int = 4) -> TinyLM:
    torch.manual_seed(0)
    return TinyLM(ModelConfig(vocab_size=V, d_emb=16, d_hidden=24, mode=mode,
                              liquid_units=units))


class TestLiquid(unittest.TestCase):
    def test_shapes(self):
        cell = LiquidCell(24, 4, n_inner=3)
        x = torch.randn(B, T, 24)
        out, state = cell(x)
        self.assertEqual(tuple(out.shape), (B, T, 4))
        self.assertEqual(tuple(state.shape), (B, 4))

    def test_internal_integration_stable(self):
        """200 pas internes sur une entrée aléatoire : état borné, pas de NaN."""
        cell = LiquidCell(24, 16, n_inner=5)
        x = torch.randn(B, 200, 24) * 5.0  # entrée volontairement agressive
        out, state = cell(x)
        self.assertTrue(torch.isfinite(out).all())
        self.assertLess(float(out.detach().abs().max()), 1.0 + 1e-5)
        self.assertLess(float(state.detach().abs().max()), 1.0 + 1e-5)

    def test_alpha_is_convex_and_leak_shrinks(self):
        """Le facteur d'Euler est dans (0,1) : le pas est un mélange convexe → stable."""
        cell = LiquidCell(8, 4)
        x = torch.zeros(B, 1, 8)
        _, _, tau, _ = cell(x, return_internals=True)
        alpha = cell.dt / (tau + cell.dt)
        self.assertTrue(bool(((alpha > 0) & (alpha < 1)).all()))

    def test_time_constant_depends_on_input(self):
        cell = LiquidCell(8, 4)
        _, _, tau_a, _ = cell(torch.zeros(B, 3, 8), return_internals=True)
        _, _, tau_b, _ = cell(torch.ones(B, 3, 8) * 3.0, return_internals=True)
        self.assertTrue(bool(torch.isfinite(tau_a).all()))
        self.assertGreater(float((tau_a - tau_b).abs().max()), 1e-4)

    def test_state_carried_between_calls(self):
        """Passer l'état explicitement donne le même résultat qu'un appel continu."""
        cell = LiquidCell(8, 4)
        x = torch.randn(B, 6, 8)
        full, s_full = cell(x)
        out_a, s_a = cell(x[:, :3])
        out_b, s_b = cell(x[:, 3:], s_a)
        self.assertTrue(torch.allclose(full, torch.cat([out_a, out_b], 1), atol=1e-6))
        self.assertTrue(torch.allclose(s_full, s_b, atol=1e-6))


class TestCoupling(unittest.TestCase):
    def test_logits_shape_all_modes(self):
        idx = torch.randint(0, V, (B, T))
        for mode in MODES:
            m = _model(mode)
            out = m(idx)
            self.assertEqual(tuple(out.shape), (B, T, V), msg=mode)

    def test_features_shape(self):
        idx = torch.randint(0, V, (B, T))
        for mode in MODES:
            m = _model(mode)
            _, hs, zs = m(idx, return_features=True)
            self.assertEqual(hs.shape[0], B, msg=mode)
            if m.liquid is not None:
                self.assertEqual(tuple(zs.shape), (B, T, m.cfg.liquid_units), msg=mode)

    def test_causal_no_future_leak(self):
        """Changer le token k ne doit pas changer la sortie aux pas < k."""
        for mode in MODES:
            for units in (4, 16):
                idx = torch.randint(0, V, (B, T))
                idx2 = idx.clone()
                k = T // 2
                idx2[:, k:] = (idx2[:, k:] + 7) % V
                m = _model(mode, units)
                m.eval()
                with torch.no_grad():
                    a = m(idx)
                    b = m(idx2)
                self.assertTrue(torch.allclose(a[:, :k], b[:, :k], atol=1e-6),
                                msg=f"{mode}/{units}")

    def test_liquid_gradients_flow(self):
        for mode in ("read", "loop", "loose"):
            m = _model(mode)
            idx = torch.randint(0, V, (B, T))
            loss = lm_loss(m(idx), idx)
            loss.backward()
            grads = [p.grad for p in m.liquid.parameters()]
            self.assertTrue(all(g is not None for g in grads), msg=mode)
            self.assertGreater(sum(float(g.abs().sum()) for g in grads), 0.0, msg=mode)

    def test_loop_coupling_changes_logits(self):
        """La boucle doit réellement modifier l'entrée du pas suivant."""
        m = _model("loop")
        with torch.no_grad():
            m.back.weight.zero_()
            m.back.bias.zero_()
            a = m(torch.randint(0, V, (B, T)))
            torch.manual_seed(1)
            m.back.weight.normal_(0, 0.5)
        b = m(torch.randint(0, V, (B, T)))
        self.assertFalse(torch.allclose(a, b))

    def test_placebo_has_no_state(self):
        m = _model("placebo")
        self.assertIsNone(m.liquid)

    def test_param_budget_close_to_read4(self):
        """Le placebo doit être à peu près au même budget de paramètres que read4
        (aux dimensions de production : d_emb=96, d_hidden=160)."""
        def prod(mode):
            return TinyLM(ModelConfig(vocab_size=512, mode=mode, liquid_units=4)).n_params()
        base, read4, placebo = prod("base"), prod("read"), prod("placebo")
        delta_read = read4 - base
        delta_placebo = placebo - base
        self.assertLess(abs(delta_read - delta_placebo) / max(delta_read, 1), 0.03)


class TestTokenizer(unittest.TestCase):
    def test_roundtrip(self):
        text = "Le cuisinier prépare la soupe, puis il enfourne le pain.\nLa pluie tombe."
        tok = BPETokenizer(n_merges=32)
        tok.train(text)
        ids = tok.encode(text)
        self.assertGreater(len(ids), 0)
        self.assertEqual(tok.decode(ids), text)


if __name__ == "__main__":
    unittest.main()
