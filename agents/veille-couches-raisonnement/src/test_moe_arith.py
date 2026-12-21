"""Tests d'arithmétique et de routage du MoE fin top-1 (`MoEBridge`).

Prouve, par le calcul et par des tests exécutés sur le module réel :
  1. le nombre de paramètres (93 700 p) et le décompte des MACs/jeton (37 104) ;
  2. que le routage est un vrai top-1 dur : un seul expert routé contribue par jeton,
     la sortie est la concaténation des sorties d'experts (partagé + 1 expert routé
     multiplié par sa probabilité), pas un mélange de poids ;
  3. que les experts non sélectionnés ne reçoivent ni sortie ni gradient ;
  4. que la porte multiplie bien la somme (partagé + routé) et que l'aux Switch vaut 1
     quand charge et probabilités sont uniformes ;
  5. que top_k=2 est refusé (le module est top-1 uniquement).

Lancer : python src/test_moe_arith.py
"""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from proto_moe import MoEBridge  # noqa: E402

D, H, E = 48, 192, 4
N_TOK = 128


def make_bridge(seed: int = 0) -> MoEBridge:
    torch.manual_seed(seed)
    return MoEBridge(D, hidden=H, n_experts=E, top_k=1)


class TestMoEArithmetic(unittest.TestCase):
    def test_param_count_matches_hand_arithmetic(self):
        m = make_bridge()
        counts = {n: p.numel() for n, p in m.named_parameters()}
        # par module : norm 2*48 ; Linear 48->192 : 48*192+192 = 9 408 ; 192->48 : 192*48+48 = 9 264
        self.assertEqual(counts["norm.weight"] + counts["norm.bias"], 2 * D)
        self.assertEqual(counts["shared_inp.weight"] + counts["shared_inp.bias"], D * H + H)
        self.assertEqual(counts["shared_out.weight"] + counts["shared_out.bias"], H * D + D)
        for e in range(E):
            self.assertEqual(counts[f"experts_inp.{e}.weight"] + counts[f"experts_inp.{e}.bias"], D * H + H)
            self.assertEqual(counts[f"experts_out.{e}.weight"] + counts[f"experts_out.{e}.bias"], H * D + D)
        self.assertEqual(counts["router.weight"] + counts["router.bias"], D * E + E)
        self.assertEqual(counts["gate"], D)
        hand = (2 * D                       # LayerNorm
                + 1 * (D * H + H) + 1 * (H * D + D)        # partagé
                + E * (D * H + H) + E * (H * D + D)        # 4 experts
                + (D * E + E) + D)                         # routeur + porte
        self.assertEqual(hand, 93700)
        self.assertEqual(int(sum(p.numel() for p in m.parameters())), hand)
        # contrôle de capacité dense : DenseBridgeMLP(hidden) = 97*hidden + 192 p (norm 96 + 2 Linear + porte 48)
        self.assertEqual(97 * 964 + 192, 93700)   # même nombre de paramètres que le MoE
        self.assertEqual(97 * 384 + 192, 37440)   # pont dense 384 de référence

    def test_macs_per_token_top1_and_linear_hooks(self):
        m = make_bridge()
        x = torch.randn(1, N_TOK, D)
        macs = {}

        def hook(name):
            def fn(mod, inp, out):
                tok = inp[0].numel() // inp[0].shape[-1]
                macs[name] = macs.get(name, 0) + tok * mod.in_features * mod.out_features
            return fn

        handles = [mod.register_forward_hook(hook(n)) for n, mod in m.named_modules()
                   if isinstance(mod, torch.nn.Linear)]
        m.eval()
        with torch.no_grad():
            out = m(x)
        for h in handles:
            h.remove()
        per_tok = {k: v / N_TOK for k, v in macs.items()}
        # chaque jeton passe dans le partagé + exactement un expert routé + le routeur
        for e in range(E):
            self.assertAlmostEqual(
                per_tok.get(f"experts_inp.{e}", 0.0) + per_tok.get(f"experts_out.{e}", 0.0),
                2 * D * H * (out["top_idx"] == e).float().mean().item(), places=4)
        expert_total = sum(v for k, v in per_tok.items() if k.startswith("experts_"))
        self.assertAlmostEqual(expert_total, 2 * D * H, places=4)       # 18 432 MACs, un seul expert par jeton
        self.assertAlmostEqual(per_tok["shared_inp"] + per_tok["shared_out"], 2 * D * H, places=4)
        self.assertAlmostEqual(per_tok["router"], D * E, places=6)      # 192
        linear = sum(per_tok.values())
        self.assertAlmostEqual(linear, 2 * D * H + 2 * D * H + D * E, places=4)  # 37 056
        total = linear + D                                              # + porte 48
        self.assertAlmostEqual(total, 37104.0, places=4)
        # contrôles denses : 2*48*hidden MACs (+ porte 48 pour la version pont)
        self.assertAlmostEqual(2 * D * 384, 36864.0)
        self.assertAlmostEqual(2 * D * 964, 92544.0)

    def test_top1_hard_routing_is_output_combination(self):
        m = make_bridge(seed=1)
        m.eval()
        torch.manual_seed(7)
        h = torch.randn(2, 17, D)
        with torch.no_grad():
            out = m(h)
            b, length, _ = h.shape
            flat = m.norm(h).reshape(b * length, D)
            probs = F.softmax(m.router(flat), dim=-1)
            top_p, top_i = probs.max(dim=-1)
            # un seul indice par jeton, identique à probs.max
            self.assertTrue(torch.equal(top_i, out["top_idx"].reshape(-1)))
            self.assertTrue(torch.allclose(top_p, out["top_probs"].reshape(-1)))
            self.assertTrue(torch.all((top_i >= 0) & (top_i < E)))
            self.assertEqual(int(F.one_hot(top_i, E).sum(dim=-1).min()), 1)
            self.assertEqual(int(F.one_hot(top_i, E).sum(dim=-1).max()), 1)
            # sortie recalculée à la main : partagé + p(top1) * expert(top1) UNIQUEMENT
            shared = m.shared_out(F.gelu(m.shared_inp(flat)))
            expected = torch.zeros_like(shared)
            for e in range(E):
                sel = top_i == e
                if sel.any():
                    xe = flat[sel]
                    ye = m.experts_out[e](F.gelu(m.experts_inp[e](xe)))
                    ye = ye * top_p[sel].unsqueeze(-1)
                    expected[sel] = ye
            expected = (m.gate * (shared + expected)).reshape(b, length, D)
            self.assertTrue(torch.allclose(out["delta"], expected, atol=1e-6, rtol=1e-6))
            # ce n'est PAS un mélange doux des 4 experts (somme sur tous les experts)
            soft = torch.zeros_like(shared)
            for e in range(E):
                ye = m.experts_out[e](F.gelu(m.experts_inp[e](flat)))
                soft = soft + probs[:, e].unsqueeze(-1) * ye
            soft_delta = (m.gate * (shared + soft)).reshape(b, length, D)
            self.assertGreater((soft_delta - out["delta"]).abs().max().item(), 1e-3)
            # ni une moyenne des poids : MLP dense avec W_moy = sum_k p_k W_k
            w_in = torch.zeros(b * length, H, D)
            b_in = torch.zeros(b * length, H)
            w_out = torch.zeros(b * length, D, H)
            b_out = torch.zeros(b * length, D)
            for e in range(E):
                pe = probs[:, e].view(-1, 1, 1)
                w_in = w_in + pe * m.experts_inp[e].weight.unsqueeze(0)
                b_in = b_in + probs[:, e].unsqueeze(-1) * m.experts_inp[e].bias.unsqueeze(0)
                w_out = w_out + pe * m.experts_out[e].weight.unsqueeze(0)
                b_out = b_out + probs[:, e].unsqueeze(-1) * m.experts_out[e].bias.unsqueeze(0)
            z = torch.bmm(w_in, flat.unsqueeze(-1)).squeeze(-1) + b_in
            y_avg = torch.bmm(w_out, F.gelu(z).unsqueeze(-1)).squeeze(-1) + b_out
            avg_delta = (m.gate * (shared + y_avg)).reshape(b, length, D)
            self.assertGreater((avg_delta - out["delta"]).abs().max().item(), 1e-3)

    def test_only_selected_expert_contributes_and_gets_gradient(self):
        m = make_bridge(seed=2)
        m.eval()
        torch.manual_seed(11)
        h = torch.randn(1, N_TOK, D)
        with torch.no_grad():
            out = m(h)
            top_i = out["top_idx"].reshape(-1)
            delta0 = out["delta"].clone()
        # tous les experts sont utilisés au moins une fois sur 128 jetons
        used = sorted(set(top_i.tolist()))
        self.assertEqual(used, list(range(E)))
        # perturbation d'un expert non sélectionné pour le jeton 0 : sortie du jeton 0 inchangée
        choice = 0
        sel = int(top_i[choice])
        for e in range(E):
            if e == sel:
                continue
            with torch.no_grad():
                old = m.experts_out[e].bias.clone()
                m.experts_out[e].bias.add_(5.0)
                out2 = m(h)
                m.experts_out[e].bias.copy_(old)
            self.assertTrue(torch.equal(out2["delta"][0, choice], delta0[0, choice]))
            self.assertFalse(torch.allclose(out2["delta"], delta0))
        # idem pour l'entrée : perturber experts_inp[e] ne change pas le jeton 0
        for e in range(E):
            if e == sel:
                continue
            with torch.no_grad():
                old = m.experts_inp[e].bias.clone()
                m.experts_inp[e].bias.add_(5.0)
                out2 = m(h)
                m.experts_inp[e].bias.copy_(old)
            self.assertTrue(torch.equal(out2["delta"][0, choice], delta0[0, choice]))
        # gradient d'un scalaire pris au jeton 0 : seul l'expert sélectionné reçoit du gradient
        m.zero_grad(set_to_none=True)
        m(h)["delta"][0, choice].sum().backward()
        for e in range(E):
            gi = m.experts_inp[e].weight.grad
            go = m.experts_out[e].weight.grad
            if e == sel:
                self.assertIsNotNone(gi)
                self.assertGreater(gi.abs().sum().item(), 0.0)
                self.assertGreater(go.abs().sum().item(), 0.0)
            else:
                self.assertTrue(gi is None or gi.abs().sum().item() == 0.0)
                self.assertTrue(go is None or go.abs().sum().item() == 0.0)

    def test_gate_and_aux_loss(self):
        m = make_bridge(seed=3)
        m.eval()
        h = torch.randn(2, 32, D)
        with torch.no_grad():
            out = m(h)
            # porte : delta = gate * (partagé + routé) ; gate=0 => delta=0
            old = m.gate.detach().clone()
            m.gate.zero_()
            out0 = m(h)
            m.gate.fill_(1.0)
            out1 = m(h)
            m.gate.copy_(old)
            self.assertEqual(float(out0["delta"].abs().max()), 0.0)
            self.assertTrue(torch.allclose(out1["delta"] * old, out["delta"], atol=1e-6))
            # aux Switch : E * sum_e f_e P_e >= 1, = 1 si charge et probas uniformes
            self.assertGreaterEqual(float(out["aux"]), 1.0 - 1e-6)
            f = F.one_hot(out["top_idx"].reshape(-1), E).float().mean(dim=0)
            P = F.softmax(m.router(m.norm(h).reshape(-1, D)), dim=-1).mean(dim=0)
            self.assertAlmostEqual(float(out["aux"]), float(E * (f * P).sum()), places=6)
            uni = torch.full((E,), 1.0 / E)
            self.assertAlmostEqual(float(E * (uni * uni).sum()), 1.0, places=6)

    def test_topk_other_than_1_rejected(self):
        with self.assertRaises(ValueError):
            MoEBridge(D, hidden=H, n_experts=E, top_k=2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
