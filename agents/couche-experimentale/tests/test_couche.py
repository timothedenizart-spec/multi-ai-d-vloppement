"""Tests unitaires de la couche expérimentale sur v7.

Vérifie :
  1. drapeau désactivé -> v7 inchangé (bit à bit, params 642 978) ;
  2. porte à zéro -> sortie identique au bit près à v7 (octets des logits égaux) ;
  3. porte non nulle -> la sortie change ;
  4. params / MACs par jeton (couche active et inactive) ;
  5. NAB : top-k exact, gradient nul hors neurones sélectionnés, causalité par position ;
  6. compatibilité deux phases : phase 1 conjointe (socle + couche), phase 2 gelée
     (socle inchangé au bit près, couche entraînable) ;
  7. state_dict aller-retour strict ;
  8. emplacements déclarés (sursaut, vital, head, memoire_rapide) non branchés.
CPU léger : quelques forward/backward sur petits lots, pas d'entraînement long.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
AGENT = HERE.parent
SRC = AGENT / "src"
for p in (SRC, AGENT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from common import make_cfg, resolve_work_root  # noqa: E402
from couche import (  # noqa: E402
    NABLayer, PulseV7Couche, build_layer,
)
from pulse.langue import build_model  # noqa: E402
from pulse.tokenizer import TokenizedCorpus, token_batch  # noqa: E402
from v7_arms import PulseConfirm, DEFAULT_ARM  # noqa: E402
from v7_model import PulseV7  # noqa: E402

torch.set_num_threads(1)
WORK_ROOT = resolve_work_root()
DATA = TokenizedCorpus.load(WORK_ROOT / "e10_tok.pt")


def load_base(seed: int = 0):
    payload = torch.load(WORK_ROOT / "base" / f"base_s{seed}.pt", map_location="cpu",
                         weights_only=False)
    cfg = make_cfg(seed, max_steps=2800)
    base = build_model(cfg)
    base.load_state_dict(payload["model"], strict=True)
    base.eval()
    return base


def _bits_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    return bool(torch.equal(a.contiguous().view(torch.int32),
                            b.contiguous().view(torch.int32)))


def test_flag_off_is_v7_bit_exact():
    base1, base2 = load_base(0), load_base(0)
    torch.manual_seed(0)
    ctrl = PulseConfirm(base1, arm="ls005")
    ctrl.eval()
    torch.manual_seed(0)
    model = PulseV7Couche(base2, arm=DEFAULT_ARM, layer="none")
    model.eval()
    x, _, _ = token_batch(DATA, 2, 32, 3601, seed=0)
    with torch.no_grad():
        lc = ctrl(x)["logits"]
        lm = model(x)["logits"]
    assert _bits_equal(lc, lm), "drapeau off : logits différents de v7"
    counts = model.param_counts()
    assert counts == {"base": 605_538, "bridge": 37_440, "layer": 0, "total": 642_978}, counts
    assert model.label_smoothing == 0.05 == ctrl.label_smoothing


def test_default_v7_class_identical():
    # PulseV7(d_mlp384) par defaut = ls005 : même sortie que PulseConfirm(ls005).
    base1, base2 = load_base(0), load_base(0)
    torch.manual_seed(0)
    m_conf = PulseV7Couche(base1, layer="none").v7
    torch.manual_seed(0)
    m_v7 = PulseV7(base2, variant="d_mlp384", label_smoothing=0.05)
    m_conf.eval(); m_v7.eval()
    x, _, _ = token_batch(DATA, 2, 32, 3601, seed=0)
    with torch.no_grad():
        assert _bits_equal(m_conf(x)["logits"], m_v7(x)["logits"])


def test_zero_gate_bit_exact_and_nonzero_changes():
    ctrl = PulseV7Couche(load_base(0), layer="none", init_seed=7)
    arm = PulseV7Couche(load_base(0), layer="nab", layer_kwargs={"n_neurons": 64, "top_k": 16},
                        init_seed=7)
    ctrl.eval(); arm.eval()
    # La porte est exactement zéro.
    assert torch.count_nonzero(arm.layer.gate) == 0
    assert arm.gates_info()["layer_gate_is_zero"] is True
    # Même pont v7 dans le contrôle et le bras (init identique).
    for (k1, p1), (k2, p2) in zip(ctrl.v7.mlp.state_dict().items(),
                                  arm.v7.mlp.state_dict().items()):
        assert k1 == k2 and _bits_equal(p1, p2), f"pont différent : {k1}"
    x, _, _ = token_batch(DATA, 2, 32, 3601, seed=0)
    with torch.no_grad():
        lc = ctrl(x)["logits"]
        la = arm(x)["logits"]
    assert _bits_equal(lc, la), "porte zéro : logits différents au bit près de v7"
    assert float((lc - la).abs().max()) == 0.0
    # Porte non nulle : la sortie doit changer.
    with torch.no_grad():
        arm.layer.gate.fill_(0.05)
        la2 = arm(x)["logits"]
    assert float((lc - la2).abs().max()) > 0.0, "porte non nulle sans effet"


def test_params_and_macs():
    off = PulseV7Couche(load_base(0), layer="none", init_seed=0)
    cost_off = off.macs_per_token()
    assert cost_off["layer_macs"] == 0.0
    assert cost_off["total_macs_per_token"] == 634_819.5
    assert abs(cost_off["ratio_vs_v7"] - 1.0) < 1e-12

    on = PulseV7Couche(load_base(0), layer="nab", init_seed=0)
    counts = on.param_counts()
    assert counts["base"] == 605_538, counts
    assert counts["bridge"] == 37_440, counts
    assert counts["layer"] == 74_944, counts
    assert counts["total"] == 642_978 + 74_944 == 717_922, counts
    assert sum(p.numel() for p in on.parameters()) == counts["total"]
    cost = on.macs_per_token()
    assert cost["bridge_macs"] == 36_864.0
    assert cost["layer_macs"] == 36_864.0
    assert cost["layer_cost"]["macs_detail"] == {
        "router": 24_576, "selected_input": 6_144, "selected_output": 6_144}
    assert cost["total_macs_per_token"] == 671_683.5
    assert abs(cost["ratio_vs_v7"] - 671_683.5 / 634_819.5) < 1e-12
    assert abs(cost["ratio_vs_v7"] - 1.05810) < 1e-4
    # Convention : hors biais/norm/activation/softmax/top-k.
    assert on.layer.cost()["params"] == 74_944


def test_nab_topk_gradient_causality():
    torch.manual_seed(0)
    layer = NABLayer(d_model=48, n_neurons=64, top_k=16)
    h = torch.randn(3, 5, 48)
    out = layer(h)
    assert out["delta"].shape == (3, 5, 48)
    assert out["idx"].shape == (15, 16)
    for row in out["idx"]:
        assert int(torch.unique(row).numel()) == 16
    assert torch.isfinite(out["delta"]).all()
    assert torch.isfinite(out["aux"])
    assert 0.25 < float(out["aux"].detach()) < 4.0

    # Avec porte non nulle : gradient tâche nul hors neurones sélectionnés.
    with torch.no_grad():
        layer.gate.fill_(0.1)
    layer.zero_grad(set_to_none=True)
    out = layer(h)
    out["delta"].pow(2).mean().backward()
    selected = torch.unique(out["idx"]).long()
    mask = torch.zeros(64, dtype=torch.bool)
    mask[selected] = True
    assert layer.u.weight.grad[~mask].abs().sum() == 0.0
    assert layer.u.bias.grad[~mask].abs().sum() == 0.0
    assert layer.v_weight.grad[~mask].abs().sum() == 0.0
    assert layer.u.weight.grad[mask].abs().sum() > 0.0
    assert layer.v_weight.grad[mask].abs().sum() > 0.0
    assert layer.router.weight.grad is not None

    # Causalité par position : modifier le dernier jeton ne change pas les positions avant.
    with torch.no_grad():
        h2 = h.clone()
        h2[:, -1] += 1.0
        d1 = layer(h)["delta"]
        d2 = layer(h2)["delta"]
    assert torch.equal(d1[:, :-1], d2[:, :-1]), "fuite entre positions dans la couche"


def test_phase1_joint_phase2_frozen():
    torch.manual_seed(0)
    model = PulseV7Couche(load_base(0), layer="nab",
                          layer_kwargs={"n_neurons": 64, "top_k": 16}, init_seed=0)
    base_before = {k: v.detach().clone() for k, v in model.base.state_dict().items()}
    mlp_before = {k: v.detach().clone() for k, v in model.v7.mlp.state_dict().items()}
    u_before = model.layer.u.weight.detach().clone()

    # ---- Phase 1 : conjointe (socle + pont + couche) ----
    for p in model.base.parameters():
        p.requires_grad = True
    for p in model.bridge_params():
        p.requires_grad = True
    opt = torch.optim.AdamW([
        {"params": model.base_params(), "lr": 1.5e-3},
        {"params": model.v7.bridge_params(), "lr": 3e-3},
        {"params": model.layer_params(), "lr": 3e-3},
    ], weight_decay=0.01)
    model.train()
    for step in (1, 2):
        x, y, _ = token_batch(DATA, 2, 32, 3600 + step, seed=0)
        opt.zero_grad(set_to_none=True)
        out = model(x)
        loss = F.cross_entropy(out["logits"].reshape(-1, 1024), y.reshape(-1),
                               label_smoothing=model.label_smoothing)
        loss = loss + 0.01 * out["aux"]
        loss.backward()
        # Au pas 1 : gradient non nul vers la porte seulement pour la couche.
        if step == 1:
            assert model.layer.gate.grad is not None
            assert float(model.layer.gate.grad.abs().sum()) > 0.0
        assert any(p.grad is not None and float(p.grad.abs().sum()) > 0
                   for p in model.base_params())
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
    base_after_p1 = {k: v.detach().clone() for k, v in model.base.state_dict().items()}
    assert any(not torch.equal(base_before[k], base_after_p1[k]) for k in base_before), \
        "phase 1 : le socle n'a pas bougé"
    assert not torch.equal(u_before, model.layer.u.weight.detach()), \
        "phase 1 : la couche n'a pas bougé"
    assert torch.count_nonzero(model.layer.gate) > 0, "phase 1 : porte restée à zéro"
    # Le pont bouge aussi en phase 1.
    assert any(not torch.equal(mlp_before[k], v.detach())
               for k, v in model.v7.mlp.state_dict().items())

    # ---- Phase 2 : gelée (socle figé, pont + couche entraînables) ----
    for p in model.base.parameters():
        p.requires_grad = False
    for p in model.bridge_params():
        p.requires_grad = True
    model.zero_grad(set_to_none=True)
    opt2 = torch.optim.AdamW([
        {"params": model.v7.bridge_params(), "lr": 3e-3},
        {"params": model.layer_params(), "lr": 3e-3},
    ], weight_decay=0.01)
    layer_before_p2 = model.layer.u.weight.detach().clone()
    for step in (1, 2):
        x, y, _ = token_batch(DATA, 2, 32, 2800 + step, seed=0)
        opt2.zero_grad(set_to_none=True)
        out = model(x)
        loss = F.cross_entropy(out["logits"].reshape(-1, 1024), y.reshape(-1),
                               label_smoothing=model.label_smoothing)
        loss = loss + 0.01 * out["aux"]
        loss.backward()
        assert all(p.grad is None for p in model.base_params()), \
            "phase 2 : gradient sur le socle gelé"
        assert any(p.grad is not None and float(p.grad.abs().sum()) > 0
                   for p in model.layer_params())
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], 1.0)
        opt2.step()
    for k, v in model.base.state_dict().items():
        assert _bits_equal(v, base_after_p1[k]), f"phase 2 : socle modifié ({k})"
    assert not torch.equal(layer_before_p2, model.layer.u.weight.detach()), \
        "phase 2 : la couche n'a pas bougé"


def test_state_dict_roundtrip():
    m1 = PulseV7Couche(load_base(0), layer="nab",
                       layer_kwargs={"n_neurons": 32, "top_k": 8}, init_seed=3)
    m1.eval()
    with torch.no_grad():
        m1.layer.gate.fill_(0.02)
    sd = m1.state_dict()
    assert any(k.startswith("layer.") for k in sd)
    m2 = PulseV7Couche(load_base(0), layer="nab",
                       layer_kwargs={"n_neurons": 32, "top_k": 8}, init_seed=99)
    m2.load_state_dict(sd, strict=True)
    m2.eval()
    x, _, _ = token_batch(DATA, 2, 16, 3601, seed=0)
    with torch.no_grad():
        assert _bits_equal(m1(x)["logits"], m2(x)["logits"])


def test_slots_declared():
    assert build_layer("none") is None
    for name in ("sursaut", "vital", "head", "memoire_rapide"):
        try:
            build_layer(name)
        except NotImplementedError:
            pass
        else:
            raise AssertionError(f"emplacement {name} devrait être déclaré non branché")
    try:
        build_layer("inconnu")
    except ValueError:
        pass
    else:
        raise AssertionError("couche inconnue acceptée")


def main() -> int:
    tests = [
        test_flag_off_is_v7_bit_exact,
        test_default_v7_class_identical,
        test_zero_gate_bit_exact_and_nonzero_changes,
        test_params_and_macs,
        test_nab_topk_gradient_causality,
        test_phase1_joint_phase2_frozen,
        test_state_dict_roundtrip,
        test_slots_declared,
    ]
    for fn in tests:
        fn()
        print(f"OK  {fn.__name__}", flush=True)
    print(f"TESTS COUCHE OK : {len(tests)}/{len(tests)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
