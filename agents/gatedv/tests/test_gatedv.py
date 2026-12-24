"""Tests unitaires de GatedV sur v7.

Vérifie :
  1. drapeau désactivé (défaut) -> logits identiques AU BIT PRÈS au v7 actuel
     (même graine, mêmes lots, écart max 0.0), params 642 978 ;
  2. drapeau actif -> les logits changent (pas un no-op silencieux), gradient non nul
     vers v_proj ;
  3. params et MACs : 0 paramètre de plus, < 0,05 % de calcul de plus ;
  4. cohérence d'entraînement : phase 1 conjointe bouge socle + pont, phase 2 gelée
     laisse le socle inchangé au bit près ;
  5. state_dict aller-retour strict.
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
for p in (SRC, AGENT / "vendor"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from common import make_cfg, resolve_work_root  # noqa: E402
from gatedv import PulseGatedV  # noqa: E402
from pulse.langue import build_model  # noqa: E402
from pulse.tokenizer import TokenizedCorpus, token_batch  # noqa: E402
from v7_model import PulseV7  # noqa: E402

torch.set_num_threads(1)
WORK_ROOT = resolve_work_root()
DATA = TokenizedCorpus.load(WORK_ROOT / "e10_tok.pt")


def load_base(seed: int = 0):
    payload = torch.load(WORK_ROOT / "base" / f"base_s{seed}.pt", map_location="cpu",
                         weights_only=False)
    torch.manual_seed(seed)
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
    # Référence : PulseV7(d_mlp384, label_smoothing=0.05) = v7 ls005 actuel.
    b_ref = load_base(0)
    ref = PulseV7(b_ref, seed=0, variant="d_mlp384", label_smoothing=0.05)
    ref.eval()
    # Modèle avec drapeau absent (défaut) — même séquence RNG exacte que train_v7.
    b_off = load_base(0)
    off = PulseGatedV(b_off, seed=0, gatedv=False)
    off.eval()
    assert off.gatedv is False
    assert off.base.memory.delta.gated_v is False
    # Poids initiaux identiques (le drapeau ne consomme pas de RNG).
    # PulseGatedV porte le v7 sous le préfixe « v7. » dans son state_dict.
    ref_sd, off_sd = ref.state_dict(), off.state_dict()
    assert list(off_sd) == ["v7." + k for k in ref_sd], "clés de state_dict inattendues"
    for k, p1 in ref_sd.items():
        assert _bits_equal(p1, off_sd["v7." + k]), f"poids différents : {k}"
    x, _, _ = token_batch(DATA, 2, 32, 3601, seed=0)
    with torch.no_grad():
        l_ref = ref(x)["logits"]
        l_off = off(x)["logits"]
    diff = float((l_ref - l_off).abs().max())
    assert diff == 0.0, f"drapeau off : écart de logits {diff}"
    assert _bits_equal(l_ref, l_off), "drapeau off : logits différents au bit près"
    assert off.param_counts() == {"base": 605_538, "bridge": 37_440,
                                  "gatedv": 0, "total": 642_978}
    assert off.label_smoothing == 0.05


def test_flag_on_changes_values_not_noop():
    b_off = load_base(0)
    off = PulseGatedV(b_off, seed=0, gatedv=False)
    off.eval()
    b_on = load_base(0)
    on = PulseGatedV(b_on, seed=0, gatedv=True)
    on.eval()
    assert on.gatedv is True
    assert on.base.memory.delta.gated_v is True
    # Mêmes poids initiaux (même graine, même tirage RNG).
    off_sd, on_sd = off.state_dict(), on.state_dict()
    assert list(off_sd) == list(on_sd)
    for k in off_sd:
        assert _bits_equal(off_sd[k], on_sd[k]), f"init différente : {k}"
    x, _, _ = token_batch(DATA, 2, 32, 3601, seed=0)
    with torch.no_grad():
        l_off = off(x)["logits"]
        l_on = on(x)["logits"]
    diff = float((l_off - l_on).abs().max())
    assert diff > 1e-4, f"drapeau on sans effet réel (écart {diff})"
    # Gradient non nul vers v_proj (le SiLU sur V est bien traversé en rétropropagation).
    on.train()
    on.zero_grad(set_to_none=True)
    out = on(x)["logits"]
    out.pow(2).mean().backward()
    g = on.base.memory.delta.v_proj.weight.grad
    assert g is not None and float(g.abs().sum()) > 0.0, "pas de gradient vers v_proj"
    # v_proj est aussi le seul changement : en désactivant le drapeau, tout redevient exact.
    on.base.memory.delta.gated_v = False
    on.eval()
    with torch.no_grad():
        assert _bits_equal(off(x)["logits"], on(x)["logits"])


def test_params_and_macs():
    off = PulseGatedV(load_base(0), seed=0, gatedv=False)
    on = PulseGatedV(load_base(0), seed=0, gatedv=True)
    c_off, c_on = off.param_counts(), on.param_counts()
    assert c_off == c_on == {"base": 605_538, "bridge": 37_440,
                             "gatedv": 0, "total": 642_978}
    assert sum(p.numel() for p in on.parameters()) == 642_978
    # 0 paramètre de plus.
    assert c_on["total"] - c_off["total"] == 0
    m_off, m_on = off.macs_per_token(), on.macs_per_token()
    assert m_off["gatedv_elementwise_ops"] == 0
    assert m_off["total_linear_macs"] == 634_819.5
    # MACs linéaires inchangés (0 ajouté) ; SiLU = 48*4 ops/jeton.
    assert m_on["gatedv_linear_macs"] == 0
    assert m_on["total_linear_macs"] == 634_819.5
    assert m_on["gatedv_elementwise_ops"] == 48 * 4 == 192
    assert abs(m_on["pct_extra_ops_vs_v7"] - 100.0 * 192 / 634_819.5) < 1e-12
    assert m_on["pct_extra_ops_vs_v7"] < 0.05, m_on["pct_extra_ops_vs_v7"]
    assert abs(m_on["ratio_vs_v7_linear"] - 1.0) < 1e-12


def test_phase1_joint_phase2_frozen():
    torch.manual_seed(0)
    model = PulseGatedV(load_base(0), seed=0, gatedv=True)
    base_before = {k: v.detach().clone() for k, v in model.base.state_dict().items()}
    mlp_before = {k: v.detach().clone() for k, v in model.mlp.state_dict().items()}

    # Phase 1 conjointe : socle + pont.
    for p in model.base.parameters():
        p.requires_grad = True
    for p in model.bridge_params():
        p.requires_grad = True
    opt = torch.optim.AdamW([
        {"params": model.base_params(), "lr": 1.5e-3},
        {"params": model.bridge_params(), "lr": 3e-3},
    ], weight_decay=0.01)
    model.train()
    for step in (1, 2):
        x, y, _ = token_batch(DATA, 2, 32, 3600 + step, seed=0)
        opt.zero_grad(set_to_none=True)
        out = model(x)
        loss = F.cross_entropy(out["logits"].reshape(-1, 1024), y.reshape(-1),
                               label_smoothing=model.label_smoothing)
        loss.backward()
        assert any(p.grad is not None and float(p.grad.abs().sum()) > 0
                   for p in model.base_params())
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
    base_after_p1 = {k: v.detach().clone() for k, v in model.base.state_dict().items()}
    assert any(not torch.equal(base_before[k], base_after_p1[k]) for k in base_before)
    assert any(not torch.equal(mlp_before[k], v.detach())
               for k, v in model.mlp.state_dict().items())

    # Phase 2 gelée : socle figé, pont entraînable.
    for p in model.base.parameters():
        p.requires_grad = False
    for p in model.bridge_params():
        p.requires_grad = True
    model.zero_grad(set_to_none=True)
    opt2 = torch.optim.AdamW([{"params": model.bridge_params(), "lr": 3e-3}],
                             weight_decay=0.01)
    for step in (1, 2):
        x, y, _ = token_batch(DATA, 2, 32, 2800 + step, seed=0)
        opt2.zero_grad(set_to_none=True)
        out = model(x)
        loss = F.cross_entropy(out["logits"].reshape(-1, 1024), y.reshape(-1),
                               label_smoothing=model.label_smoothing)
        loss.backward()
        assert all(p.grad is None for p in model.base_params())
        assert any(p.grad is not None and float(p.grad.abs().sum()) > 0
                   for p in model.bridge_params())
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], 1.0)
        opt2.step()
    for k, v in model.base.state_dict().items():
        assert _bits_equal(v, base_after_p1[k]), f"phase 2 : socle modifié ({k})"


def test_state_dict_roundtrip():
    m1 = PulseGatedV(load_base(0), seed=3, gatedv=True)
    m1.eval()
    sd = m1.state_dict()
    m2 = PulseGatedV(load_base(0), seed=99, gatedv=True)
    m2.load_state_dict(sd, strict=True)
    m2.eval()
    x, _, _ = token_batch(DATA, 2, 16, 3601, seed=0)
    with torch.no_grad():
        assert _bits_equal(m1(x)["logits"], m2(x)["logits"])


def main() -> int:
    tests = [
        test_flag_off_is_v7_bit_exact,
        test_flag_on_changes_values_not_noop,
        test_params_and_macs,
        test_phase1_joint_phase2_frozen,
        test_state_dict_roundtrip,
    ]
    for fn in tests:
        fn()
        print(f"OK  {fn.__name__}", flush=True)
    print(f"TESTS GATEDV OK : {len(tests)}/{len(tests)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
