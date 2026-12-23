"""Test de fidelite du harnais : base384 == PulseV7(d_mlp384) au bit pres, defaut == ls005, cout des bras."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
AGENT = HERE.parent
for p in (AGENT / "vendor" / "socle_e1", HERE, AGENT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from common import make_cfg  # noqa: E402
from pulse.langue import build_model  # noqa: E402
from v7_arms import ARMS, ARM_SPEC, DEFAULT_ARM, PulseConfirm, _act_fn  # noqa: E402
from v7_model import LABEL_SMOOTHING, DenseBridgeMLP, PulseV7  # noqa: E402


def baseline_base(seed=0):
    torch.manual_seed(0)
    cfg = make_cfg(seed, max_steps=2800)
    base = build_model(cfg)
    base.eval()
    return base


def main() -> int:
    seed = 0
    b1 = baseline_base(seed)
    torch.manual_seed(seed)
    m_v7 = PulseV7(b1, seed=seed, variant="d_mlp384", label_smoothing=0.0)
    m_v7.eval()

    b2 = baseline_base(seed)
    torch.manual_seed(seed)
    m_c = PulseConfirm(b2, arm="base384")
    m_c.eval()

    # meme etat RNG -> memes poids initiaux ; on copie pour comparer strictement
    m_c.load_state_dict(m_v7.state_dict(), strict=False)
    x = torch.randint(0, 1024, (2, 32), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        l1 = m_v7(x)["logits"]
        l2 = m_c(x)["logits"]
    diff = float((l1 - l2).abs().max())
    print(f"[fidelite] base384 vs PulseV7(d_mlp384) max_abs_diff_logits = {diff!r}")

    # init identique sans copie de poids (meme suite RNG)
    b3 = baseline_base(seed)
    torch.manual_seed(seed)
    m_c2 = PulseConfirm(b3, arm="base384")
    same_init = all(torch.equal(p, q) for p, q in zip(m_v7.mlp.parameters(), m_c2.mlp.parameters()))
    print(f"[fidelite] init mlp identique (meme RNG) = {same_init}")

    # Defaut = bras ls005 mesure : lissage 0,05, aucune autre difference.
    b4 = baseline_base(seed)
    torch.manual_seed(seed)
    m_def = PulseConfirm(b4)  # aucun argument : chemin par defaut
    m_def.eval()
    b5 = baseline_base(seed)
    torch.manual_seed(seed)
    m_ls = PulseConfirm(b5, arm="ls005")
    m_ls.eval()
    same_default_init = all(torch.equal(p, q) for p, q in zip(m_def.parameters(), m_ls.parameters()))
    same_default_keys = list(m_def.state_dict().keys()) == list(m_ls.state_dict().keys())
    with torch.no_grad():
        ld = m_def(x)["logits"]
        ll = m_ls(x)["logits"]
    diff_default = float((ld - ll).abs().max())
    default_is_ls005 = (
        m_def.arm == DEFAULT_ARM == "ls005"
        and m_def.label_smoothing == 0.05
        and m_ls.label_smoothing == 0.05
        and same_default_init and same_default_keys and diff_default == 0.0
    )
    print(f"[fidelite] defaut arm={m_def.arm} ls={m_def.label_smoothing} "
          f"init_identique={same_default_init} keys_identiques={same_default_keys} "
          f"max_abs_diff_logits={diff_default!r}")

    # PulseV7 (code v7 de reference) : lissage 0,05 par defaut, memes logits que base384.
    b6 = baseline_base(seed)
    torch.manual_seed(seed)
    m_v7_def = PulseV7(b6, seed=seed, variant="d_mlp384")
    m_v7_def.eval()
    with torch.no_grad():
        lv7 = m_v7_def(x)["logits"]
    diff_v7 = float((lv7 - ld).abs().max())
    v7_default_ls = (LABEL_SMOOTHING == 0.05 and m_v7_def.label_smoothing == 0.05
                     and diff_v7 == 0.0)
    print(f"[fidelite] PulseV7 defaut ls={m_v7_def.label_smoothing} "
          f"max_abs_diff_logits_vs_defaut={diff_v7!r}")

    # La CE d'entrainement par defaut utilise bien le lissage 0,05.
    g = torch.Generator().manual_seed(2)
    logits_t = torch.randn(4, 8, 1024, generator=g)
    y_t = torch.randint(0, 1024, (4, 8), generator=g)
    lm_def = F.cross_entropy(logits_t.reshape(-1, 1024), y_t.reshape(-1),
                             label_smoothing=m_def.label_smoothing)
    lm_ls = F.cross_entropy(logits_t.reshape(-1, 1024), y_t.reshape(-1),
                            label_smoothing=0.05)
    lm_raw = F.cross_entropy(logits_t.reshape(-1, 1024), y_t.reshape(-1),
                             label_smoothing=0.0)
    loss_ok = (float(lm_def) == float(lm_ls)) and (float(lm_def) != float(lm_raw))
    print(f"[fidelite] CE lissage defaut={float(lm_def)!r} ls005={float(lm_ls)!r} "
          f"sans_lissage={float(lm_raw)!r} ok={loss_ok}")

    # couts et forward de tous les bras
    costs = {}
    for arm in ARMS:
        bb = baseline_base(seed)
        mm = PulseConfirm(bb, arm=arm)
        mm.eval()
        with torch.no_grad():
            out = mm(x)["logits"]
        assert out.shape == (2, 32, 1024), out.shape
        costs[arm] = {"params": mm.param_counts(), "macs_per_token": mm.macs_per_token()}
        print(f"[bras {arm}] params={mm.param_counts()} macs={mm.macs_per_token()} "
              f"ls={mm.label_smoothing}")
    ok = (diff == 0.0 and same_init and bool(default_is_ls005) and bool(v7_default_ls)
          and bool(loss_ok))
    print(json.dumps({"ok": ok, "max_abs_diff_logits": diff, "same_init": same_init,
                      "defaut_egal_ls005": bool(default_is_ls005),
                      "defaut_ls": m_def.label_smoothing,
                      "pulsev7_defaut_ls": m_v7_def.label_smoothing,
                      "defaut_logits_diff_ls005": diff_default,
                      "ce_lissage_ok": bool(loss_ok),
                      "costs": costs}, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
