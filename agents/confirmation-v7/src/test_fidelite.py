"""Test de fidelite du harnais : base384 == PulseV7(d_mlp384) au bit pres, et cout des bras."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
AGENT = HERE.parent
for p in (AGENT / "vendor" / "socle_e1", HERE, AGENT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from common import make_cfg  # noqa: E402
from pulse.langue import build_model  # noqa: E402
from v7_arms import ARMS, ARM_SPEC, PulseConfirm, _act_fn  # noqa: E402
from v7_model import DenseBridgeMLP, PulseV7  # noqa: E402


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
    m_v7 = PulseV7(b1, seed=seed, variant="d_mlp384")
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
    ok = diff == 0.0 and same_init
    print(json.dumps({"ok": ok, "max_abs_diff_logits": diff, "same_init": same_init,
                      "costs": costs}, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
