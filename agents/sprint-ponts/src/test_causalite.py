"""Test de causalité stricte des variantes du sprint ponts (aucun accès au futur)."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from common import make_cfg  # noqa: E402
from pulse.langue import build_model  # noqa: E402
from sprint_model import PulseSprint  # noqa: E402


def test_variant_causal(variant: str) -> None:
    torch.set_num_threads(1)
    torch.manual_seed(0)
    base = build_model(make_cfg(0, max_steps=1)).eval()
    model = PulseSprint(base, variant=variant).eval()
    x = torch.randint(0, 1024, (2, 24))
    x2 = x.clone()
    x2[:, 15:] = (x2[:, 15:] + 7) % 1024
    with torch.no_grad():
        a = model(x)["logits"]
        b = model(x2)["logits"]
    assert torch.allclose(a[:, :15], b[:, :15], atol=1e-6), variant
    assert not torch.allclose(a[:, 15:], b[:, 15:]), variant
    # modification au dernier jeton : rien avant ne bouge
    x3 = x.clone()
    x3[:, -1] = (x3[:, -1] + 3) % 1024
    with torch.no_grad():
        c = model(x3)["logits"]
    assert torch.allclose(a[:, :-1], c[:, :-1], atol=1e-6), variant
    print(f"[causalite] {variant}: OK")


def main() -> int:
    for v in ("base384", "dynamic_gate", "postnorm", "silu", "dual", "dual_postnorm", "mlp480"):
        test_variant_causal(v)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
