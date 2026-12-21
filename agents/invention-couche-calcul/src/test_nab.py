"""Tests exécutables du pont NAB : params, top-k, gradient nul hors sélection, causalité."""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from common import load_inputs, make_cfg, resolve_work_root  # noqa: E402
from model_nab import PulseBridge  # noqa: E402
from pulse.langue import build_model  # noqa: E402
from pulse.tokenizer import token_batch  # noqa: E402


def main() -> int:
    torch.set_num_threads(1)
    work_root = resolve_work_root()
    payload = torch.load(work_root / "base" / "base_s0.pt", map_location="cpu",
                         weights_only=False)
    cfg = make_cfg(0, max_steps=2800)
    base = build_model(cfg)
    base.load_state_dict(payload["model"], strict=True)
    base.eval()
    for p in base.parameters():
        p.requires_grad = False

    dense = PulseBridge(base, variant="dense", hidden=384)
    dense_c = dense.param_counts()
    assert dense_c["mlp"] == 37_440, dense_c
    assert dense_c["total"] == 642_978, dense_c
    dense771 = PulseBridge(base, variant="dense", hidden=771)
    assert dense771.param_counts()["mlp"] == 74_979, dense771.param_counts()

    nab = PulseBridge(base, variant="nab", n_neurons=512, top_k=128)
    nabs = nab.param_counts()
    assert nabs["bridge"] == 74_944, nabs
    assert nabs["total"] == 680_482, nabs

    # 1) top-k exact + aux fini
    torch.manual_seed(0)
    h = torch.randn(2, 5, 48)
    out = nab.bridge(h)
    assert out["idx"].shape == (10, 128), out["idx"].shape
    for row in out["idx"]:
        assert int(torch.unique(row).numel()) == 128
    assert torch.isfinite(out["delta"]).all()
    assert torch.isfinite(out["aux"])
    assert 0.2 < float(out["aux"].detach()) < 5.0, float(out["aux"].detach())

    # 2) gradient de tâche nul sur les neurones non sélectionnés (sans perte aux)
    nab.zero_grad(set_to_none=True)
    out = nab.bridge(h)
    out["delta"].pow(2).mean().backward()
    selected = torch.unique(out["idx"]).long()
    mask = torch.zeros(512, dtype=torch.bool)
    mask[selected] = True
    gu = nab.bridge.u.weight.grad
    gv = nab.bridge.v_weight.grad
    assert gu[~mask].abs().sum() == 0.0, "gradient entrée sur neurone non sélectionné"
    assert gv[~mask].abs().sum() == 0.0, "gradient sortie sur neurone non sélectionné"
    assert gu[mask].abs().sum() > 0.0 and gv[mask].abs().sum() > 0.0
    assert nab.bridge.u.bias.grad[~mask].abs().sum() == 0.0
    assert nab.bridge.router.weight.grad is not None

    # 3) causalité : modifier le dernier jeton ne change pas les logits antérieurs
    tok, data = load_inputs(work_root)
    x, y, _ = token_batch(data, 2, 64, 2801, seed=0)
    nab.eval()
    with torch.no_grad():
        l1 = nab(x)["logits"]
        x2 = x.clone()
        x2[:, -1] = (x2[:, -1] + 7) % 1024
        l2 = nab(x2)["logits"]
    assert torch.allclose(l1[:, :-1], l2[:, :-1], atol=1e-5), "fuite causale"
    print("TESTS NAB OK : params, top-k, gradient hors sélection, causalité")
    x0, y0, _ = token_batch(data, 8, 128, 2801, seed=0)
    dense.eval()
    with torch.no_grad():
        logits = dense(x0)["logits"]
        ce = float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y0.reshape(-1)))
    print(f"first_step_ce_dense384_s0: {ce:.6f}")
    assert abs(ce - 3.588551) < 1e-4, ce
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
