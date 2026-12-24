"""Vérifications rapides : paramètres, forward, gradient, coûts cohérents."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from common import load_base, make_cfg, resolve_work_root, save_json, AGENT_DIR  # noqa: E402
from models import PulseBridge  # noqa: E402
from pulse.langue import build_model  # noqa: E402

ARMS = ["base384", "nab", "nab_mask", "nab_256_64", "nab_384_96", "nab_tied", "nab_block",
        "nab_wide", "nab_512_256", "nab_hybrid", "nab_late", "sursaut", "vital"]


def main() -> int:
    torch.set_num_threads(1)
    cfg = make_cfg(0, max_steps=2800)
    base = build_model(cfg)
    x = torch.randint(0, 1024, (2, 32))
    out = {}
    for arm in ARMS:
        torch.manual_seed(0)
        model = PulseBridge(base, arm=arm)
        model.eval()
        for p in model.base.parameters():
            p.requires_grad = False
        res = model(x)
        loss = res["logits"].float().pow(2).mean()
        if "aux" in res:
            loss = loss + 0.01 * res["aux"]
        loss.backward()
        grads = [p.grad is not None and torch.isfinite(p.grad).all().item()
                 for p in model.bridge_params()]
        pc = model.param_counts()
        out[arm] = {
            "params": pc,
            "logits_shape": list(res["logits"].shape),
            "aux": float(res["aux"].detach()) if "aux" in res else None,
            "grads_ok": bool(all(grads)),
            "n_params_grad": len(grads),
        }
        print(f"{arm:12s} total {pc['total']:7d} bridge {pc['bridge']:7d} "
              f"aux {out[arm]['aux']} grads_ok {out[arm]['grads_ok']}", flush=True)
    save_json(AGENT_DIR / "mesures" / "test_models.json", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
