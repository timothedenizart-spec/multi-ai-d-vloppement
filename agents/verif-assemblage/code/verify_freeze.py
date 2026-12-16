"""Checks gradient flow (CE_key -> base) and effective freezing on v6 model code."""
import json
import os
import sys
import types
from pathlib import Path

import psutil
import torch
import torch.nn.functional as F


def _install_resource_shim():
    if "resource" in sys.modules:
        return
    m = types.ModuleType("resource")
    m.RUSAGE_SELF = 0

    class _U:
        @property
        def ru_maxrss(self):
            info = psutil.Process().memory_info()
            return int(getattr(info, "peak_wset", info.rss) / 1024)

    m.getrusage = lambda who=0: _U()
    sys.modules["resource"] = m


_install_resource_shim()
REPO = Path(__file__).resolve().parents[3]
V6 = REPO / "agents" / "assemblage-v6"
OUT = Path(__file__).resolve().parents[1] / "mesures" / "freeze_checks.json"
sys.path.insert(0, str(V6 / "src"))
os.chdir(V6)

from common import make_cfg, load_inputs, load_task_labels  # noqa: E402
from pulse.langue import build_model  # noqa: E402
from pulse.tokenizer import token_batch  # noqa: E402
from v6_model import PulseV6  # noqa: E402

torch.set_num_threads(1)
cfg = make_cfg(0, max_steps=2800)
tok, data = load_inputs()
task_labels = load_task_labels()
x, y, _ = token_batch(data, 8, 128, 3601, seed=0)
tgt = task_labels[y]
out = {}

for arm in ("b", "d", "d_mlp"):
    torch.manual_seed(0)
    base = build_model(cfg)
    model = PulseV6(base, seed=0, variant=arm)
    model.eval()
    model.zero_grad(set_to_none=True)
    res = model(x, return_internals=True)
    if model.key is not None:
        key_ce = F.cross_entropy(res["key_task_logits"].reshape(-1, 10), tgt.reshape(-1))
        key_ce.backward()
        n_base_with_grad = sum(1 for p in model.base.parameters() if p.grad is not None)
        base_named = dict(model.base.named_parameters())
        grad_ce_key = {
            "emb": float(model.base.emb.weight.grad.norm())
            if model.base.emb.weight.grad is not None else None,
            "memory": max((float(p.grad.norm()) for n, p in base_named.items()
                           if n.startswith("memory") and p.grad is not None), default=0.0),
            "head": float(model.base.head.weight.grad.norm())
            if model.base.head.weight.grad is not None else None,
        }
    else:
        n_base_with_grad = 0
        grad_ce_key = None
    out[arm] = {"joint_base_params_with_ce_key_grad": n_base_with_grad,
                "grad_norms_ce_key": grad_ce_key}

    model.train()
    model.zero_grad(set_to_none=True)
    for p in model.base.parameters():
        p.requires_grad = False
    for p in model.bridge_params():
        p.requires_grad = True
    base_before = {n: p.detach().clone() for n, p in model.base.named_parameters()}
    bridge_before = [p.detach().clone() for p in model.bridge_params()]
    opt = torch.optim.AdamW([{"params": model.bridge_params(), "lr": 3e-3}], weight_decay=0.01)
    out_f = model(x, return_internals=True)
    lm = F.cross_entropy(out_f["logits"].reshape(-1, out_f["logits"].shape[-1]), y.reshape(-1))
    loss = lm
    if model.key is not None:
        loss = loss + F.cross_entropy(out_f["key_task_logits"].reshape(-1, 10), tgt.reshape(-1))
    loss.backward()
    max_base_grad = max((float(p.grad.abs().max()) for p in model.base.parameters()
                         if p.grad is not None), default=0.0)
    opt.step()
    max_base_change = max(float((p.detach() - base_before[n]).abs().max())
                          for n, p in model.base.named_parameters())
    max_bridge_change = max(float((p.detach() - b).abs().max())
                            for p, b in zip(model.bridge_params(), bridge_before))
    out[arm].update({
        "frozen_max_base_grad_abs": max_base_grad,
        "frozen_max_base_param_change": max_base_change,
        "frozen_max_bridge_param_change": max_bridge_change,
        "base_requires_grad": [bool(p.requires_grad) for p in model.base.parameters()][:3],
    })

out["batch_schedule"] = {
    "base_train": "steps 1..2800 (seed=seed)",
    "joint": "start_batch=3600 -> steps 3601..4200, lr socle 1.5e-3, ponts 3e-3",
    "frozen": "start_batch=2800 -> steps 2801..3600, lr ponts 3e-3, socle frozen",
    "extend_frozen": "START_BATCH=8000 -> 8001..9200, lr ponts 3e-3, socle frozen",
    "ctrl_steps": 600,
    "b_d_base_joint_steps": 600,
    "b_d_bridge_total_steps": 1400,
}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
print(json.dumps(out, indent=2))
