"""Structural / initialisation checks of assemblage-v6 models (no training)."""
import json
import os
import sys
import types
from pathlib import Path

import psutil
import torch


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
OUT = Path(__file__).resolve().parents[1] / "mesures" / "model_checks.json"
sys.path.insert(0, str(V6 / "src"))
os.chdir(V6)

from common import make_cfg  # noqa: E402
from pulse.langue import build_model  # noqa: E402
from v6_model import PulseV6  # noqa: E402

torch.set_num_threads(1)
cfg = make_cfg(0, max_steps=2800)
torch.manual_seed(0)
base = build_model(cfg)
x = torch.randint(0, 1024, (2, 16), dtype=torch.long)
with torch.no_grad():
    ref_logits = base(x)["logits"]

report = {}
for arm in ("ctrl", "b", "d", "d_nokey", "d_nomem", "d_mlp", "w8", "w96", "w384"):
    torch.manual_seed(0)
    base_i = build_model(cfg)
    base_i.load_state_dict(base.state_dict())
    model = PulseV6(base_i, seed=0, variant=arm)
    counts = model.param_groups_counts()
    gates = model.gates_info()
    with torch.no_grad():
        out = model(x)["logits"]
    diff = (out - ref_logits).abs()
    report[arm] = {
        "params": counts,
        "initial_gates": gates,
        "bridge_params_total": counts["key"] + counts["memory"] + counts["mlp"],
        "init_logit_max_abs_diff_vs_base": float(diff.max()),
        "init_logit_mean_abs_diff_vs_base": float(diff.mean()),
    }
report["ctrl_equals_base"] = report["ctrl"]["init_logit_max_abs_diff_vs_base"] == 0.0
report["b_equals_base_at_init"] = report["b"]["init_logit_max_abs_diff_vs_base"] == 0.0

# Initial MLP weight sharing across dense arms (RNG-state check)
mlp_sd = {}
for arm in ("d", "d_nokey", "d_nomem", "d_mlp"):
    torch.manual_seed(0)
    b = build_model(cfg)
    b.load_state_dict(base.state_dict())
    m = PulseV6(b, seed=0, variant=arm)
    mlp_sd[arm] = m.mlp.state_dict()
init_diffs = {}
for arm in ("d_nokey", "d_nomem", "d_mlp"):
    diffs = {k: float((mlp_sd["d"][k].float() - mlp_sd[arm][k].float()).abs().max())
             for k in mlp_sd["d"]}
    init_diffs[arm] = max(diffs.values())
report["init_mlp_max_abs_diff_vs_d"] = init_diffs

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
for a in ("ctrl", "b", "d", "d_nokey", "d_nomem", "d_mlp", "w8", "w96", "w384"):
    r = report[a]
    print(f"{a:8s} key {r['params']['key']:6d} mem {r['params']['memory']:5d} "
          f"mlp {r['params']['mlp']:6d} total {r['params']['total']:6d} "
          f"gates {r['initial_gates']} init_diff {r['init_logit_max_abs_diff_vs_base']:.3e}")
print("ctrl==base:", report["ctrl_equals_base"], "b==base init:", report["b_equals_base_at_init"])
print("init_mlp_max_abs_diff_vs_d:", init_diffs)
