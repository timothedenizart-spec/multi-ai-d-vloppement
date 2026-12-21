"""Comptage exact des paramètres et des MACs linéaires / jeton (forward) des ponts."""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
AGENT_DIR = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from common import make_cfg, save_json  # noqa: E402
from model_nab import PulseBridge  # noqa: E402
from pulse.langue import build_model  # noqa: E402

SOCLE_PARAMS = 605_538
SOCLE_MACS = 597_955.5
V7_MACS = SOCLE_MACS + 36_864.0  # socle + pont dense 384 (référence veille)


def main() -> int:
    cfg = make_cfg(0, max_steps=2800)
    base = build_model(cfg)
    base_n = int(sum(p.numel() for p in base.parameters()))
    assert base_n == SOCLE_PARAMS, base_n

    rows = {}
    dense384 = PulseBridge(base, variant="dense", hidden=384)
    rows["base384"] = {
        "params_bridge": sum(p.numel() for p in dense384.mlp.parameters()),
        "params_total": sum(p.numel() for p in dense384.parameters()),
        "macs_bridge_per_token": 2 * 48 * 384,
    }
    nab = PulseBridge(base, variant="nab", n_neurons=512, top_k=128)
    rows["nab_512_128"] = {
        "params_bridge": sum(p.numel() for p in nab.bridge.parameters()),
        "params_total": sum(p.numel() for p in nab.parameters()),
        "macs_bridge_per_token": 48 * 512 + 2 * 128 * 48,
        "params_detail": {
            "norm": 2 * 48,
            "router": 48 * 512 + 512,
            "u_in": 48 * 512 + 512,
            "v_out": 512 * 48 + 48,
            "gate": 48,
        },
        "macs_detail_per_token": {
            "router": 48 * 512,
            "selected_input": 128 * 48,
            "selected_output": 128 * 48,
        },
        "state_values_per_token": 0,
        "gather_tensor_values_per_sequence_BL1024": 1024 * 128 * 48,
    }
    for h in (771, 964):
        m = PulseBridge(base, variant="dense", hidden=h)
        rows[f"dense{h}"] = {
            "params_bridge": sum(p.numel() for p in m.mlp.parameters()),
            "params_total": sum(p.numel() for p in m.parameters()),
            "macs_bridge_per_token": 2 * 48 * h,
        }
    rows["moe_ref_veille"] = {"params_bridge": 93_700, "params_total": 699_238,
                              "macs_bridge_per_token": 37_104}
    for name, r in rows.items():
        r["macs_total_per_token"] = SOCLE_MACS + r["macs_bridge_per_token"]
        r["ratio_vs_v7_macs"] = r["macs_total_per_token"] / V7_MACS
        r["delta_params_vs_base384"] = r["params_total"] - rows["base384"]["params_total"]

    out = {
        "convention": "MACs = multiplications-addition linéaires par jeton en forward, "
                      "hors biais/LayerNorm/GELU/softmax/topk ; backward ≈ 2× forward.",
        "reference_v7_macs_per_token": V7_MACS,
        "reference_socle_params": SOCLE_PARAMS,
        "rows": rows,
    }
    save_json(AGENT_DIR / "mesures" / "couts.json", out)
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
