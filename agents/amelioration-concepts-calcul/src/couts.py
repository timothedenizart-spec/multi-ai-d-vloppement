"""Comptage exact des paramètres et MACs linéaires/jeton (forward) de tous les bras."""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from common import AGENT_DIR, make_cfg, save_json  # noqa: E402
from models import PulseBridge  # noqa: E402
from pulse.langue import build_model  # noqa: E402

SOCLE_PARAMS = 605_538
SOCLE_MACS = 597_955.5
V7_MACS = SOCLE_MACS + 36_864.0

# MACs forward par jeton (convention : multiplications-addition linéaires, hors biais,
# LayerNorm, GELU, softmax, topk, porte, boucle VITAL).
MACS = {
    "base384": 36_864,
    "nab": 48 * 512 + 2 * 128 * 48,                  # routeur + entrée/sortie sélectionnées
    "nab_mask": 3 * 48 * 512,                        # routeur + u dense + v dense (masqués)
    "nab_256_64": 48 * 256 + 2 * 64 * 48,
    "nab_384_96": 48 * 384 + 2 * 96 * 48,
    "nab_tied": 48 * 512 + 1 * 128 * 48,             # u partagé (routeur gratuit), sortie seule
    "nab_block": 48 * 16 + 2 * 128 * 48,             # routeur 16 blocs + 128 neurones
    "nab_wide": 48 * 1024 + 2 * 128 * 48,
    "nab_512_256": 48 * 512 + 2 * 256 * 48,
    "nab_hybrid": 36_864 + (48 * 256 + 2 * 64 * 48),
    "nab_late": 48 * 512 + 2 * 128 * 48,
    "sursaut": 36_864 + 2 * 48 * 48 + int(0.25 * 36_864),  # G + prédicteur + 2e passe 25 %
    "vital": 48 * 512 + 2 * 128 * 48,                # comme NAB + ~1500 op. scalaires (log/EMA)
}


def main() -> int:
    cfg = make_cfg(0, max_steps=2800)
    base = build_model(cfg)
    base_n = int(sum(p.numel() for p in base.parameters()))
    assert base_n == SOCLE_PARAMS, base_n
    rows = {}
    for arm, macs in MACS.items():
        model = PulseBridge(base, arm=arm)
        bridge_n = int(sum(p.numel() for p in model.bridge.parameters()))
        total_n = base_n + bridge_n
        rows[arm] = {
            "params_bridge": bridge_n,
            "params_total": total_n,
            "macs_bridge_per_token": macs,
            "macs_total_per_token": SOCLE_MACS + macs,
            "ratio_vs_v7_macs": (SOCLE_MACS + macs) / V7_MACS,
            "delta_params_vs_base384": total_n - (base_n + 37_440),
            "delta_macs_vs_base384": macs - 36_864,
        }
    out = {
        "convention": "MACs = multiplications-addition linéaires par jeton en forward, "
                      "hors biais/LayerNorm/GELU/softmax/topk/porte ; backward ≈ 2× forward.",
        "reference_v7_macs_per_token": V7_MACS,
        "reference_socle_params": SOCLE_PARAMS,
        "rows": rows,
    }
    save_json(AGENT_DIR / "mesures" / "couts.json", out)
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
