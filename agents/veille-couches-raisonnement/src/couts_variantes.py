"""Coût ajouté (paramètres et MACs/jeton forward, L=128) des modules testés.

Compte les Linear par hooks sur un forward réel (B=1, L=128, 1 thread, sans gradient)
et ajoute à la main les opérations non-Linear (scores d'attention, adressage SDM).
Écrit `mesures/couts_variantes.json`. Aucune mesure de temps machine.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
AGENT_DIR = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from proto_attn import CausalAttnBridge, resolve_sprint_root  # noqa: E402
from proto_moe import MoEBridge  # noqa: E402
from proto_sdm import ProductKeySparseDelta  # noqa: E402

L = 128
D = 48


def count_linear_macs(module, x, extra=None) -> dict:
    macs = {}

    def hook(name):
        def _fn(mod, inp, out):
            tok = int(inp[0].numel() // inp[0].shape[-1])
            macs[name] = macs.get(name, 0) + tok * mod.in_features * mod.out_features
        return _fn

    handles = [m.register_forward_hook(hook(n)) for n, m in module.named_modules()
               if isinstance(m, torch.nn.Linear)]
    module.eval()
    with torch.no_grad():
        module(x) if extra is None else module(x, extra)
    for h in handles:
        h.remove()
    return {k: v / L for k, v in macs.items()}


def main() -> int:
    sprint_root = resolve_sprint_root(None)
    sys.path.insert(0, str(sprint_root / "src"))
    torch.set_num_threads(1)
    torch.manual_seed(0)
    from sprint_model import DenseBridgeMLP

    h = torch.randn(1, L, D)
    mlp = DenseBridgeMLP(D, hidden=384, variant="base384")
    attn = CausalAttnBridge(D, n_heads=2)
    moe = MoEBridge(D, hidden=192, n_experts=4, top_k=1)
    sdm = ProductKeySparseDelta(D, n_heads=4, n_keys=16, top_k=2)

    res = {}
    for name, mod, x in (("dense_mlp384", mlp, h), ("attn_bridge", attn, h),
                         ("moe_bridge", moe, h), ("sdm_bridge", sdm, h)):
        lin = count_linear_macs(mod, x)
        res[name] = {
            "params": int(sum(p.numel() for p in mod.parameters())),
            "linear_macs_per_token": round(sum(lin.values()), 1),
            "linear_detail": {k: round(v, 1) for k, v in sorted(lin.items())},
        }
    # non-Linear (par jeton, L=128)
    H, dk, Lseq = 2, 24, L
    res["attn_bridge"]["non_linear_macs_per_token"] = {
        "scores_QK": H * dk * Lseq, "sortie_AV": H * dk * Lseq, "porte": D}
    res["attn_bridge"]["macs_per_token"] = round(
        res["attn_bridge"]["linear_macs_per_token"]
        + sum(res["attn_bridge"]["non_linear_macs_per_token"].values()), 1)
    # SDM : scores produit 2*16*6*4 têtes ; lecture k*dk*4 ; écriture delta 2*k*dk*4
    s = res["sdm_bridge"]
    s["non_linear_macs_per_token"] = {
        "scores_produit": 2 * 16 * 6 * 4, "lecture": 2 * 12 * 4, "ecriture_delta": 2 * 2 * 12 * 4}
    s["macs_per_token"] = round(s["linear_macs_per_token"] + sum(s["non_linear_macs_per_token"].values()), 1)
    s["state_values_per_sequence"] = 4 * 256 * 12
    s["state_bytes_fp32"] = 4 * 256 * 12 * 4
    res["moe_bridge"]["non_linear_macs_per_token"] = {"porte": D}
    res["moe_bridge"]["macs_per_token"] = round(
        res["moe_bridge"]["linear_macs_per_token"] + D, 1)
    res["dense_mlp384"]["macs_per_token"] = res["dense_mlp384"]["linear_macs_per_token"]
    # DeltaNet seule (boucle, 1 passe) : 4 têtes * 12*12 * 3 (prédiction+écriture+lecture) + 4*48*48
    delta_pass_macs = 4 * 12 * 12 * 3 + 4 * 48 * 48
    v7_macs = 634819.5
    socle_macs = 597955.5
    summary = {
        "setup": "B=1, L=128, d_model=48, 1 thread, forward seul, hooks sur les Linear + termes manuels",
        "reference": {"socle_d48_macs_per_token": socle_macs,
                      "v7_socle_plus_mlp384_macs_per_token": v7_macs,
                      "mlp384_dense_macs_per_token": res["dense_mlp384"]["macs_per_token"],
                      "delta_pass_estime_macs_per_token": delta_pass_macs},
        "modules": res,
        "ratios_vs_v7": {
            "attn": round((v7_macs + res["attn_bridge"]["macs_per_token"]) / v7_macs, 4),
            "moe": round((v7_macs - res["dense_mlp384"]["macs_per_token"] + res["moe_bridge"]["macs_per_token"]) / v7_macs, 4),
            "sdm": round((v7_macs + res["sdm_bridge"]["macs_per_token"]) / v7_macs, 4),
            "loopmem_2e_passe_delta": round((v7_macs + delta_pass_macs) / v7_macs, 4),
        },
        "notes": "MACs = multiplications-addition par jeton en forward, hors biais/norm/softmax/top-k ; "
                 "l'état SDM (12 288 valeurs) est un état récurrent par séquence, pas des paramètres ; "
                 "le backward n'est pas compté (≈ 2x le forward).",
    }
    out = AGENT_DIR / "mesures" / "couts_variantes.json"
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
