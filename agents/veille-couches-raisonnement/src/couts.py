"""Comptage des paramètres et des MACs par jeton du socle P.U.L.S.E. (d48, BPE 1024).

Sert à chiffrer le coût des propositions (multiplicateurs de calcul et mémoire).
Le comptage des Linear est fait par hooks sur un forward réel (B=1, L=128) ; les
opérations non-Linear (état DeltaNet, synchronisation CTM) sont ajoutées à la main
avec leur formule exacte. Le pont dense 384 (bras de référence v7) est compté à part.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
AGENT_DIR = HERE.parent


def resolve_sprint_root() -> Path:
    for base in HERE.parents:
        cand = base / "sprint-ponts" / "agents" / "sprint-ponts"
        if (cand / "src" / "common.py").exists():
            return cand.resolve()
    raise SystemExit("sprint-ponts introuvable")


def main() -> int:
    sprint_root = resolve_sprint_root()
    sys.path.insert(0, str(sprint_root / "src"))
    from common import make_cfg  # noqa: E402
    from pulse.langue import build_model  # noqa: E402

    cfg = make_cfg(0, max_steps=2800)
    model = build_model(cfg)
    model.eval()
    torch.set_num_threads(1)

    params = {name: sum(p.numel() for p in mod.parameters())
              for name, mod in model.named_children()}
    params["total"] = sum(p.numel() for p in model.parameters())

    macs: dict[str, float] = {}

    def hook(name):
        def _fn(mod, inp, out):
            x = inp[0]
            tok = int(x.numel() // x.shape[-1]) if x.dim() >= 2 else int(x.numel())
            if isinstance(mod, torch.nn.Linear):
                macs[name] = macs.get(name, 0.0) + tok * mod.in_features * mod.out_features
        return _fn

    handles = []
    for mod_name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear):
            handles.append(mod.register_forward_hook(hook(mod_name)))
    x = torch.randint(0, cfg.vocab_size, (1, 128))
    with torch.no_grad():
        model(x)
    for h in handles:
        h.remove()

    # MACs non-Linear, par jeton (L=128, 4 têtes DeltaNet de d_head 12, 48 canaux)
    d, heads, dh, L, ticks, window = 48, 4, 12, 128, 1, 4
    dlt_state = heads * (dh * dh) * 3  # prédiction + écriture delta + lecture, par position
    ctm_sync = d * d * 3  # outer produit, lecture S·z, normalisation ignorée
    macs["pulse.memory.delta (état DeltaNet, hors Linear)"] = dlt_state
    macs["pulse.ctm (sync, hors Linear)"] = ctm_sync * ticks
    macs["pulse.memory.ngram (pooling, ignoré)"] = 0

    seq_tokens = 128.0  # le forward de comptage utilise B=1, L=128
    macs_per_token = {k: v / seq_tokens for k, v in macs.items()}
    total_linear = sum(macs_per_token.values())
    adapter = macs_per_token.get("adapter.inp", 0) + macs_per_token.get("adapter.out", 0)
    summary = {
        "params": params,
        "macs_per_token_forward": {k: round(v, 1) for k, v in sorted(macs_per_token.items(), key=lambda z: -z[1])},
        "macs_per_token_total": round(total_linear, 1),
        "part_adapter_macs": round(adapter / total_linear, 4),
        "bridge_mlp384_params": (48 * 384 + 384) + (384 * 48 + 48) + 48 + 96,  # inp+out+gate+norm
        "bridge_mlp384_macs_per_token": 2 * 48 * 384,
        "attn_bridge_params": 3 * 48 * 48 + 48 * 48 + 48 + 48,
        "attn_bridge_macs_per_token": 3 * 48 * 48 + 2 * (128 * 24) * 2 + 48 * 48 + 48,  # qkv+out+QK/AV(L=128)+gate
        "note": "MACs = multiplications-addition par jeton en forward, hors biais/softmax/norm ; "
                "le backward coûte environ 2x le forward.",
    }
    out = AGENT_DIR / "mesures" / "couts.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
