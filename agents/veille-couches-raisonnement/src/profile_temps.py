"""Profil de temps réel (forward, CPU 1 thread, batch 8 x 128) par étage du socle.

Donne le multiplicateur de temps mural des propositions (pas seulement les MACs).
Mesure aussi DeltaNet seul (boucle Python sur L=128) vs n-gram, et le pont MLP 384,
le pont d'attention et un prototype de boucle (memory x2, memory x3).
"""
from __future__ import annotations

import json
import sys
import time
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


def bench(fn, reps: int = 12) -> float:
    with torch.no_grad():
        for _ in range(3):
            fn()
        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
    return (time.perf_counter() - t0) / reps


def main() -> int:
    sprint_root = resolve_sprint_root()
    sys.path.insert(0, str(sprint_root / "src"))
    sys.path.insert(0, str(HERE))
    from common import make_cfg  # noqa: E402
    from pulse.langue import build_model  # noqa: E402
    from proto_attn import CausalAttnBridge  # noqa: E402
    from sprint_model import DenseBridgeMLP  # noqa: E402

    torch.set_num_threads(1)
    cfg = make_cfg(0, max_steps=2800)
    base = build_model(cfg).eval()
    x = torch.randint(0, cfg.vocab_size, (8, 128))

    mlp = DenseBridgeMLP(48, hidden=384, variant="base384").eval()
    attn = CausalAttnBridge(48, n_heads=2).eval()

    with torch.no_grad():
        h0 = base.emb(x)
        h1 = h0 + base.memory(h0)
        ctm = base.ctm(h1)
        h2 = base.refine(h1, detach_between_steps=True)["out"]
        h3 = h2 + base.adapter(h2)
        _ = base.head(base.norm(h3)) + base.aux_scale * ctm["logits"].mean(dim=1)

    stages = {
        "emb": lambda: base.emb(x),
        "memory_delta": lambda: base.memory.delta(h0),
        "memory_ngram": lambda: base.memory.ngram(h0),
        "memory_total": lambda: base.memory(h0),
        "bridge_mlp384": lambda: mlp(h1),
        "attn_bridge": lambda: attn(h1),
        "ctm": lambda: base.ctm(h1),
        "refine": lambda: base.refine(h1, detach_between_steps=True),
        "adapter": lambda: base.adapter(h2),
        "head": lambda: base.head(base.norm(h3)),
    }
    times = {k: bench(v) for k, v in stages.items()}

    with torch.no_grad():
        def full_base():
            h = base.emb(x)
            h = h + base.memory(h)
            c = base.ctm(h)
            h = h + c["latents"][:, -1]
            h = base.refine(h, detach_between_steps=True)["out"]
            h = h + base.adapter(h)
            return base.head(base.norm(h)) + base.aux_scale * c["logits"].mean(dim=1)

        def full_v7():
            h = base.emb(x)
            h = h + base.memory(h)
            h = h + mlp(h)
            c = base.ctm(h)
            h = h + c["latents"][:, -1]
            h = base.refine(h, detach_between_steps=True)["out"]
            h = h + base.adapter(h)
            return base.head(base.norm(h)) + base.aux_scale * c["logits"].mean(dim=1)

        def full_v7_attn():
            h = base.emb(x)
            h = h + base.memory(h)
            h = h + mlp(h)
            h = h + attn(h)
            c = base.ctm(h)
            h = h + c["latents"][:, -1]
            h = base.refine(h, detach_between_steps=True)["out"]
            h = h + base.adapter(h)
            return base.head(base.norm(h)) + base.aux_scale * c["logits"].mean(dim=1)

        def full_v7_loop_mem2():
            h = base.emb(x)
            h = h + base.memory(h)
            h = h + base.memory(h)  # 2e passe du mixer (poids partagés)
            h = h + mlp(h)
            c = base.ctm(h)
            h = h + c["latents"][:, -1]
            h = base.refine(h, detach_between_steps=True)["out"]
            h = h + base.adapter(h)
            return base.head(base.norm(h)) + base.aux_scale * c["logits"].mean(dim=1)

        total = {
            "full_base_d48": bench(full_base),
            "full_v7": bench(full_v7),
            "full_v7_attn": bench(full_v7_attn),
            "full_v7_loop_mem2": bench(full_v7_loop_mem2),
        }
    base_ms = total["full_base_d48"] * 1e3
    summary = {
        "setup": "batch=8, L=128, d_model=48, 1 thread CPU, torch.no_grad, 12 répétitions après 3 échauffements",
        "stage_ms": {k: round(v * 1e3, 3) for k, v in times.items()},
        "full_forward_ms": {k: round(v * 1e3, 3) for k, v in total.items()},
        "ratio_vs_base": {k: round(v / total["full_base_d48"], 3) for k, v in total.items()},
        "ratio_vs_v7": {k: round(v / total["full_v7"], 3) for k, v in total.items()},
        "note": "forward seul, sans backward ; la part des étages dans le pas d'entraînement "
                "suit à peu près le forward pour les Linears, mais la boucle Python de DeltaNet "
                "pèse plus lourd au mur qu'en MACs.",
    }
    out = AGENT_DIR / "mesures" / "profile_temps.json"
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
