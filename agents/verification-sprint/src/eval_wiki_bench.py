"""Evalue les checkpoints 400 pas (graines 0..5) sur le banc Wikipedia independant.

Checkpoints relus dans les worktrees des rapports :
- base384  : sprint-ponts/work/full/sprint_base384_s*.pt
- mlp480   : sprint-ponts/work/full/sprint_mlp480_s*.pt
- moe      : veille-couches-raisonnement/work/proto_moe_s*.pt
- dense964 : veille-couches-raisonnement/work/proto_attn_wide_s*.pt

Meme protocole d'evaluation que les rapports : evaluate_phrases_batched,
batch 16, model.eval(), no_grad, bpc sur les phrases, 1 thread.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
AGENT = HERE.parent
WORKSPACE = HERE.parents[3]
SPRINT = WORKSPACE / "sprint-ponts" / "agents" / "sprint-ponts"
VEILLE = (WORKSPACE / "veille-couches-raisonnement" / "agents"
          / "veille-couches-raisonnement")
for p in (SPRINT / "vendor" / "socle_e1", SPRINT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
if str(VEILLE / "src") not in sys.path:
    sys.path.append(str(VEILLE / "src"))

from common import evaluate_phrases_batched, make_cfg  # noqa: E402
from pulse.langue import build_model  # noqa: E402
from sprint_model import PulseSprint  # noqa: E402
from proto_moe import PulseMoE  # noqa: E402
from proto_attn import PulseAttn  # noqa: E402


def load_rows(path: Path):
    return list(csv.DictReader(path.open(encoding="utf-8")))


def load_base(seed: int):
    payload = torch.load(SPRINT / "work" / "base" / f"base_s{seed}.pt",
                         map_location="cpu", weights_only=False)
    cfg = make_cfg(seed, max_steps=2800)
    base = build_model(cfg)
    base.load_state_dict(payload["model"], strict=True)
    base.eval()
    for p in base.parameters():
        p.requires_grad = False
    return base


def load_arm(arm: str, seed: int):
    base = load_base(seed)
    if arm in ("base384", "mlp480"):
        model = PulseSprint(base, variant=arm, hidden=384)
        ckpt = SPRINT / "work" / "full" / f"sprint_{arm}_s{seed}.pt"
    elif arm == "moe":
        model = PulseMoE(base, hidden=192, n_experts=4)
        ckpt = VEILLE / "work" / f"proto_moe_s{seed}.pt"
    elif arm == "dense964":
        model = PulseAttn(base, variant="wide", hidden=964, seed=seed)
        ckpt = VEILLE / "work" / f"proto_attn_wide_s{seed}.pt"
    else:
        raise ValueError(arm)
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model"], strict=True)
    model.eval()
    return model


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="base384,mlp480,moe,dense964")
    ap.add_argument("--seeds", default="0,1,2,3,4,5")
    args = ap.parse_args()
    torch.set_num_threads(1)
    tok_path = SPRINT / "assets" / "e10_bpe1024.json"
    oov_path = SPRINT / "assets" / "e10_bpe1024_oov.json"
    sys.path.insert(0, str(SPRINT / "vendor" / "socle_e1"))
    from pulse.tokenizer import BPETokenizer, BPECharFallback
    bpe = BPETokenizer.load(tok_path)
    tok = BPECharFallback.load(oov_path, bpe)
    benches = {name: load_rows(AGENT / "bench" / f"{name}.csv")
               for name in ("wiki_ext", "wiki_large")}
    out_dir = AGENT / "mesures"
    out_dir.mkdir(parents=True, exist_ok=True)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    for arm in arms:
        for seed in seeds:
            model = load_arm(arm, seed)
            ev = {}
            with torch.no_grad():
                for name, rows in benches.items():
                    r = evaluate_phrases_batched(model, tok, rows, batch_size=16)
                    ev[name] = {"bpc": r["test_bpc"], "tokens": r["test_tokens"],
                                "phrases": r["test_phrases"]}
            params = {"base": int(sum(p.numel() for p in model.base.parameters()))}
            if hasattr(model, "param_counts"):
                params.update(model.param_counts())
            elif hasattr(model, "moe"):
                params["bridge"] = int(sum(p.numel() for p in model.moe.parameters()))
            elif hasattr(model, "mlp"):
                params["bridge"] = int(sum(p.numel() for p in model.mlp.parameters()))
            rec = {"arm": arm, "seed": seed, "params": params, "eval": ev,
                   "protocol": {"base": f"base_s{seed}.pt (2800 pas)",
                                "checkpoint": str(ckpt_rel(arm, seed)),
                                "steps": 400, "start_batch": 2800, "lr_bridge": 0.003,
                                "batch_size": 16, "threads": 1,
                                "bench": "wiki_ext (232 / 10 800 jetons), wiki_large (116 / 4 611 jetons)"}}
            p = out_dir / f"wiki_bench_{arm}_s{seed}.json"
            p.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"[{arm} s{seed}] wiki_ext {ev['wiki_ext']['bpc']:.6f} "
                  f"wiki_large {ev['wiki_large']['bpc']:.6f}", flush=True)
    return 0


def ckpt_rel(arm: str, seed: int):
    if arm in ("base384", "mlp480"):
        return Path("sprint-ponts/agents/sprint-ponts/work/full") / f"sprint_{arm}_s{seed}.pt"
    if arm == "moe":
        return Path("veille-couches-raisonnement/agents/veille-couches-raisonnement/work") / f"proto_moe_s{seed}.pt"
    return Path("veille-couches-raisonnement/agents/veille-couches-raisonnement/work") / f"proto_attn_wide_s{seed}.pt"


if __name__ == "__main__":
    raise SystemExit(main())
