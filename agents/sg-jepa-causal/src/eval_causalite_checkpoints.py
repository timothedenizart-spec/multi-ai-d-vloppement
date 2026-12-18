"""Controle de causalite sur les checkpoints entrainees (9 runs).

Pour chaque bras et chaque graine, recharge le checkpoint final (work/ non
commite) et rejoue la perturbation des tokens futurs : pour chaque position t,
x[t+1:] est remplace et les logits aux positions <= t doivent rester
strictement identiques. Sortie : mesures/causalite_checkpoints.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import ROOT, load_base_model, load_tokenizer, load_corpus, save_json  # noqa: E402
from pulse.tokenizer import token_batch  # noqa: E402
from sgjepa_data import word_index_batch  # noqa: E402
from sgjepa_model import PulseSGJEPA  # noqa: E402
from train_sgjepa import DMLPModel  # noqa: E402


@torch.no_grad()
def check_checkpoint(arm: str, seed: int, tok, x: torch.Tensor) -> dict:
    ckpt = ROOT / "work" / "checkpoints" / f"{arm}_s{seed}.pt"
    base, _ = load_base_model(seed)
    if arm == "d_mlp384":
        model = DMLPModel(base)
    else:
        model = PulseSGJEPA(base, seed=seed, variant=arm, tok=tok)
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model"], strict=True)
    model.eval()
    seq = x.shape[1]
    widx0, _ = word_index_batch(x, tok)
    base_logits = model(x, word_index=widx0)["logits"]
    ar = torch.arange(seq).unsqueeze(0)
    max_diff = 0.0
    worst_t = None
    gate_norm = None
    if getattr(model, "injector", None) is not None:
        gate_norm = float(model.injector.gate.detach().norm())
    for t in range(seq - 1):
        xp = x.clone()
        xp[:, t + 1:] = (xp[:, t + 1:] + 137 + 17 * ar[:, t + 1:]) % 1024
        widxp, _ = word_index_batch(xp, tok)
        lp = model(xp, word_index=widxp)["logits"]
        diff = (base_logits[:, : t + 1] - lp[:, : t + 1]).abs().max().item()
        if diff > max_diff:
            max_diff, worst_t = diff, t
    return {"checkpoint": str(ckpt.relative_to(ROOT.parents[2])),
            "gate_norm": gate_norm, "max_abs_diff_logits_past": float(max_diff),
            "worst_t": worst_t, "causal": bool(max_diff == 0.0)}


def main() -> int:
    torch.manual_seed(0)
    torch.set_num_threads(1)
    tok = load_tokenizer()
    data = load_corpus()
    x, _, _ = token_batch(data, 2, 32, 3601, seed=0)
    out = {"batch": 2, "seq": 32, "real_batch_step": 3601, "runs": {}, "passed": True}
    for arm in ("ctrl", "d_mlp384", "sgjepa_gru"):
        for seed in (0, 1, 2):
            r = check_checkpoint(arm, seed, tok, x)
            out["runs"][f"{arm}_s{seed}"] = r
            out["passed"] = out["passed"] and r["causal"]
    save_json(ROOT / "mesures" / "causalite_checkpoints.json", out)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0 if out["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
