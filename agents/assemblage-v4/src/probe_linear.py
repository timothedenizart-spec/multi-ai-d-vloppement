"""Corrige la mesure <grad_delta, delta> de la priorité 1 avec delta.retain_grad()."""
from __future__ import annotations

import json

import numpy as np
import torch
import torch.nn.functional as F

from common import ROOT, load_inputs, make_cfg, save_json
from pulse.langue import build_model
from pulse.tokenizer import token_batch
from probe_spec import forward_rest
from swarm_v2 import ensure_static
from v3_model import PulseV3


def main():
    torch.set_num_threads(1)
    tok, data = load_inputs()
    static = ensure_static(verbose=True)
    out = {"note": "perte LM seule, 2 batches de 1024 tokens (3603..3604), <grad_delta, delta> = variation linéarisée de la perte si le résidu spécialiste est ajouté", "per_seed": []}
    for seed in (0, 1, 2):
        payload = torch.load(ROOT / "work" / "full" / f"v3_B_frozen_s{seed}.pt",
                             map_location="cpu", weights_only=False)
        base = build_model(make_cfg(seed))
        model = PulseV3(base, static, seed=seed, with_bridges=True)
        model.load_state_dict(payload["model"], strict=True)
        cnt = np.load(ROOT / "work" / "full" / f"v3_counters_s{seed}.npz")
        model.spec.set_counters(cnt["n"], cnt["s"])
        model.train()
        model.zero_grad(set_to_none=True)
        lin = 0.0
        chars = 0
        dnorm_sq = 0.0
        rms_delta = 0.0
        nb = 0
        for b in (2, 3):
            x, y, yl = token_batch(data, 8, 128, 3601 + b, seed=seed)
            with torch.no_grad():
                h = model.base.emb(x)
                h = h + model.base.memory(h)
                h, tp, _ = model.bridge_forward(h)
                h_pre = h
                delta, _ = model.spec.forward_residual(h_pre, tp, mode="learned")
            delta = delta.detach().requires_grad_(True)
            logits = forward_rest(model, h_pre + delta)
            loss = F.cross_entropy(logits.reshape(-1, 1024), y.reshape(-1), reduction="sum")
            loss.backward()
            assert delta.grad is not None
            lin += float((delta.grad * delta.detach()).sum())
            dnorm_sq += float(delta.grad.detach().pow(2).sum())
            rms_delta += float(delta.detach().pow(2).mean().sqrt())
            chars += int(yl.sum())
            nb += 1
            model.zero_grad(set_to_none=True)
        row = {"seed": seed, "linearized_grad_dot_delta_nats_per_char": lin / chars,
               "linearized_grad_dot_delta_bpc": lin / (chars * np.log(2.0)),
               "grad_delta_norm": dnorm_sq ** 0.5, "delta_rms": rms_delta / nb,
               "chars": chars}
        out["per_seed"].append(row)
        print(f"[linear s{seed}] lin_bpc {row['linearized_grad_dot_delta_bpc']:+.7f} "
              f"grad_delta_norm {row['grad_delta_norm']:.3e} delta_rms {row['delta_rms']:.5g}", flush=True)
    out["aggregate"] = {
        k: {"mean": float(np.mean([r[k] for r in out["per_seed"]])),
            "std": float(np.std([r[k] for r in out["per_seed"]]))}
        for k in out["per_seed"][0] if k != "seed"
    }
    save_json(ROOT / "mesures" / "probe_linear.json", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
