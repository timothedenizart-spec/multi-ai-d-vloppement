"""Sondes des pistes rejetees : AdamW fused/foreach sur les formes reelles du socle."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
AGENT = HERE.parents[1]
EXEC = AGENT.parent / "etape10-exec"
sys.path.insert(0, str(EXEC / "src"))
sys.path.insert(0, str(EXEC / "vendor" / "socle_e1"))
from pulse.langue import LangueConfig, build_model  # noqa: E402


def main():
    torch.set_num_threads(1)
    cfg = LangueConfig(d_model=48, n_heads=2, n_subspaces=2, tie_output=True,
                       adapter_hidden=4842, vocab_size=1024, tokenizer="bpe1024_oov",
                       seq_len=128, batch_size=8, lr=3e-3, weight_decay=0.01, grad_clip=1.0,
                       seed=0, max_steps=2800, max_seconds=1e9, eval_every=500,
                       checkpoint_every=500, val_seq_len=128, val_batches=64)
    base = build_model(cfg)
    pen = {k: p.detach().clone() for k, p in base.named_parameters()}
    gen = torch.Generator().manual_seed(42)
    grads = {k: torch.randn(v.shape, generator=gen) * 0.001 for k, v in pen.items()}
    resultats = {}
    for nom, kwargs in (("defaut", {}), ("foreach_true", {"foreach": True}),
                        ("fused_true", {"fused": True})):
        m = build_model(cfg)
        m.load_state_dict({"state_dict": None} if False else m.state_dict())
        with torch.no_grad():
            for k, p in m.named_parameters():
                p.copy_(pen[k])
                p.grad = grads[k].clone()
        opt = torch.optim.AdamW(m.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay,
                                **kwargs)
        t0 = time.perf_counter()
        c0 = time.process_time()
        for _ in range(50):
            opt.step()
        wall = (time.perf_counter() - t0) / 50 * 1000
        cpu = (time.process_time() - c0) / 50 * 1000
        sd = {k: p.detach().clone() for k, p in m.named_parameters()}
        resultats[nom] = {"ms_wall_par_pas": wall, "ms_cpu_par_pas": cpu, "poids": sd}
    ref = resultats["defaut"]["poids"]
    out = {"iterations": 50, "lr": cfg.lr, "wd": cfg.weight_decay}
    for nom, r in resultats.items():
        eq = all(torch.equal(ref[k], r["poids"][k]) for k in ref)
        diff = max(float((ref[k] - r["poids"][k]).abs().max()) for k in ref)
        out[nom] = {"ms_wall_par_pas": r["ms_wall_par_pas"],
                    "ms_cpu_par_pas": r["ms_cpu_par_pas"],
                    "poids_identiques_50_pas": bool(eq), "diff_max": diff}
    p = AGENT / "mesures" / "sondes_rejetees.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
