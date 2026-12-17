"""Sondes d'egalite et de vitesse (hors livrable final)."""
from __future__ import annotations
import hashlib, sys, time, os
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXEC = os.path.join(ROOT, "etape10-exec")
sys.path.insert(0, os.path.join(EXEC, "vendor", "socle_e1"))

from pulse.langue import LangueConfig, build_model
from pulse.tokenizer import TokenizedCorpus, token_batch


def make():
    cfg = LangueConfig(d_model=48, n_heads=2, n_subspaces=2, tie_output=True,
                       adapter_hidden=4842, vocab_size=1024, tokenizer="bpe1024_oov",
                       seq_len=128, batch_size=8, lr=3e-3, weight_decay=0.01,
                       grad_clip=1.0, seed=0, max_steps=2800, max_seconds=1e9,
                       eval_every=500, checkpoint_every=500, val_seq_len=128, val_batches=64)
    m = build_model(cfg)
    p = torch.load(os.path.join(EXEC, "work", "base", "base_s0.pt"),
                   map_location="cpu", weights_only=False)
    m.load_state_dict(p["model"])
    return m, cfg


def step_hash(m):
    h = hashlib.sha256()
    for k, v in m.state_dict().items():
        h.update(k.encode())
        h.update(v.detach().contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


def run(m, data, steps=4, opt_kw=None, seed=0, start=1):
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.01, **(opt_kw or {}))
    m.train()
    losses, grads = [], []
    t0 = time.perf_counter()
    times = []
    for s in range(start, start + steps):
        x, y, _ = token_batch(data, 8, 128, s, seed=seed)
        ts = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        logits = m(x)["logits"]
        loss = F.cross_entropy(logits.reshape(-1, 1024), y.reshape(-1))
        loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0))
        opt.step()
        times.append(time.perf_counter() - ts)
        losses.append(float(loss.detach()))
        gh = hashlib.sha256()
        for p in sorted(m.parameters(), key=lambda z: id(z)):
            pass
        grads.append(gnorm)
    return {"losses": losses, "grads": grads, "hash": step_hash(m),
            "ms": [round(t * 1000, 1) for t in times],
            "avg_ms": round(sum(times) / len(times) * 1000, 1)}


def reset(m):
    p = torch.load(os.path.join(EXEC, "work", "base", "base_s0.pt"),
                   map_location="cpu", weights_only=False)
    m.load_state_dict(p["model"])
    return m


def main():
    torch.set_num_threads(1)
    data = TokenizedCorpus.load(os.path.join(EXEC, "work", "e10_tok.pt"))
    m, cfg = make()
    base = run(m, data, steps=4)
    print("base", base)

    # AdamW foreach / fused
    for kw in ({"foreach": True}, {"foreach": False}, {"fused": True}):
        try:
            mm = reset(make()[0])
            r = run(mm, data, steps=4, opt_kw=kw)
            print("adamw", kw, r, "IDENT", (r["issues"] if False else (r["losses"] == base["losses"] and r["hash"] == base["hash"])))
        except Exception as e:
            print("adamw", kw, "ERR", type(e).__name__, e)


if __name__ == "__main__":
    main()
