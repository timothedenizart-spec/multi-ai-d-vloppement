"""Entrainement de reference R2 en un processus (boucle de train3.py, bareme fixe par pas).

Sert de temoin pour l'invariance et de mesure 'avant' (pic RSS d'un seul processus).
"""
import argparse
import hashlib
import json
import math
import os
import resource
import time

import numpy as np
import torch
import torch.nn.functional as F

import architecture as A

VOCAB = 1024
T = 256


def _sha_state(sd):
    h = hashlib.sha256()
    for k in sorted(sd):
        h.update(k.encode())
        h.update(sd[k].detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


def load_tokens(path):
    return torch.from_numpy(np.fromfile(path, dtype=np.uint16).astype("int64"))


def ref_train(train_path, steps=5, effective_batch=64, micro_batch=None, model="conv",
              width=76, lr=0.5, ema=0.998, seed=0, dtype="float32", threads=1,
              lr_schedule="cosine"):
    torch.set_num_threads(threads)
    if micro_batch is None:
        micro_batch = effective_batch
    assert effective_batch % micro_batch == 0
    n_micro = effective_batch // micro_batch
    data = load_tokens(train_path)
    torch.manual_seed(seed)
    m = A.build(model, d=width, n=VOCAB)
    if dtype == "float64":
        m = m.double()
    opt = torch.optim.SGD(m.parameters(), lr=lr, momentum=0.9, nesterov=True)
    ema_state = {k: v.detach().clone() for k, v in m.state_dict().items()}
    gen = torch.Generator().manual_seed(seed * 7919 + 13)
    losses = []
    t0 = time.time()
    for step in range(steps):
        idx = torch.randint(0, len(data) - T - 1, (effective_batch,), generator=gen)
        if n_micro == 1:
            # chemin direct: identique a train3.py (un seul gros lot)
            x = torch.stack([data[int(i):int(i) + T] for i in idx])
            y = torch.stack([data[int(i) + 1:int(i) + T + 1] for i in idx])
            logits, _ = m(x)
            loss = F.cross_entropy(logits.reshape(-1, VOCAB), y.reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            step_loss = float(loss.item())
        else:
            grads = {n: torch.zeros_like(p, dtype=torch.float64)
                     for n, p in m.named_parameters()}
            step_loss = 0.0
            for j in range(n_micro):
                sub = idx[j * micro_batch:(j + 1) * micro_batch]
                x = torch.stack([data[int(i):int(i) + T] for i in sub])
                y = torch.stack([data[int(i) + 1:int(i) + T + 1] for i in sub])
                logits, _ = m(x)
                loss = F.cross_entropy(logits.reshape(-1, VOCAB), y.reshape(-1))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                w = micro_batch / effective_batch
                for n, p in m.named_parameters():
                    if p.grad is not None:
                        grads[n].add_(p.grad.detach().to(torch.float64), alpha=w)
                step_loss += float(loss.item()) * w
            for n, p in m.named_parameters():
                p.grad = grads[n].to(p.dtype)
        if lr_schedule == "cosine":
            cur_lr = lr * 0.5 * (1 + math.cos(math.pi * min(step / max(1, steps), 1.0)))
        else:
            cur_lr = lr
        for g in opt.param_groups:
            g["lr"] = cur_lr
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            for k, e in ema_state.items():
                e.mul_(ema).add_(m.state_dict()[k], alpha=1 - ema)
        losses.append(step_loss)
    m.eval()
    with torch.no_grad():
        g = torch.Generator().manual_seed(4242)
        px = torch.randint(0, VOCAB, (8, 32), generator=g)
        probe = m(px)[0].detach().to(torch.float64).numpy()
    return {
        "losses": losses, "probe": probe,
        "model_sha256": _sha_state(m.state_dict()),
        "ema_sha256": _sha_state(ema_state),
        "wall_s": time.time() - t0,
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        "params": A.n_params(m),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-bin", required=True)
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--micro", type=int, default=None)
    ap.add_argument("--model", default="conv")
    ap.add_argument("--width", type=int, default=76)
    ap.add_argument("--lr", type=float, default=0.5)
    ap.add_argument("--ema", type=float, default=0.998)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--lr-schedule", default="cosine")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    r = ref_train(a.train_bin, a.steps, a.batch, a.micro, a.model, a.width, a.lr,
                  a.ema, a.seed, a.dtype, 1, a.lr_schedule)
    res = {k: r[k] for k in ("losses", "model_sha256", "ema_sha256", "wall_s",
                             "peak_rss_bytes", "params")}
    print(json.dumps(res))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
