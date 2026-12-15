"""Brique 8 : entrainement (mise a jour des poids), la partie la plus gourmande.

- naive_train_step : un pas sur un gros lot, toutes les activations gardees par
  autograd -> le RSS grimpe avec la taille du lot ; la garde arrete avant l'OOM.
- accum_stage     : un lot effectif est decoupe en micro-lots (par lots) ; les
  gradients s'accumulent sur disque (checkpoint) entre les etapes ; le RSS reste
  constant, que le lot effectif soit 128, 512 ou 2048.
"""
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from pulse_essaim import ckpt, lm
from pulse_essaim.measure import malloc_trim, rss_bytes


def _load_state(path):
    st = ckpt.load_torch(path)
    m = lm.TinyLM(cfg=st["config"], readout_norm=st.get("readout_norm", False))
    m.load_state_dict(st["model"])
    opt = lm.make_optimizer(m)
    if st.get("opt") is not None:
        opt.load_state_dict(st["opt"])
    grads = st.get("grads")
    if grads:
        for n, p in m.named_parameters():
            if n in grads:
                p.grad = grads[n].clone()
    return m, opt, st


@torch.enable_grad()
def naive_train_step(ctx):
    a = ctx["args"]
    lm.set_threads(a.get("threads", 4))
    torch.manual_seed(a.get("seed", 5))
    m = lm.TinyLM()
    opt = lm.make_optimizer(m, lr=1e-4)
    ids = ckpt.load_npy(a["train_ids"], mmap_mode="r")
    batch = a["batch"]
    rng = np.random.default_rng(1234)
    x, y = lm.get_batch(ids, rng, batch)
    t0 = time.time()
    logits = m(x)  # (batch, 128, 1024) : toutes les activations pour backward
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
    loss_val = float(loss.item())
    loss.backward()
    grad_norm = float(torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0))
    opt.step()
    compute = time.time() - t0
    metrics = {
        "batch": batch, "tokens": batch * lm.SEQ, "loss": loss_val,
        "grad_norm": grad_norm, "compute_s": compute,
        "tokens_per_s": batch * lm.SEQ / max(1e-9, compute),
        "params": m.n_params(), "rss_after": rss_bytes(),
    }
    return {"metrics": metrics, "alloc_bytes": int(batch * lm.SEQ * m.n_params() * 4 * 2),
            "outputs": [], "note": "un seul gros lot, graphe autograd complet en RAM"}


def accum_stage(ctx):
    a = ctx["args"]
    lm.set_threads(a.get("threads", 4))
    torch.manual_seed(a.get("seed", 5))
    m, opt, st = _load_state(ctx["inputs"]["state"])
    ids = ckpt.load_npy(a["train_ids"], mmap_mode="r")
    n_micro = a["micro_batches"]
    micro_bs = a.get("micro_batch", 16)
    do_step = a.get("do_step", False)
    seed = st.get("seed", 5)
    micro_done = st.get("micro_done", 0)
    loss_sum = st.get("loss_sum", 0.0)
    rng = np.random.default_rng(seed + 999 + micro_done)
    t0 = time.time()
    losses = []
    for k in range(n_micro):
        x, y = lm.get_batch(ids, rng, micro_bs)
        logits = m(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        (loss / n_micro).backward()
        losses.append(float(loss.item()))
        del logits, loss
    compute = time.time() - t0
    loss_mean = float(np.mean(losses))
    loss_sum += loss_mean * n_micro
    micro_done += n_micro
    grad_norm = None
    if do_step:
        grad_norm = float(torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0))
        opt.step()
        opt.zero_grad(set_to_none=True)
        st["step"] = st.get("step", 0) + 1
    grads = None
    if not do_step:
        grads = {n: p.grad.detach().clone() for n, p in m.named_parameters() if p.grad is not None}
    new_state = {"model": m.state_dict(), "opt": opt.state_dict(),
                 "step": st.get("step", 0), "config": st["config"], "seed": seed,
                 "grads": grads, "micro_done": micro_done, "loss_sum": loss_sum}
    out = os.path.join(ctx["out_dir"], "state.pt")
    ckpt.save_torch(out, new_state)
    grad_bytes = sum(g.nbytes for g in grads.values()) if grads else 0
    return {
        "metrics": {"micro_batches": n_micro, "micro_batch": micro_bs,
                    "effective_tokens_this_stage": n_micro * micro_bs * lm.SEQ,
                    "micro_done": micro_done, "do_step": bool(do_step),
                    "loss_mean": loss_mean, "grad_norm": grad_norm,
                    "compute_s": compute, "s_per_micro": compute / max(1, n_micro),
                    "grad_checkpoint_bytes": int(grad_bytes), "rss_after": rss_bytes()},
        "alloc_bytes": int(grad_bytes + m.n_params() * 4 * 5 + micro_bs * lm.SEQ * 5000),
        "outputs": ["state.pt"],
        "note": "micro-lots accumules ; gradients et modele sur disque entre etapes" if not do_step
                else "dernier micro-lot + pas d'optimiseur (poids mis a jour, gradients remis a zero)",
    }
