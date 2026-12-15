"""Etapes R2 (conv/GRU, BPE 1024) pour le moteur pulse_essaim.

Chaque etape est un processus separe. L'etat (poids, optimiseur SGD+Nesterov,
EMA, generateur de lots, gradients accumules en float64) vit sur disque.
"""
import hashlib
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

import architecture as A
from pulse_essaim import ckpt
from pulse_essaim.measure import rss_bytes, vmhwm_bytes

VOCAB = 1024
T = 256
B_OK = 64
T_OK = 256


def _set_threads(a):
    torch.set_num_threads(int(a.get("threads", 1)))


def _build_model(a):
    torch.manual_seed(int(a["seed"]))
    kw = {"n": VOCAB}
    if a.get("width"):
        kw["d"] = int(a["width"])
    m = A.build(a.get("model", "conv"), **kw)
    if a.get("dtype", "float32") == "float64":
        m = m.double()
    return m


def _load_state(path, a):
    st = ckpt.load_torch(path)
    torch.manual_seed(int(st["seed"]))
    kw = {"n": VOCAB}
    if st.get("width"):
        kw["d"] = int(st["width"])
    m = A.build(st["model_name"], **kw)
    if st.get("dtype", "float32") == "float64":
        m = m.double()
    m.load_state_dict(st["model"])
    opt = torch.optim.SGD(m.parameters(), lr=st["lr"], momentum=0.9, nesterov=True)
    opt.load_state_dict(st["opt"])
    gen = torch.Generator().manual_seed(0)
    gen.set_state(st["gen_state"])
    return m, opt, st, gen


def _save_state(st, path):
    st["gen_state"] = st["gen_state"].cpu()
    ckpt.save_torch(path, st)


def _load_tokens(path):
    return torch.from_numpy(np.fromfile(path, dtype=np.uint16).astype("int64"))


# --------------------------------------------------------------------------- #
def init_model(ctx):
    a = ctx["args"]
    _set_threads(a)
    t0 = time.time()
    m = _build_model(a)
    opt = torch.optim.SGD(m.parameters(), lr=float(a["lr"]), momentum=0.9, nesterov=True)
    ema = {k: v.detach().clone() for k, v in m.state_dict().items()}
    gen = torch.Generator().manual_seed(int(a["seed"]) * 7919 + 13)
    st = {
        "model": m.state_dict(), "opt": opt.state_dict(), "ema": ema,
        "step": 0, "losses": [], "pending": None,
        "model_name": a.get("model", "conv"), "width": int(a.get("width", 0)),
        "vocab": VOCAB, "seq": T, "lr": float(a["lr"]), "ema_decay": float(a.get("ema", 0.998)),
        "total_steps": int(a.get("total_steps", 10)), "seed": int(a["seed"]),
        "dtype": a.get("dtype", "float32"), "gen_state": gen.get_state(),
    }
    out = os.path.join(ctx["out_dir"], "state.pt")
    _save_state(st, out)
    npar = A.n_params(m)
    return {
        "metrics": {"params": npar, "step": 0, "model": st["model_name"],
                    "width": st["width"], "dtype": st["dtype"], "seed": st["seed"],
                    "compute_s": time.time() - t0, "rss_after": rss_bytes()},
        "alloc_bytes": int(npar * 4 * 5), "outputs": ["state.pt"],
        "note": "modele + SGD(Nesterov) + EMA + generateur, checkpoint disque",
    }


def train_part(ctx):
    """Une partie de paquet : accumule les gradients d'un ou plusieurs micro-lots.

    args: train_path, effective_batch, micro_batch, part, n_parts (par defaut 1),
    micro_per_part (inutile si part/n_parts fixes), lr_schedule 'cosine' ou 'constant',
    total_steps, seed_step (index du pas attendu).
    Les indices du gros lot sont tires UNE fois (meme appel torch.randint que la
    reference), puis dupliques et decoupes en micro-lots dans l'ordre exact 0..k-1.
    Les gradients sont additionnes en float64 dans cet ordre.
    """
    a = ctx["args"]
    _set_threads(a)
    m, opt, st, gen = _load_state(ctx["inputs"]["state"], a)
    data = _load_tokens(a["train_path"])
    t0 = time.time()
    step = int(st["step"])
    want_step = int(a["step"])
    assert step == want_step, f"state step {step} != expected {want_step}"

    eff = int(a["effective_batch"])
    micro = int(a["micro_batch"])
    assert eff % micro == 0
    n_micro = eff // micro
    n_parts = int(a.get("n_parts", 1))
    part = int(a["part"])
    per_part = n_micro // n_parts
    assert n_micro % n_parts == 0
    m0, m1 = part * per_part, (part + 1) * per_part

    # debut de paquet : tirage des indices (identiques a get_batch de train3py)
    if part == 0:
        idx = torch.randint(0, len(data) - T - 1, (eff,), generator=gen)
        pending = {"idx": idx, "grads": None, "loss_sum": 0.0, "micro_done": 0}
    else:
        pending = st["pending"]
        assert pending is not None and pending["micro_done"] == m0

    grads = pending["grads"]
    if grads is None:
        grads = {n: torch.zeros_like(p, dtype=torch.float64) for n, p in m.named_parameters()}
    loss_acc = float(pending["loss_sum"])
    micro_losses = []
    idx = pending["idx"]
    data_local = data
    for j in range(m0, m1):
        sub = idx[j * micro:(j + 1) * micro]
        x = torch.stack([data_local[int(i):int(i) + T] for i in sub])
        y = torch.stack([data_local[int(i) + 1:int(i) + T + 1] for i in sub])
        logits, _ = m(x)
        loss = F.cross_entropy(logits.reshape(-1, VOCAB), y.reshape(-1))
        m.zero_grad(set_to_none=True)
        loss.backward()
        w = micro / eff
        for n, p in m.named_parameters():
            if p.grad is not None:
                grads[n].add_(p.grad.detach().to(torch.float64), alpha=w)
        micro_losses.append(float(loss.item()))
        loss_acc += float(loss.item()) * w
        pending["micro_done"] = j + 1
        del logits, loss, x, y

    finished = (part == n_parts - 1)
    step_loss = None
    if finished:
        for n, p in m.named_parameters():
            p.grad = grads[n].to(p.dtype)
        # barème d'apprentissage fixe par pas (reproductible)
        total = int(st["total_steps"])
        if a.get("lr_schedule", "cosine") == "cosine":
            lr = st["lr"] * 0.5 * (1 + math.cos(math.pi * min(step / max(1, total), 1.0)))
        else:
            lr = st["lr"]
        for g in opt.param_groups:
            g["lr"] = lr
        grad_norm = float(torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0))
        opt.step()
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            for k, e in st["ema"].items():
                e.mul_(st["ema_decay"]).add_(m.state_dict()[k], alpha=1 - st["ema_decay"])
        step += 1
        step_loss = loss_acc
        st["step"] = step
        st["losses"].append({"step": step, "loss": step_loss, "lr": lr,
                             "grad_norm": grad_norm})
        st["model"] = m.state_dict()
        st["opt"] = opt.state_dict()
        st["pending"] = None
    else:
        pending["grads"] = grads
        pending["loss_sum"] = loss_acc
        st["pending"] = pending

    out = os.path.join(ctx["out_dir"], "state.pt")
    st["gen_state"] = gen.get_state()
    _save_state(st, out)
    compute = time.time() - t0
    metrics = {
        "step_before": want_step, "part": part, "n_parts": n_parts,
        "micro_range": [m0, m1], "n_micro_step": n_micro, "micro_batch": micro,
        "effective_batch": eff, "finished_step": finished,
        "step_after": step, "micro_losses": micro_losses,
        "loss_acc": loss_acc, "compute_s": compute,
        "s_per_micro": compute / max(1, m1 - m0), "rss_after": rss_bytes(),
    }
    if finished:
        metrics.update({"step_loss": step_loss, "lr": lr, "grad_norm": grad_norm,
                        "ema_decay": st["ema_decay"]})
    return {
        "metrics": metrics,
        "alloc_bytes": int(eff * micro * 0 + ((m1 - m0) * micro) * T * 5000),
        "outputs": ["state.pt"],
        "note": "gradients accumules en float64 dans l'ordre des micro-lots; "
                "optimiseur + EMA seulement au dernier morceau du paquet"
                if not finished else "dernier morceau: clip global, SGDNesterov, EMA, pas +1",
    }


# --------------------------------------------------------------------------- #
def _eval_groups(val, bs=B_OK, seq=T):
    groups = []
    for i in range(0, len(val) - seq - 1, bs * seq):
        chunk = val[i:i + bs * seq]
        nb = (len(chunk) - 1) // seq
        if nb == 0:
            break
        x = torch.stack([chunk[j * seq:(j + 1) * seq] for j in range(nb)])
        y = torch.stack([chunk[j * seq + 1:(j + 1) * seq + 1] for j in range(nb)])
        groups.append((x, y))
    return groups


@torch.no_grad()
def eval_chunk(ctx):
    a = ctx["args"]
    _set_threads(a)
    m, _opt, st, _gen = _load_state(ctx["inputs"]["state"], a)
    val = _load_tokens(a["val_path"])
    t0 = time.time()
    groups = _eval_groups(val, bs=int(a.get("bs", B_OK)), seq=int(a.get("seq", T)))
    k = int(a["chunk"])
    n = int(a["n_chunks"])
    m.eval()
    nll_sum, nt = 0.0, 0
    for gi in range(k, len(groups), n):
        x, y = groups[gi]
        logits, _ = m(x)
        nll_sum += F.cross_entropy(logits.reshape(-1, VOCAB), y.reshape(-1),
                                   reduction="sum").item()
        nt += y.numel()
    partial = {"chunk": k, "n_chunks": n, "nll_sum": nll_sum, "tokens": nt,
               "step": int(st["step"])}
    ckpt.save_json(os.path.join(ctx["out_dir"], "partial.json"), partial)
    return {
        "metrics": {**partial, "compute_s": time.time() - t0, "rss_after": rss_bytes()},
        "alloc_bytes": int(B_OK * T * VOCAB * 8), "outputs": ["partial.json"],
        "note": "somme partielle de la perte de validation (float64), pas de mise a jour",
    }


@torch.no_grad()
def eval_final(ctx):
    a = ctx["args"]
    t0 = time.time()
    n_chunks = int(a["n_chunks"])
    nll, nt = 0.0, 0
    parts = []
    for k in range(n_chunks):
        p = ckpt.load_json(ctx["inputs"][f"part{k}"])
        parts.append(p["nll_sum"])
        nll += p["nll_sum"]
        nt += p["tokens"]
    bpc = (nll / max(1, nt)) / a["chars_per_token"] / math.log(2)
    out = {"chunks": n_chunks, "partials": parts, "nll_sum": nll, "tokens": nt,
           "bpc": bpc, "chars_per_token": a["chars_per_token"], "step": a.get("step")}
    ckpt.save_json(os.path.join(ctx["out_dir"], "bpc.json"), out)
    return {
        "metrics": {"bpc": bpc, "nll_sum": nll, "tokens": nt, "compute_s": time.time() - t0,
                    "rss_after": rss_bytes()},
        "alloc_bytes": int(131480 * 8), "outputs": ["bpc.json"],
        "note": "somme des morceaux dans l'ordre 0..n-1, bpc final",
    }


@torch.no_grad()
def probe(ctx):
    a = ctx["args"]
    _set_threads(a)
    m, _opt, st, _gen = _load_state(ctx["inputs"]["state"], a)
    m.eval()
    g = torch.Generator().manual_seed(4242)
    x = torch.randint(0, VOCAB, (8, 32), generator=g)
    logits, _ = m(x)
    arr = logits.detach().to(torch.float64).numpy()
    ckpt.save_npy(os.path.join(ctx["out_dir"], "probe_logits.npy"), arr)
    return {
        "metrics": {"step": int(st["step"]), "shape": list(arr.shape),
                    "sum": float(arr.sum()), "rss_after": rss_bytes()},
        "alloc_bytes": int(arr.nbytes), "outputs": ["probe_logits.npy"],
        "note": "logits sur 8 x 32 jetons fixes (graine 4242), pour l'invariance",
    }


def _state_sha(sd):
    h = hashlib.sha256()
    for k in sorted(sd):
        t = sd[k].detach().contiguous().cpu()
        h.update(k.encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def export(ctx):
    a = ctx["args"]
    st = ckpt.load_torch(ctx["inputs"]["state"])
    out = {"step": st["step"], "losses": st["losses"], "model_name": st["model_name"],
           "width": st["width"], "dtype": st["dtype"], "seed": st["seed"],
           "lr": st["lr"], "ema_decay": st["ema_decay"],
           "model_sha256": _state_sha(st["model"]),
           "ema_sha256": _state_sha(st["ema"])}
    ckpt.save_json(os.path.join(ctx["out_dir"], "metrics.json"), out)
    return {
        "metrics": {"step": st["step"], "losses": st["losses"],
                    "rss_after": rss_bytes()},
        "alloc_bytes": int(131480 * 4), "outputs": ["metrics.json"],
        "note": "resume des pertes et metadonnees (sans poids)",
    }


def naive_step(ctx):
    """Un pas naif sur un gros lot (autograd garde tout) pour mesurer le pic RSS."""
    a = ctx["args"]
    _set_threads(a)
    torch.manual_seed(int(a.get("seed", 0)))
    m = _build_model(a)
    opt = torch.optim.SGD(m.parameters(), lr=0.5, momentum=0.9, nesterov=True)
    data = _load_tokens(a["train_path"])
    batch = int(a["batch"])
    g = torch.Generator().manual_seed(int(a.get("seed", 0)) * 7919 + 13)
    idx = torch.randint(0, len(data) - T - 1, (batch,), generator=g)
    t0 = time.time()
    x = torch.stack([data[int(i):int(i) + T] for i in idx])
    y = torch.stack([data[int(i) + 1:int(i) + T + 1] for i in idx])
    logits, _ = m(x)
    loss = F.cross_entropy(logits.reshape(-1, VOCAB), y.reshape(-1))
    opt.zero_grad(set_to_none=True)
    loss.backward()
    gn = float(torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0))
    opt.step()
    return {
        "metrics": {"batch": batch, "loss": float(loss.item()), "grad_norm": gn,
                    "compute_s": time.time() - t0, "rss_after": rss_bytes(),
                    "peak_so_far": vmhwm_bytes()},
        "alloc_bytes": int(batch * T * VOCAB * 8), "outputs": [],
        "note": "lot entier en RAM, graphe autograd complet",
    }


def alloc_chunks(ctx):
    """Alloue des blocs touches jusqu'a ce que la garde tue le worker (test 5,80 Go)."""
    a = ctx["args"]
    chunk = int(a.get("chunk_bytes", 64 * 1024 * 1024))
    blocks = []
    t0 = time.time()
    while True:
        b = torch.ones(chunk, dtype=torch.uint8)
        blocks.append(b)
    # jamais atteint
    return {"metrics": {"compute_s": time.time() - t0}, "alloc_bytes": len(blocks) * chunk,
            "outputs": [], "note": "test garde memoire"}
