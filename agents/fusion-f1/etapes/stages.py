"""Etapes moteur pour la brique fusion P.U.L.S.E.

Le code d'origine est dans ../code (importe sous le nom de paquet `pulse`).
Chaque fonction d'etape est appelee dans un worker separe par pulse_essaim.engine.
La reference monolithique (run_normal.py) appelle exactement les memes fonctions
de calcul (_train_core, _greedy_tokens), sans checkpoint intermediaire.
"""
import math
import os
import sys
import time
import types

import numpy as np
import torch
import torch.nn.functional as F

from pulse_essaim import ckpt
from pulse_essaim.measure import malloc_trim, rss_bytes

_ETAPES_DIR = os.path.dirname(os.path.abspath(__file__))
_CODE_DIR = os.path.join(os.path.dirname(_ETAPES_DIR), "code")
if "pulse" not in sys.modules:
    _pkg = types.ModuleType("pulse")
    _pkg.__path__ = [_CODE_DIR]
    sys.modules["pulse"] = _pkg
from pulse import data, tasks, model as M, train as T  # noqa: E402


# --------------------------------------------------------------------------- #
# Configurations mesurees
# --------------------------------------------------------------------------- #
ARMS = {
    "socle": {"adapter": False, "mem": False, "norm_out": False},
    "fusion": {"adapter": True, "mem": True, "norm_out": True},
}


def block_sizes(steps, blocks):
    base, rem = divmod(int(steps), int(blocks))
    return [base + (1 if i < rem else 0) for i in range(int(blocks))]


def make_initial(a):
    """Creation deterministe du modele, de l'optimiseur SGD-Nesterov et du RNG."""
    torch.set_num_threads(a.get("threads", 4))
    data.DATA = a["data_dir"]
    d = data.build()
    suite = tasks.TaskSuite(d["vocab"], seed=a.get("seed", 0))
    torch.manual_seed(a.get("seed", 0))
    cfg = ARMS[a["arm"]]
    m = M.Pulse(suite.v.total(), d=48, adapter=cfg["adapter"], mem=cfg["mem"],
                norm_out=cfg["norm_out"])
    opt = T.make_opt(m, a.get("lr", 0.2))
    rng = np.random.default_rng(a.get("seed", 0) + 1)
    return d, suite, m, opt, rng


def _state_dict(m, opt, rng, step, a, vocab):
    return {
        "model": m.state_dict(),
        "opt": opt.state_dict(),
        "step": int(step),
        "rng_state": rng.bit_generator.state,
        "seed": int(a.get("seed", 0)),
        "config": {
            "d": 48, "vocab": int(vocab), "adapter": ARMS[a["arm"]]["adapter"],
            "mem": ARMS[a["arm"]]["mem"], "norm_out": ARMS[a["arm"]]["norm_out"],
        },
    }


def _load_state(path, a):
    st = ckpt.load_torch(path)
    c = st["config"]
    torch.set_num_threads(a.get("threads", 4))
    m = M.Pulse(c["vocab"], d=c["d"], adapter=c["adapter"], mem=c["mem"],
                norm_out=c["norm_out"])
    m.load_state_dict(st["model"])
    opt = T.make_opt(m, a.get("lr", 0.2))
    opt.load_state_dict(st["opt"])
    rng = np.random.default_rng()
    rng.bit_generator.state = st["rng_state"]
    return m, opt, rng, st


def _train_core(m, opt, rng, ids, start_step, n_steps, total_steps, lr0, bs, seq_len):
    """Boucle identique a pulse.train.train_steps (SGD Nesterov, clip 1.0, cosinus).

    L'ordre des operations est conserve tel quel : pas de somme redecoupee.
    """
    losses = []
    t0 = time.time()
    m.train()
    for k in range(n_steps):
        step = start_step + k
        for g in opt.param_groups:
            g["lr"] = T.cosine_lr(step, total_steps, lr0)
        s = rng.integers(0, len(ids) - seq_len - 2, size=bs)
        X = np.stack([ids[j:j + seq_len] for j in s])
        Y = np.stack([ids[j + 1:j + seq_len + 1] for j in s])
        x = torch.as_tensor(X, dtype=torch.long)
        y = torch.as_tensor(Y, dtype=torch.long)
        logits, _ = m(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1),
                               ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.item()))
    dt = time.time() - t0
    return {
        "steps": n_steps, "step_start": start_step, "step_end": start_step + n_steps,
        "loss_first": float(np.mean(losses[:min(20, len(losses))])),
        "loss_last": float(np.mean(losses[-min(20, len(losses)):])),
        "compute_s": dt, "sec_per_step": dt / max(1, n_steps),
    }


# --------------------------------------------------------------------------- #
# Etapes du moteur
# --------------------------------------------------------------------------- #
def init_model(ctx):
    a = ctx["args"]
    t0 = time.time()
    d, suite, m, opt, rng = make_initial(a)
    vocab = suite.v.total()
    st = _state_dict(m, opt, rng, 0, a, vocab)
    out = os.path.join(ctx["out_dir"], "state.pt")
    ckpt.save_torch(out, st)
    return {
        "metrics": {
            "arm": a["arm"], "params": m.n_params(), "vocab": vocab,
            "seed": a.get("seed", 0), "compute_s": time.time() - t0,
            "rss_after": rss_bytes(), "state_bytes": os.path.getsize(out),
        },
        "alloc_bytes": int(m.n_params() * 4 * 3),
        "outputs": ["state.pt"],
        "note": "initialisation deterministe du modele, de l'optimiseur et du RNG",
    }


def train_block(ctx):
    a = ctx["args"]
    data.DATA = a["data_dir"]
    d = data.build()
    m, opt, rng, st = _load_state(ctx["inputs"]["state"], a)
    res = _train_core(m, opt, rng, d["train"], st["step"], a["steps"],
                      a["total_steps"], a.get("lr", 0.2), a.get("batch", 24),
                      a.get("seq_len", 128))
    new_st = _state_dict(m, opt, rng, st["step"] + a["steps"], a, st["config"]["vocab"])
    out = os.path.join(ctx["out_dir"], "state.pt")
    ckpt.save_torch(out, new_st)
    malloc_trim()
    return {
        "metrics": dict(res, arm=a["arm"], step_after=st["step"] + a["steps"],
                        compute_s=res["compute_s"], rss_after=rss_bytes(),
                        state_bytes=os.path.getsize(out)),
        "alloc_bytes": int(m.n_params() * 4 * 6 + a.get("batch", 24) * 128 * 3000),
        "outputs": ["state.pt"],
        "note": "bloc de N pas, poids+optimiseur+RNG checkpoints",
    }


def eval_split(ctx):
    a = ctx["args"]
    data.DATA = a["data_dir"]
    d = data.build()
    m, opt, rng, st = _load_state(ctx["inputs"]["state"], a)
    t0 = time.time()
    ev = T.lm_eval(m, d, a["split"])
    return {
        "metrics": {
            "arm": a["arm"], "split": a["split"], "step": st["step"],
            "bpc": ev["bpc"], "top1": ev["top1"], "chars": ev["chars"],
            "compute_s": time.time() - t0, "rss_after": rss_bytes(),
        },
        "alloc_bytes": int(m.n_params() * 4 * 2 + 40 * 128 * 1200 * 4),
        "outputs": [],
        "note": "bpc = bits predits / caracteres cibles, evaluation standard du code",
    }


@torch.no_grad()
def _greedy_tokens(m, ids, n_new):
    """Generation gloutonne deterministe (argmax) a partir d'une sequence d'ids."""
    m.eval()
    out = list(int(x) for x in ids)
    for _ in range(n_new):
        logits, _ = m(torch.as_tensor([out], dtype=torch.long))
        out.append(int(logits[0, -1].argmax().item()))
    return out


def gen_block(ctx):
    a = ctx["args"]
    data.DATA = a["data_dir"]
    d = data.build()
    m, opt, rng, st = _load_state(ctx["inputs"]["state"], a)
    if a["block"] == 0:
        start = a.get("prompt_start", 1000)
        prompt = d["test"][start:start + a.get("prompt_len", 16)]
        ids = [int(x) for x in prompt]
    else:
        ids = ckpt.load_json(ctx["inputs"]["ids"])["ids"]
    t0 = time.time()
    out_ids = _greedy_tokens(m, ids, a["n_new"])
    dt = time.time() - t0
    new_tokens = out_ids[len(ids):]
    idp = os.path.join(ctx["out_dir"], "ids.json")
    ckpt.save_json(idp, {"ids": out_ids, "new_tokens": new_tokens,
                         "arm": a["arm"], "block": a["block"]})
    return {
        "metrics": {
            "arm": a["arm"], "block": a["block"], "n_new": len(new_tokens),
            "total_ids": len(out_ids), "new_tokens": new_tokens,
            "compute_s": dt, "s_per_token": dt / max(1, len(new_tokens)),
            "rss_after": rss_bytes(),
        },
        "alloc_bytes": int(len(out_ids) * 12000 + m.n_params() * 4),
        "outputs": ["ids.json"],
        "note": "generation gloutonne, etat du modele repris du checkpoint",
    }
