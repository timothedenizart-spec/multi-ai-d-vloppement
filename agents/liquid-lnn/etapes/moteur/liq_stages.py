"""Étapes (workers) du moteur pulse_essaim pour la brique Liquid Neural Network.

Bras entraîné : `read` (module liquide + porte de lecture), dit `read4`.
Chaque étape recharge son état depuis le disque, calcule, écrit son état, puis meurt.
Le flux entraînement est identique à `experiments/train_lm.py` (mêmes tirages,
même optimiseur, même planificateur, même graine) : l'état checkpoints contient
aussi l'état du générateur de lots et celui de OneCycleLR pour que la découpe en
blocs donne exactement les mêmes mises à jour.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
# agents/liquid-lnn : contient pulse_lnn/ (code).
PACKAGE_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
# racine du depot : contient data/corpus (corpus local, non versionne).
PROJECT_ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
for _p in (PACKAGE_ROOT, PROJECT_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from pulse_essaim import ckpt  # noqa: E402
from pulse_essaim.measure import rss_bytes  # noqa: E402
from pulse_lnn.model import ModelConfig, TinyLM, lm_loss  # noqa: E402
from pulse_lnn.tokenizer import BPETokenizer  # noqa: E402
from pulse_lnn.utils import set_seed  # noqa: E402

ARMS = {"read4": ("read", 4), "base": ("base", 4), "wide": ("base", 4)}
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "corpus")


# --------------------------------------------------------------------------- #
# Données et helpers (identiques à experiments/train_lm.py)
# --------------------------------------------------------------------------- #
def load_data(data_dir: str = DATA_DIR) -> dict:
    tok = BPETokenizer.load(os.path.join(data_dir, "bpe.json"))
    ids, chars, tpc = {}, {}, {}
    for split in ("train", "val", "test"):
        with open(os.path.join(data_dir, f"{split}.txt"), encoding="utf-8") as f:
            txt = f.read()
        ids[split] = torch.tensor(tok.encode(txt), dtype=torch.long)
        chars[split] = len(txt)
        tpc[split] = len(ids[split]) / chars[split]
    return dict(tok=tok, ids=ids, chars=chars, tpc=tpc)


def batch_from(ids, batch: int, seqlen: int, gen: torch.Generator):
    ix = torch.randint(0, len(ids) - seqlen - 1, (batch,), generator=gen)
    return torch.stack([torch.as_tensor(ids[int(i):int(i) + seqlen + 1], dtype=torch.long)
                        for i in ix.tolist()])


@torch.no_grad()
def evaluate(model, ids, tpc, batch=32, seqlen=96, n_batches=30, gen=None) -> float:
    model.eval()
    gen = gen or torch.Generator().manual_seed(7)
    tot, chars = 0.0, 0.0
    for _ in range(n_batches):
        x = batch_from(ids, batch, seqlen, gen)
        loss = lm_loss(model(x), x)
        nt = (x.shape[1] - 1) * x.shape[0]
        tot += float(loss) * nt
        chars += nt / tpc
    model.train()
    return (tot / chars) / math.log(2)


def weight_hash(model) -> str:
    h = hashlib.sha256()
    for name, p in model.named_parameters():
        h.update(name.encode())
        h.update(p.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


def _build(cfg_dict: dict) -> TinyLM:
    return TinyLM(ModelConfig(**cfg_dict))


def _optimizer(model, lr):
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)


def _scheduler(opt, lr, total_steps):
    return torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=total_steps, pct_start=0.1)


# --------------------------------------------------------------------------- #
# Étapes
# --------------------------------------------------------------------------- #
def prepare_data(ctx):
    """Découpe et encode le corpus une fois, puis l'écrit en .npy sur disque."""
    t0 = time.time()
    data = load_data()
    outs = []
    for split in ("train", "val", "test"):
        p = os.path.join(ctx["out_dir"], f"{split}_ids.npy")
        ckpt.save_npy(p, data["ids"][split].numpy())
        outs.append(f"{split}_ids.npy")
    meta = {"chars": data["chars"], "tpc": data["tpc"],
            "tokens": {s: len(data["ids"][s]) for s in data["ids"]},
            "vocab_size": data["tok"].vocab_size}
    ckpt.save_json(os.path.join(ctx["out_dir"], "meta.json"), meta)
    outs.append("meta.json")
    return {
        "metrics": {**meta, "compute_s": time.time() - t0, "rss_after": rss_bytes()},
        "alloc_bytes": int(sum(t.numel() for t in data["ids"].values()) * 8),
        "outputs": outs,
        "note": "encodage BPE du corpus (train/val/test) vers .npy",
    }


def init_model(ctx):
    """Modèle, optimiseur, planificateur et générateur à l'état initial (graine fixe)."""
    a = ctx["args"]
    threads = a.get("threads", 2)
    torch.set_num_threads(threads)
    t0 = time.time()
    seed = a["seed"]
    set_seed(seed)
    mode, units = ARMS[a["arm"]]
    cfg = dict(vocab_size=a["vocab_size"], d_emb=a["d_emb"], d_hidden=a["d_hidden"],
               mode=mode, liquid_units=units, placebo_mid=a.get("placebo_mid", 0))
    model = _build(cfg)
    opt = _optimizer(model, a["lr"])
    sched = _scheduler(opt, a["lr"], a["total_steps"])
    gen = torch.Generator().manual_seed(seed)
    state = {"model": model.state_dict(), "opt": opt.state_dict(),
             "sched": sched.state_dict(), "gen": gen.get_state(),
             "step": 0, "cfg": cfg, "seed": seed, "lr": a["lr"],
             "total_steps": a["total_steps"]}
    out = os.path.join(ctx["out_dir"], "state.pt")
    ckpt.save_torch(out, state)
    n = model.n_params()
    compute = time.time() - t0
    return {
        "metrics": {"params": n, "liquid_params": model.liquid_params(),
                    "weight_hash": weight_hash(model), "cfg": cfg,
                    "compute_s": compute, "state_bytes": os.path.getsize(out),
                    "rss_after": rss_bytes()},
        "alloc_bytes": int(n * 4 * 3),
        "outputs": ["state.pt"],
        "note": "état initial modèle + AdamW + OneCycleLR + générateur",
    }


def train_block(ctx):
    """N pas d'entraînement réels depuis l'état disque, puis état suivant sur disque."""
    a = ctx["args"]
    threads = a.get("threads", 2)
    torch.set_num_threads(threads)
    st = ckpt.load_torch(ctx["inputs"]["state"])
    model = _build(st["cfg"])
    model.load_state_dict(st["model"])
    opt = _optimizer(model, st["lr"])
    # OneCycleLR (re)initialise le lr des groupes dans son constructeur : on recree
    # d'abord le planificateur, on restore son etat, puis on restore l'etat AdamW
    # (qui contient le lr courant exactement comme en execution normale).
    sched = _scheduler(opt, st["lr"], st["total_steps"])
    sched.load_state_dict(st["sched"])
    opt.load_state_dict(st["opt"])
    gen = torch.Generator()
    gen.set_state(st["gen"])
    ids = ckpt.load_npy(a["train_ids"], mmap_mode="r")
    batch, seqlen, steps = a["batch"], a["seqlen"], a["steps"]
    t0 = time.time()
    step_times, losses = [], []
    grad_max, unstable = 0.0, False
    for _ in range(steps):
        ts = time.perf_counter()
        x = batch_from(ids, batch, seqlen, gen)
        loss = lm_loss(model(x), x)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        grad_max = max(grad_max, gn)
        if not math.isfinite(float(loss.detach())) or not math.isfinite(gn):
            unstable = True
            break
        opt.step()
        sched.step()
        step_times.append(time.perf_counter() - ts)
        losses.append(float(loss.detach()))
    compute = time.time() - t0
    new_state = {"model": model.state_dict(), "opt": opt.state_dict(),
                 "sched": sched.state_dict(), "gen": gen.get_state(),
                 "step": st["step"] + steps, "cfg": st["cfg"],
                 "seed": st["seed"], "lr": st["lr"],
                 "total_steps": st["total_steps"]}
    out = os.path.join(ctx["out_dir"], "state.pt")
    ckpt.save_torch(out, new_state)
    return {
        "metrics": {"step_start": st["step"], "step_end": st["step"] + steps,
                    "loss_first": losses[0] if losses else None,
                    "loss_last": losses[-1] if losses else None,
                    "grad_norm_max": grad_max, "unstable": unstable,
                    "s_per_step_mean": (sum(step_times) / len(step_times)) if step_times else None,
                    "compute_s": compute, "weight_hash": weight_hash(model),
                    "state_bytes": os.path.getsize(out), "rss_after": rss_bytes()},
        "alloc_bytes": int(model.n_params() * 4 * 6 + batch * seqlen * 256),
        "outputs": ["state.pt"],
        "note": f"{steps} mises à jour réelles (poids+Adam+LR+générateur checkpoints)",
    }


def eval_split(ctx):
    """BPC (bits par caractère) sur val ou test, lots tirés avec la graine 7."""
    a = ctx["args"]
    torch.set_num_threads(a.get("threads", 2))
    st = ckpt.load_torch(ctx["inputs"]["state"])
    model = _build(st["cfg"])
    model.load_state_dict(st["model"])
    ids = ckpt.load_npy(a["ids"])
    tpc = a.get("tpc")
    if tpc is None:
        tpc = ckpt.load_json(a["meta"])["tpc"][a["split"]]
    t0 = time.time()
    bpc = evaluate(model, ids, tpc, n_batches=a.get("n_batches", 30))
    compute = time.time() - t0
    return {
        "metrics": {"split": a["split"], "step": st["step"], "bpc": bpc,
                    "weight_hash": weight_hash(model), "compute_s": compute,
                    "rss_after": rss_bytes()},
        "alloc_bytes": int(32 * 96 * 512 * 4 + model.n_params() * 4 * 2),
        "outputs": [],
        "note": "bpc = log2(perte) / caractères cibles",
    }


def export_model(ctx):
    """Exporte les poids seuls et l'empreinte SHA-256 des tenseurs."""
    a = ctx["args"]
    torch.set_num_threads(a.get("threads", 2))
    st = ckpt.load_torch(ctx["inputs"]["state"])
    model = _build(st["cfg"])
    model.load_state_dict(st["model"])
    out = os.path.join(ctx["out_dir"], "model_state.pt")
    ckpt.save_torch(out, {"model": model.state_dict(), "cfg": st["cfg"], "step": st["step"]})
    return {
        "metrics": {"params": model.n_params(), "step": st["step"],
                    "weight_hash": weight_hash(model),
                    "bytes": os.path.getsize(out), "rss_after": rss_bytes()},
        "alloc_bytes": int(model.n_params() * 4 * 2),
        "outputs": ["model_state.pt"],
        "note": "poids finaux seuls, pour comparaison bit à bit",
    }
