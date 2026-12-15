"""Etapes moteur pour la brique 1 (socle de langue) et la brique 2 (normalisation)."""
import math
import os
import time

import numpy as np
import torch

from pulse_essaim import ckpt, lm
from pulse_essaim.measure import malloc_trim, rss_bytes


def tok_chars_from_vocab(vocab):
    return np.asarray([len(s) for s in vocab], dtype=np.uint8)


def init_model(ctx):
    a = ctx["args"]
    lm.set_threads(a.get("threads", 4))
    seed = a.get("seed", 123)
    torch.manual_seed(seed)
    t0 = time.time()
    m = lm.TinyLM(readout_norm=False)
    opt = lm.make_optimizer(m)
    state = {"model": m.state_dict(), "opt": opt.state_dict(), "step": 0,
             "config": m.cfg, "seed": seed}
    out = os.path.join(ctx["out_dir"], "state.pt")
    ckpt.save_torch(out, state)
    compute = time.time() - t0
    n = m.n_params()
    per_part = {
        "tok": m.tok.weight.numel(), "pos": m.pos.weight.numel(),
        "ln_f": sum(p.numel() for p in m.ln_f.parameters()),
        "head": sum(p.numel() for p in m.head.parameters()),
        "blocks": sum(p.numel() for p in m.blocks.parameters()),
    }
    return {
        "metrics": {"params": n, "params_reference": 605538, "delta": n - 605538,
                    "parts": per_part, "config": m.cfg,
                    "compute_s": compute, "rss_after": rss_bytes()},
        "alloc_bytes": int(n * 4 * 3), "outputs": ["state.pt"],
        "note": "etat initial du modele + optimiseur, checkpoint disque",
    }


def _load_state(path):
    st = ckpt.load_torch(path)
    m = lm.TinyLM(cfg=st["config"], readout_norm=st.get("readout_norm", False))
    m.load_state_dict(st["model"])
    opt = lm.make_optimizer(m)
    if st.get("opt") is not None:
        opt.load_state_dict(st["opt"])
    return m, opt, st


def train_block(ctx):
    a = ctx["args"]
    lm.set_threads(a.get("threads", 4))
    m, opt, st = _load_state(ctx["inputs"]["state"])
    ids = ckpt.load_npy(a["train_ids"], mmap_mode="r")
    t0 = time.time()
    res = lm.train_steps(m, opt, ids, st["step"], a["steps"], a["total_steps"],
                         seed=st.get("seed", 123) + 77, batch=a.get("batch", 16),
                         base_lr=a.get("lr", 3e-3), log_every=0)
    new_state = {"model": m.state_dict(), "opt": opt.state_dict(),
                 "step": st["step"] + a["steps"], "config": st["config"],
                 "seed": st.get("seed", 123), "readout_norm": m.readout_norm}
    out = os.path.join(ctx["out_dir"], "state.pt")
    ckpt.save_torch(out, new_state)
    compute = time.time() - t0
    train_bpc = (res["loss_last"] / math.log(2)) / a.get("chars_per_token", 1.0)
    return {
        "metrics": {"step_start": st["step"], "step_end": st["step"] + a["steps"],
                    "total_steps": a["total_steps"], "batch": a.get("batch", 16),
                    "loss_first": res["loss_first"], "loss_last": res["loss_last"],
                    "loss_mean": res["loss_mean"], "train_bpc_approx": train_bpc,
                    "compute_s": compute, "s_per_step": res["s_per_step"],
                    "tokens_per_s": res["tokens_per_s"],
                    "state_bytes": os.path.getsize(out), "rss_after": rss_bytes()},
        "alloc_bytes": int(m.n_params() * 4 * 6 + a.get("batch", 16) * 128 * 5000),
        "outputs": ["state.pt"], "note": "N mises a jour reelles, poids+Adam+pas checkpoints",
    }


def eval_split(ctx):
    a = ctx["args"]
    lm.set_threads(a.get("threads", 4))
    m, opt, st = _load_state(ctx["inputs"]["state"])
    ids = ckpt.load_npy(a["ids"])
    tok_chars = ckpt.load_npy(a["tok_chars"])
    t0 = time.time()
    res = lm.eval_bpc(m, ids, tok_chars, batch=a.get("batch", 32), max_tokens=a.get("max_tokens"))
    compute = time.time() - t0
    m.eval()
    return {
        "metrics": {"split": a["split"], "step": st["step"], "bpc": res["bpc"],
                    "bits_per_token": res["bits_per_token"], "tokens": res["tokens"],
                    "chars": res["chars"], "compute_s": compute, "rss_after": rss_bytes()},
        "alloc_bytes": int(a.get("batch", 32) * 128 * 1024 * 4 + m.n_params() * 4 * 2),
        "outputs": [], "note": "bpc = bits predits / caracteres cibles",
    }


def merge_into(ctx):
    """Fusionne un etat entraine dans le modele de reference (pour brique 7)."""
    a = ctx["args"]
    src = ckpt.load_torch(ctx["inputs"]["state"])
    m = lm.TinyLM(cfg=src["config"], readout_norm=src.get("readout_norm", False))
    m.load_state_dict(src["model"])
    out = os.path.join(ctx["out_dir"], "model.pt")
    ckpt.save_torch(out, {"model": m.state_dict(), "config": src["config"],
                          "readout_norm": src.get("readout_norm", False),
                          "step": src.get("step", 0)})
    return {"metrics": {"params": m.n_params(), "step": src.get("step", 0),
                        "bytes": os.path.getsize(out), "rss_after": rss_bytes()},
            "alloc_bytes": int(m.n_params() * 4 * 2), "outputs": ["model.pt"],
            "note": "export du modele final (poids seuls)"}


# --------------------------------------------------------------------------
# Brique 2 : normalisation avant lecture (+96 parametres)
# --------------------------------------------------------------------------
def add_readout_norm(ctx):
    a = ctx["args"]
    lm.set_threads(a.get("threads", 4))
    base = ckpt.load_torch(ctx["inputs"]["state"])
    torch.manual_seed(7)
    m = lm.TinyLM(cfg=base["config"], readout_norm=True)
    missing, unexpected = m.load_state_dict(base["model"], strict=False)
    # le reste du reseau est gele : seuls les 96 parametres de readout_ln s'entrainent
    for n, p in m.named_parameters():
        p.requires_grad = n.startswith("readout_ln.")
    n_train = sum(p.numel() for p in m.parameters() if p.requires_grad)
    n_extra = sum(p.numel() for n, p in m.named_parameters() if n.startswith("readout_ln."))
    n_total = m.n_params()
    # bpc avant entrainement de la normale (gamma=1, beta=0 : identite sur une sortie deja normalisee)
    before = {}
    if "test_ids" in a:
        test_ids = ckpt.load_npy(a["test_ids"])
        tok_chars = ckpt.load_npy(a["tok_chars"])
        before = lm.eval_bpc(m, test_ids, tok_chars, batch=32)
    ids = ckpt.load_npy(a["train_ids"], mmap_mode="r")
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-2)
    t0 = time.time()
    res = lm.train_steps(m, opt, ids, 0, a.get("steps", 200), a.get("steps", 200),
                         seed=91, batch=a.get("batch", 16), base_lr=1e-2)
    compute = time.time() - t0
    out = os.path.join(ctx["out_dir"], "state_norm.pt")
    ckpt.save_torch(out, {"model": m.state_dict(), "opt": None,
                          "step": base.get("step", 0), "config": base["config"],
                          "readout_norm": True,
                          "gamma_first8": m.readout_ln.weight.detach().numpy()[:8].tolist(),
                          "beta_first8": m.readout_ln.bias.detach().numpy()[:8].tolist()})
    return {
        "metrics": {"params_total": n_total, "extra_params": n_extra,
                    "params_trainable": n_train, "missing_keys": list(missing),
                    "steps": a.get("steps", 200), "loss_first": res["loss_first"],
                    "loss_last": res["loss_last"], "compute_s": compute,
                    "bpc_test_before": before.get("bpc"),
                    "rss_after": rss_bytes()},
        "alloc_bytes": int(n_total * 4 * 6), "outputs": ["state_norm.pt"],
        "note": "96 parametres ajoutes (gain+biais LayerNorm) avant la tete de lecture",
    }


def export_vocab_chars(ctx):
    a = ctx["args"]
    import pickle
    with open(ctx["inputs"]["state"], "rb") as f:
        d = pickle.load(f)
    state = d["state"]
    vocab = _vocab_strings(state)
    arr = tok_chars_from_vocab(vocab)
    out = os.path.join(ctx["out_dir"], "tok_chars.npy")
    ckpt.save_npy(out, arr)
    return {"metrics": {"vocab": len(vocab), "min_chars": int(arr.min()),
                        "max_chars": int(arr.max()), "mean_chars": float(arr.mean())},
            "alloc_bytes": int(arr.nbytes), "outputs": ["tok_chars.npy"],
            "note": "longueur en caracteres de chaque jeton (pour le bpc)"}


def _vocab_strings(state):
    id2s = list(state["base_vocab"])
    for a, b in state["merges"]:
        id2s.append(id2s[a] + id2s[b])
    return id2s
