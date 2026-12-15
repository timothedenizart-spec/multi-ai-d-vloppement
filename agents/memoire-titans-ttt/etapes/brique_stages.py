"""Étapes de la brique pour le moteur pulse_essaim.engine.

Chaque fonction d'étape reçoit un contexte `ctx` du worker (processus séparé),
charge ses entrées depuis les checkpoints disque, exécute, écrit ses sorties,
et meurt : toute la RAM est rendue à l'OS avant l'étape suivante.
"""
from __future__ import annotations

import os
import struct
import time

import numpy as np
import torch

import bootstrap  # noqa: F401
from brique_etapes import (SEED, STEPS_R, T_CTX, VOCAB, W_REPLAY, build_titans_model,
                           build_ttt_model, ctx_tokens, eval_metrics, init_mem_state,
                           init_runtime, init_ttt_state, load_bufA, load_bufB,
                           load_data, make_bufA, make_bufB, make_opt_A, make_opt_B,
                           mem_hidden, mem_write_read, n_mem, n_ttt, save_bufA,
                           save_bufB, step_A, step_B, step_C, ttt_step)
from pulse_essaim import ckpt  # noqa: E402
from pulse.model import build, count_params  # noqa: E402
from pulse.train import set_seed  # noqa: E402


def _shared(ctx, name):
    d = os.path.join(ctx["run_dir"], "shared")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, name)


# --------------------------------------------------------------------------- #
# Axe R : rejeu A -> B -> C
# --------------------------------------------------------------------------- #
def init_R(ctx):
    a = ctx["args"]
    init_runtime()
    tr, _va, _te, _nch, vocab = load_data()
    seed = a.get("seed", SEED)
    vocab = a.get("vocab", vocab)
    set_seed(seed)
    model = build("titans", vocab)
    state = {
        "model": model.state_dict(), "seed": seed, "vocab": vocab,
        "phase": None, "step": 0, "opt": None, "rng": None,
    }
    out = os.path.join(ctx["out_dir"], "state.pt")
    ckpt.save_torch(out, state)
    bufA = make_bufA(tr, seed)
    nbA = save_bufA(_shared(ctx, "bufA.npy"), bufA)
    bufB = make_bufB(seed)
    nbB = save_bufB(_shared(ctx, "bufB.npz"), bufB)
    return {
        "metrics": {"params": count_params(model), "bufA_bytes": nbA, "bufB_bytes": nbB,
                    "seed": seed, "vocab": vocab},
        "alloc_bytes": int(count_params(model) * 4 * 3),
        "outputs": ["state.pt"],
        "note": "modèle initial + tampon de rejeu A (48 fenêtres) et épisodes B sur disque",
    }


def train_R(ctx):
    a = ctx["args"]
    ph = a["phase"]
    k = int(a["steps"])
    total = int(a.get("total", STEPS_R))
    seed = a.get("seed", SEED)
    init_runtime()
    st = ckpt.load_torch(ctx["inputs"]["state"])
    vocab = st["vocab"]
    model = build("titans", vocab)
    model.load_state_dict(st["model"])
    model.train()
    if st.get("phase") != ph:
        opt = make_opt_A(model) if ph == "A" else make_opt_B(model)
        rng_seed = seed if ph == "A" else (4242 if ph == "B" else 5151)
        gen = np.random.default_rng(rng_seed)
        step0 = 0
    else:
        opt = make_opt_A(model) if ph == "A" else make_opt_B(model)
        opt.load_state_dict(st["opt"])
        gen = np.random.default_rng()
        gen.bit_generator.state = st["rng"]
        step0 = int(st["step"])
    tr = load_data()[0]
    bufA = load_bufA(_shared(ctx, "bufA.npy")) if ph in ("B", "C") else None
    bufB = load_bufB(_shared(ctx, "bufB.npz")) if ph == "C" else None
    losses = []
    t0 = time.time()
    for j in range(k):
        step = step0 + j
        if ph == "A":
            loss = step_A(model, opt, tr, gen, step, total)
        elif ph == "B":
            loss = step_B(model, opt, bufA, gen, step, total, W_REPLAY)
        else:
            loss = step_C(model, opt, bufA, bufB, gen, step, total, W_REPLAY)
        losses.append(loss)
    compute = time.time() - t0
    new_state = {
        "model": model.state_dict(), "seed": st["seed"], "vocab": vocab,
        "phase": ph, "step": step0 + k, "opt": opt.state_dict(),
        "rng": gen.bit_generator.state,
    }
    ckpt.save_torch(os.path.join(ctx["out_dir"], "state.pt"), new_state)
    ckpt.save_json(os.path.join(ctx["out_dir"], "losses.json"),
                   {"phase": ph, "step_start": step0, "losses": losses})
    return {
        "metrics": {
            "phase": ph, "step_start": step0, "step_end": step0 + k,
            "loss_first": losses[0], "loss_last": losses[-1],
            "loss_mean": float(np.mean(losses)), "compute_s": compute,
        },
        "alloc_bytes": int(count_params(model) * 4 * 6 + 32 * 128 * 1024),
        "outputs": ["state.pt", "losses.json"],
        "note": f"{ph} : {k} pas avec rejeu 10 % ; poids + Adam + état RNG sur disque",
    }


def eval_R(ctx):
    a = ctx["args"]
    which = a["which"]
    init_runtime()
    st = ckpt.load_torch(ctx["inputs"]["state"])
    model = build("titans", st["vocab"])
    model.load_state_dict(st["model"])
    _tr, va, _te, nch, _v = load_data()
    t0 = time.time()
    m = eval_metrics(model, va, nch, which)
    compute = time.time() - t0
    m = dict(m)
    m["compute_s"] = compute
    ckpt.save_json(os.path.join(ctx["out_dir"], "metrics.json"), m)
    return {
        "metrics": m,
        "alloc_bytes": int(count_params(model) * 4 * 2),
        "outputs": ["metrics.json"],
        "note": f"évaluation sorties brique après {which}",
    }


# --------------------------------------------------------------------------- #
# Axe M : écriture / lecture de la mémoire Titans à long terme
# --------------------------------------------------------------------------- #
def init_M(ctx):
    a = ctx["args"]
    init_runtime()
    n_total = int(a.get("n_ctx", n_mem()))
    vocab = int(a.get("vocab", VOCAB))
    seed = int(a.get("seed", SEED))
    model = build_titans_model(vocab, seed)
    state = {"stream": init_mem_state(), "processed": 0}
    ckpt.save_torch(os.path.join(ctx["out_dir"], "state.pt"), state)
    return {
        "metrics": {"n_ctx": n_total, "seed": seed, "vocab": vocab,
                    "params": count_params(model), "record_bytes": 32 * 32 * 4 + 128 * 4 + 8},
        "alloc_bytes": 32 * 32 * 4 * 2,
        "outputs": ["state.pt"],
        "note": "mémoire M,S initiale (zéros) sur disque ; modèle Titans seed 1337",
    }


def mem_stage(ctx):
    a = ctx["args"]
    start = int(a["start"])
    count = int(a["count"])
    seed = int(a.get("seed", SEED))
    vocab = int(a.get("vocab", VOCAB))
    init_runtime()
    st = ckpt.load_torch(ctx["inputs"]["state"])
    stream = st["stream"]
    model = build_titans_model(vocab, seed)
    tr = load_data()[0]
    t0 = time.time()
    with torch.no_grad():
        hs = [mem_hidden(model, ctx_tokens(tr, start + j)) for j in range(count)]
        recs = bytearray()
        for h in hs:
            stream, rec = mem_write_read(model, stream, h)
            recs += rec
    compute = time.time() - t0
    energies = [struct.unpack("<d", recs[k * (32 * 32 * 4 + 128 * 4 + 8) + (32 * 32 * 4 + 128 * 4):
                              (k + 1) * (32 * 32 * 4 + 128 * 4 + 8)])[0] for k in range(count)]
    ckpt.save_torch(os.path.join(ctx["out_dir"], "state.pt"),
                    {"stream": stream, "processed": start + count})
    with open(os.path.join(ctx["out_dir"], "records.bin"), "wb") as f:
        f.write(recs)
    ckpt.save_json(os.path.join(ctx["out_dir"], "stage_metrics.json"),
                   {"start": start, "count": count, "compute_s": compute,
                    "energy_sum": sum(energies)})
    return {
        "metrics": {"start": start, "count": count, "compute_s": compute,
                    "energy_sum": float(sum(energies)), "records_bytes": len(recs)},
        "alloc_bytes": int(count * (128 * 128 * 4 + 32 * 32 * 4 + 128 * 4)),
        "outputs": ["state.pt", "records.bin", "stage_metrics.json"],
        "note": f"contextes {start}..{start + count - 1} écrits et lus dans M,S ; état sur disque",
    }


# --------------------------------------------------------------------------- #
# Axe T : adaptation en test (TTT)
# --------------------------------------------------------------------------- #
def init_T(ctx):
    a = ctx["args"]
    init_runtime()
    vocab = int(a.get("vocab", VOCAB))
    seed = int(a.get("seed", SEED))
    n_total = int(a.get("n_blocks", n_ttt()))
    m = build_ttt_model(vocab, seed)
    state = {"stream": init_ttt_state(), "processed": 0}
    ckpt.save_torch(os.path.join(ctx["out_dir"], "state.pt"), state)
    return {
        "metrics": {"n_blocks": n_total, "seed": seed, "vocab": vocab,
                    "params": count_params(m)},
        "alloc_bytes": int(count_params(m) * 4 * 3),
        "outputs": ["state.pt"],
        "note": "état TTT initial (V=0) sur disque ; modèle TTT seed 1337",
    }


def ttt_stage(ctx):
    a = ctx["args"]
    start = int(a["start"])
    count = int(a["count"])
    seed = int(a.get("seed", SEED))
    vocab = int(a.get("vocab", VOCAB))
    init_runtime()
    st = ckpt.load_torch(ctx["inputs"]["state"])
    stream = st["stream"]
    model = build_ttt_model(vocab, seed)
    va = load_data()[1]
    recs = bytearray()
    losses = []
    t0 = time.time()
    for j in range(count):
        stream, rec, loss = ttt_step(model, stream, va, start + j)
        recs += rec
        losses.append(loss)
    compute = time.time() - t0
    ckpt.save_torch(os.path.join(ctx["out_dir"], "state.pt"),
                    {"stream": stream, "processed": start + count})
    with open(os.path.join(ctx["out_dir"], "records.bin"), "wb") as f:
        f.write(recs)
    ckpt.save_json(os.path.join(ctx["out_dir"], "stage_metrics.json"),
                   {"start": start, "count": count, "compute_s": compute, "losses": losses})
    return {
        "metrics": {"start": start, "count": count, "compute_s": compute,
                    "loss_first": losses[0], "loss_last": losses[-1],
                    "records_bytes": len(recs)},
        "alloc_bytes": int(count * (128 * 128 * 4 + 16 * 128 * 4 + 128 * 4)),
        "outputs": ["state.pt", "records.bin", "stage_metrics.json"],
        "note": f"blocs TTT {start}..{start + count - 1} adaptés ; V transporté sur disque",
    }
