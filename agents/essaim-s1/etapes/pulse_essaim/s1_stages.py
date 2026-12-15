#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fonctions d'etapes (workers) pour la brique S1 : donnees longues.

Chaque fonction recoit ctx = {spec, args, inputs, out_dir, run_dir} du moteur
d'etapes, charge ses entrees du disque, calcule, ecrit ses sorties, et rend
{metrics, alloc_bytes, outputs, note}. Les imports torch sont faits a
l'interieur des fonctions concernees : les etapes de corpus ne chargent pas
torch (pic memoire bas).
"""

from __future__ import annotations

import json
import os
import struct
import time

import numpy as np


# --------------------------------------------------------------------------- #
# Corpus long : une etape par livre, puis fusion
# --------------------------------------------------------------------------- #
def process_book_stage(ctx):
    from . import ckpt, s1_corpus

    a = ctx["args"]
    t0 = time.time()
    res = s1_corpus.process_book(a["raw_path"])
    payload = {
        "gutenberg_id": a["gutenberg_id"],
        "auteur": a["auteur"],
        "oeuvre": a["oeuvre"],
        "partie": a["partie"],
        "titre_gutenberg": res["titre_gutenberg"],
        "blocs": res["blocs"],
        "characters_bruts": res["characters_bruts"],
        "phrases": res["phrases"],
    }
    out_path = os.path.join(ctx["out_dir"], "book.json")
    size = ckpt.save_json(out_path, payload)
    compute = time.time() - t0
    return {
        "metrics": {
            "gutenberg_id": a["gutenberg_id"],
            "partie": a["partie"],
            "blocs": res["blocs"],
            "phrases_avant_dedup": len(res["phrases"]),
            "chars_avant_dedup": sum(len(s) for s in res["phrases"]),
            "characters_bruts": res["characters_bruts"],
            "book_bytes": size,
            "compute_s": compute,
        },
        "alloc_bytes": size * 3,
        "outputs": ["book.json"],
        "note": "nettoyage + decoupage en phrases d'un livre Gutenberg",
    }


def merge_corpus_stage(ctx):
    from . import ckpt, s1_corpus

    t0 = time.time()
    results = []
    for idx in range(len(s1_corpus.BOOKS)):
        path = ctx["inputs"][f"book_{idx:02d}"]
        d = ckpt.load_json(path)
        results.append({
            "titre_gutenberg": d["titre_gutenberg"],
            "blocs": d["blocs"],
            "characters_bruts": d["characters_bruts"],
            "phrases": d["phrases"],
        })
    bucket, _, per_book = s1_corpus.dedup_and_split(results)
    short_bucket = s1_corpus.make_short_bucket(bucket)
    s1_corpus.write_corpus_outputs(bucket, short_bucket, per_book, ctx["out_dir"])
    compute = time.time() - t0
    outputs = []
    for name in ("s1_long/train.txt", "s1_long/val.txt", "s1_long/test.txt",
                 "s1_short/train.txt", "s1_short/val.txt", "s1_short/test.txt",
                 "s1_corpus_stats.csv", "s1_corpus_stats.json"):
        outputs.append(name)
    total_bytes = sum(os.path.getsize(os.path.join(ctx["out_dir"], x)) for x in outputs)
    return {
        "metrics": {
            "livres": len(per_book),
            "phrases": {p: len(bucket[p]) for p in ("train", "val", "test")},
            "caracteres": {p: sum(len(s) for s in bucket[p]) for p in ("train", "val", "test")},
            "short_phrases": {p: len(short_bucket[p]) for p in ("train", "val", "test")},
            "output_bytes": total_bytes,
            "compute_s": compute,
        },
        "alloc_bytes": total_bytes * 2,
        "outputs": outputs,
        "note": "dedoublonnage dans l'ordre des livres, corpus long/court, stats",
    }


# --------------------------------------------------------------------------- #
# Tokenisation par paquets (moteur paquets-calcul)
# --------------------------------------------------------------------------- #
def encode_split_packets_stage(ctx):
    from . import s1_packets, s1_token

    a = ctx["args"]
    split = a["split"]
    t0 = time.time()
    lines = s1_token.load_lines(ctx["inputs"]["corpus"])
    tok = s1_token.get_tokenizer(a["tok_path"], None)
    bos_id = tok.token_to_id("[BOS]")
    eos_id = tok.token_to_id("[EOS]")
    dest = os.path.join(ctx["out_dir"], f"{split}_ids.bin")
    workdir = os.path.join(ctx["run_dir"], "packets", f"encode_{split}")
    info = s1_packets.encode_split_packets(workdir, lines, tok, bos_id, eos_id, dest)
    info["split"] = split
    info["compute_s"] = time.time() - t0
    return {
        "metrics": info,
        "alloc_bytes": int(info.get("rss_peak_sampled", 0)),
        "outputs": [f"{split}_ids.bin"],
        "note": "encodage BPE par paquets, ordre exact des lignes, garde disque",
    }


# --------------------------------------------------------------------------- #
# Entrainement par etapes (moteur d'etapes)
# --------------------------------------------------------------------------- #
def init_model_stage(ctx):
    from . import ckpt, s1_core

    a = ctx["args"]
    t0 = time.time()
    cfg = dict(a["config"])
    cfg["threads"] = a.get("threads", cfg.get("threads", 4))
    state = s1_core.init_state(cfg)
    out = os.path.join(ctx["out_dir"], "state.pt")
    ckpt.save_torch(out, state)
    compute = time.time() - t0
    n_params = int(sum(t.numel() for t in state["model"].values()))
    return {
        "metrics": {
            "params": n_params,
            "config": cfg,
            "state_bytes": os.path.getsize(out),
            "compute_s": compute,
        },
        "alloc_bytes": int(n_params * 4 * 4),
        "outputs": ["state.pt"],
        "note": "etat initial modele + AdamW + scheduler + RNG, checkpoint disque",
    }


def train_block_stage(ctx):
    from . import ckpt, measure, s1_core

    import torch

    a = ctx["args"]
    t0 = time.time()
    state = ckpt.load_torch(ctx["inputs"]["state"])
    cfg = state["config"]
    threads = a.get("threads", cfg.get("threads", 4))
    torch.set_num_threads(threads)
    model, cfg = s1_core.model_from_state(state, threads)
    opt, sched = s1_core.make_optimizer_scheduler(model, cfg["lr"], cfg["steps"])
    opt.load_state_dict(state["opt"])
    sched.load_state_dict(state["sched"])
    rng = np.random.default_rng()
    rng.bit_generator.state = state["rng"]
    torch.set_rng_state(state["torch_rng"])
    train_ids = np.memmap(a["train_ids"], dtype="<i8", mode="r")

    t_train = time.time()
    res = s1_core.train_steps(
        model, opt, sched, rng, train_ids, a["steps"],
        batch=cfg["batch"], seq=cfg["seq"], vocab=cfg["vocab"],
        log_fn=None,
    )
    compute = time.time() - t_train

    new_state = {
        "model": model.state_dict(),
        "opt": opt.state_dict(),
        "sched": sched.state_dict(),
        "rng": rng.bit_generator.state,
        "torch_rng": torch.get_rng_state().clone(),
        "step": int(state["step"]) + int(a["steps"]),
        "config": cfg,
        "seed": state["seed"],
    }
    out = os.path.join(ctx["out_dir"], "state.pt")
    ckpt.save_torch(out, new_state)
    total_compute = time.time() - t0
    return {
        "metrics": {
            "step_start": int(state["step"]),
            "step_end": int(state["step"]) + int(a["steps"]),
            "steps": int(a["steps"]),
            "batch": cfg["batch"],
            "seq": cfg["seq"],
            "loss_first": res["loss_first"],
            "loss_last": res["loss_last"],
            "loss_mean": res["loss_mean"],
            "loss_last100_mean": res["loss_last100_mean"],
            "compute_s": compute,
            "s_per_step": compute / max(1, int(a["steps"])),
            "state_bytes": os.path.getsize(out),
            "rss_after": measure.rss_bytes(),
            "worker_total_s": total_compute,
        },
        "alloc_bytes": int(sum(t.numel() * t.element_size() for t in new_state["model"].values())
                           + sum(t.numel() * t.element_size()
                                 for st in new_state["opt"]["state"].values()
                                 for t in st.values() if hasattr(t, "numel"))
                           + cfg["batch"] * cfg["seq"] * cfg["vocab"] * 4),
        "outputs": ["state.pt"],
        "note": "N mises a jour reelles ; poids + AdamW + scheduler + RNG sur disque",
    }


def eval_split_stage(ctx):
    from . import ckpt, s1_core, s1_packets

    import torch

    a = ctx["args"]
    split = a["split"]
    t0 = time.time()
    state = ckpt.load_torch(ctx["inputs"]["state"])
    cfg = state["config"]
    threads = a.get("threads", cfg.get("threads", 4))
    torch.set_num_threads(threads)
    model, cfg = s1_core.model_from_state(state, threads)
    model.eval()
    ids = np.fromfile(a["ids"], dtype="<i8")
    workdir = os.path.join(ctx["run_dir"], "packets", f"eval_{split}")
    acc, info = s1_packets.eval_split_packets(
        workdir, model, ids, seq=cfg["seq"], batch=cfg["batch"])
    metrics = {
        "split": split,
        "step": int(state["step"]),
        **s1_core.eval_metrics_from_acc(acc),
    }
    # Champs supplementaires pour verifier l'egalite exacte des flottants.
    metrics["loss_sum"] = acc["loss_sum"]
    metrics["loss_sum_hex"] = acc["loss_sum_hex"]
    metrics["acc"] = {k: v for k, v in acc.items() if k != "loss_sum_hex"}
    metrics["packets_info"] = info
    metrics["compute_s"] = time.time() - t0
    out = os.path.join(ctx["out_dir"], f"eval_{split}.json")
    payload = {
        "split": split, "step": int(state["step"]),
        "metrics": s1_core.eval_metrics_from_acc(acc),
        "loss_sum": acc["loss_sum"], "loss_sum_hex": acc["loss_sum_hex"],
        "acc": metrics["acc"], "packets": info,
    }
    ckpt.save_json(out, payload)
    return {
        "metrics": metrics,
        "alloc_bytes": int(info.get("rss_peak_sampled", 0)),
        "outputs": [f"eval_{split}.json"],
        "note": "evaluation par paquets, somme des pertes en ordre exact (lot par lot)",
    }


def grid_b_stage(ctx):
    from . import ckpt, s1_core

    import torch

    a = ctx["args"]
    t0 = time.time()
    state = ckpt.load_torch(ctx["inputs"]["state"])
    cfg = state["config"]
    threads = a.get("threads", cfg.get("threads", 4))
    torch.set_num_threads(threads)
    model, cfg = s1_core.model_from_state(state, threads)
    tok = s1_core.get_tokenizer(a["tok_path"], None)
    bos_id = tok.token_to_id("[BOS]")
    train_lines = s1_core.load_lines(ctx["inputs"]["train_corpus"])
    res = s1_core.grid_b_block(model, tok, bos_id, train_lines, seed=cfg["seed"])
    out = os.path.join(ctx["out_dir"], "grid_b.json")
    ckpt.save_json(out, res)
    return {
        "metrics": {
            "echantillons": res["grid_b"]["echantillons"],
            "corrects": res["grid_b"]["corrects"],
            "generated_word_in_vocab": res["generated_word_in_vocab"],
            "generated_words": res["generated_words"],
            "compute_s": time.time() - t0,
        },
        "alloc_bytes": 4 * 1024 * 1024,
        "outputs": ["grid_b.json"],
        "note": "30 echantillons deterministes + grille B (memes regles)",
    }


def fourgram_stage(ctx):
    from . import ckpt, s1_core

    import torch

    a = ctx["args"]
    t0 = time.time()
    state = ckpt.load_torch(ctx["inputs"]["state"])
    cfg = state["config"]
    threads = a.get("threads", cfg.get("threads", 4))
    torch.set_num_threads(threads)
    model, cfg = s1_core.model_from_state(state, threads)
    tok = s1_core.get_tokenizer(a["tok_path"], None)
    bos_id = tok.token_to_id("[BOS]")
    eos_id = tok.token_to_id("[EOS]")
    test_lines = s1_core.load_lines(ctx["inputs"]["test_corpus"])
    res = s1_core.four_gram_on_samples(
        model, tok, test_lines, bos_id, eos_id, n=30, seed=cfg["seed"] + 11)
    out = os.path.join(ctx["out_dir"], "fourgram.json")
    ckpt.save_json(out, res)
    summary = {k: v for k, v in res.items() if k != "details"}
    return {
        "metrics": {
            **summary,
            "compute_s": time.time() - t0,
        },
        "alloc_bytes": 4 * 1024 * 1024,
        "outputs": ["fourgram.json"],
        "note": "test des 4 jetons exacts sur 30 phrases (teacher forcing)",
    }


def export_model_stage(ctx):
    from . import ckpt, s1_core

    a = ctx["args"]
    state = ckpt.load_torch(ctx["inputs"]["state"])
    cfg = state["config"]
    model, cfg = s1_core.model_from_state(state, a.get("threads", cfg.get("threads", 4)))
    out = os.path.join(ctx["out_dir"], "model.pt")
    ckpt.save_torch(out, {
        "model": model.state_dict(), "config": cfg, "step": int(state["step"]),
    })
    return {
        "metrics": {
            "params": model.n_params(), "step": int(state["step"]),
            "bytes": os.path.getsize(out),
        },
        "alloc_bytes": int(model.n_params() * 4 * 2),
        "outputs": ["model.pt"],
        "note": "export du modele final (poids seuls)",
    }
