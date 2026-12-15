"""Etapes moteur pour la brique 1 : corpus BPE et encodage."""
import os
import pickle
import time

import numpy as np

from pulse_essaim import bpe, ckpt
from pulse_essaim.corpus import DATA
from pulse_essaim.measure import rss_bytes


def count_chunk(ctx):
    a = ctx["args"]
    path = a["path"]
    start, end = a["start"], a["end"]
    t0 = time.time()
    with open(path, "r", encoding="utf-8") as f:
        full = f.read()
    text = full[start:end]
    cnt = bpe.count_words(text)
    compute = time.time() - t0
    out = os.path.join(ctx["out_dir"], "counts.pkl")
    blob = pickle.dumps(cnt, protocol=4)
    ckpt.save_bytes(out, blob)
    return {
        "metrics": {"chars": len(text), "types": len(cnt), "tokens": int(sum(cnt.values())),
                    "counts_bytes": len(blob), "compute_s": compute, "rss_after": rss_bytes()},
        "alloc_bytes": len(blob) * 3, "outputs": ["counts.pkl"],
        "note": "comptage des mots types par bloc de texte",
    }


def merge_counts(ctx):
    a = ctx["args"]
    t0 = time.time()
    total = {}
    for p in a["count_files"]:
        with open(p, "rb") as f:
            c = pickle.load(f)
        for k, v in c.items():
            total[k] = total.get(k, 0) + v
    with open(os.path.join(ctx["run_dir"], "shared", "train.txt"), "r", encoding="utf-8") as f:
        text = f.read()
    base_vocab = bpe.base_vocab_of(text)
    state = bpe.initial_state(total, base_vocab)
    vocab_merges_target = a.get("vocab_size", 1024)
    n_to_do = vocab_merges_target - len(base_vocab)
    blob = pickle.dumps({"state": state, "n_merges_target": n_to_do}, protocol=4)
    ckpt.save_bytes(os.path.join(ctx["out_dir"], "bpe_state.pkl"), blob)
    compute = time.time() - t0
    return {
        "metrics": {"types": len(total), "tokens": int(sum(total.values())),
                    "base_vocab": len(base_vocab), "merges_to_do": n_to_do,
                    "state_bytes": len(blob), "compute_s": compute},
        "alloc_bytes": len(blob) * 2, "outputs": ["bpe_state.pkl"],
        "note": "fusion des compteurs + vocabulaire de base",
    }


def merge_block(ctx):
    a = ctx["args"]
    n_merges = a["n_merges"]
    t0 = time.time()
    with open(ctx["inputs"]["state"], "rb") as f:
        d = pickle.load(f)
    state = d["state"]
    before = len(state["merges"])
    new_state = bpe.train_merges(state, n_merges)
    done = len(new_state["merges"])
    blob = pickle.dumps({"state": new_state,
                         "n_merges_target": d["n_merges_target"]}, protocol=4)
    ckpt.save_bytes(os.path.join(ctx["out_dir"], "bpe_state.pkl"), blob)
    compute = time.time() - t0
    last = new_state["new_merges"][-1] if new_state["new_merges"] else None
    vocab = bpe._vocab_strings(new_state["base_vocab"], new_state["merges"])
    return {
        "metrics": {"merges_before": before, "merges_after": done,
                    "merges_done_this_stage": done - before,
                    "vocab_size": len(vocab),
                    "last_merge": (vocab[last[0]] + vocab[last[1]]) if last else None,
                    "state_bytes": len(blob), "compute_s": compute, "rss_after": rss_bytes()},
        "alloc_bytes": len(blob) * 3, "outputs": ["bpe_state.pkl"],
        "note": "bloc de fusions BPE, etat checkpointe",
    }


def encode_split(ctx):
    a = ctx["args"]
    split = a["split"]
    t0 = time.time()
    with open(ctx["inputs"]["state"], "rb") as f:
        d = pickle.load(f)
    state = d["state"]
    enc = bpe.Encoder(state["base_vocab"], state["merges"])
    path = os.path.join(ctx["run_dir"], "shared", f"{split}.txt")
    text = open(path, "r", encoding="utf-8").read()
    ids = enc.encode(text)
    arr = np.asarray(ids, dtype=np.uint16)
    out = os.path.join(ctx["out_dir"], f"{split}_ids.npy")
    ckpt.save_npy(out, arr)
    chars = len(text)
    tok_chars = np.asarray([len(s) for s in enc.vocab], dtype=np.uint8)
    compute = time.time() - t0
    # verification aller-retour sur un extrait
    sample = enc.decode(ids[:2000])
    original = text[:len(sample)]
    roundtrip = (sample == original)
    return {
        "metrics": {"split": split, "chars": chars, "tokens": int(arr.size),
                    "chars_per_token": chars / max(1, arr.size), "vocab": len(enc.vocab),
                    "roundtrip_2000_tokens": bool(roundtrip),
                    "ids_bytes": int(arr.nbytes), "compute_s": compute, "rss_after": rss_bytes()},
        "alloc_bytes": int(arr.nbytes + len(ids) * 8), "outputs": [f"{split}_ids.npy"],
        "note": "encodage BPE reel du texte, ids uint16",
    }


def vocab_check(ctx):
    a = ctx["args"]
    with open(ctx["inputs"]["state"], "rb") as f:
        d = pickle.load(f)
    state = d["state"]
    vocab = bpe._vocab_strings(state["base_vocab"], state["merges"])
    return {
        "metrics": {"vocab_size": len(vocab), "base_vocab": len(state["base_vocab"]),
                    "n_merges": len(state["merges"]),
                    "id_1023": vocab[1023] if len(vocab) > 1023 else None,
                    "vocab_tail": vocab[-8:]},
        "alloc_bytes": 0, "outputs": [], "note": "controle du vocabulaire 1024",
    }
