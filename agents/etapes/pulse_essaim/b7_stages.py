"""Brique 7 : generation de texte par blocs avec cache KV sur disque + bpc 3 graines."""
import math
import os
import pickle
import time

import numpy as np
import torch

from pulse_essaim import ckpt, lm
from pulse_essaim.measure import rss_bytes


def _model(path):
    src = ckpt.load_torch(path)
    m = lm.TinyLM(cfg=src["config"], readout_norm=src.get("readout_norm", False))
    m.load_state_dict(src["model"])
    m.eval()
    return m, src


def _vocab(a):
    with open(a["bpe_state"], "rb") as f:
        d = pickle.load(f)
    state = d["state"]
    id2s = list(state["base_vocab"])
    for x, y in state["merges"]:
        id2s.append(id2s[x] + id2s[y])
    return id2s


def gen_block(ctx):
    a = ctx["args"]
    lm.set_threads(4)
    t_import = time.time()
    model, src = _model(a["model_path"])
    vocab = _vocab(a)
    seed = a["seed"]
    block = a["block"]
    n_new = a["n_new"]
    prompt = a["prompt"]
    if block == 0:
        ids = list(prompt)
        kv = None
    else:
        ids = ckpt.load_json(ctx["inputs"]["ids"])["ids"]
        kv = ckpt.load_torch(ctx["inputs"]["kv"])["kv"]
    g = torch.Generator().manual_seed(seed * 1000 + block + 17)
    t0 = time.time()
    ids2, kv2 = lm.generate_block(model, ids, g, n_new, temperature=a.get("temp", 0.8),
                                  top_k=a.get("top_k", 40), kv=kv)
    compute = time.time() - t0
    new_tokens = ids2[len(ids):]
    ids2 = ids2[:lm.SEQ]
    text = vocab and "".join(vocab[i] for i in ids2)
    new_text = "".join(vocab[i] for i in new_tokens)
    idp = os.path.join(ctx["out_dir"], "ids.json")
    ckpt.save_json(idp, {"ids": ids2, "generated_this_stage": new_tokens,
                         "total_generated": len(ids2) - len(prompt), "seed": seed,
                         "block": block})
    kvp = os.path.join(ctx["out_dir"], "kv.pt")
    ckpt.save_torch(kvp, {"kv": kv2, "seed": seed, "block": block})
    txtp = os.path.join(ctx["out_dir"], "text.txt")
    ckpt.save_bytes(txtp, text.encode("utf-8"))
    kv_bytes = sum(t.nbytes for pair in kv2 for t in pair)
    return {
        "metrics": {"seed": seed, "block": block, "n_new": len(new_tokens),
                    "total_generated": len(ids2) - len(prompt),
                    "s_per_token": compute / max(1, len(new_tokens)),
                    "tokens_per_s": len(new_tokens) / max(1e-9, compute),
                    "compute_s": compute, "kv_cache_bytes": int(kv_bytes),
                    "new_text": new_text, "rss_after": rss_bytes()},
        "alloc_bytes": int(kv_bytes + n_new * 15000), "outputs": ["ids.json", "kv.pt", "text.txt"],
        "note": "cache KV repris du checkpoint precedent, 16 jetons generes puis etat sauve",
    }


def final_text(ctx):
    a = ctx["args"]
    ids = ckpt.load_json(ctx["inputs"]["ids"])["ids"]
    vocab = _vocab(a)
    text = "".join(vocab[i] for i in ids)
    out = os.path.join(ctx["out_dir"], "final.txt")
    ckpt.save_bytes(out, text.encode("utf-8"))
    return {"metrics": {"seed": a["seed"], "tokens": len(ids), "chars": len(text),
                        "text": text},
            "alloc_bytes": len(text), "outputs": ["final.txt"], "note": "texte final decode"}


@torch.no_grad()
def bpc_seeds(ctx):
    """BPC du modele sur 33 % des fenetres de test, tirees par 3 graines differentes."""
    a = ctx["args"]
    lm.set_threads(4)
    model, src = _model(a["model_path"])
    ids = ckpt.load_npy(a["test_ids"])
    tok_chars = ckpt.load_npy(a["tok_chars"])
    seq = lm.SEQ
    starts = list(range(0, len(ids) - seq - 1, seq))
    out = []
    for seed in a["seeds"]:
        rng = np.random.default_rng(seed)
        chosen = sorted(rng.choice(len(starts), size=max(1, len(starts) // 3), replace=False).tolist())
        sub = np.concatenate([ids[starts[i]:starts[i] + seq + 1] for i in chosen])
        res = lm.eval_bpc(model, sub, tok_chars, batch=32)
        out.append({"seed": seed, "windows": len(chosen), "bpc": res["bpc"],
                    "chars": res["chars"]})
    bpcs = [o["bpc"] for o in out]
    return {"metrics": {"seeds": out, "mean_bpc": float(np.mean(bpcs)),
                        "std_bpc": float(np.std(bpcs)), "model_step": src.get("step")},
            "alloc_bytes": int(len(ids) * 2), "outputs": [],
            "note": "bpc sur 3 graines (sous-echantillons du test)"}
