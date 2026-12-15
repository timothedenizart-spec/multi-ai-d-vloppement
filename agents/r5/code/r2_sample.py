#!/usr/bin/env python3
"""Tour 2, point 4 — echantillonnage a T = 0,7, controle qualitatif du cache.

10 echantillons de 400 octets, temperature 0,7, deux bras : modele seul, et
modele + cache 5-grammes melanges (lambda regle sur TUNE). Mesure : part des mots
attestes dans le corpus d'entrainement (seul dictionnaire disponible : pas de
/usr/share/dict sur la machine). Affiche aussi le nombre de mots par echantillon.
"""
import json
import pathlib

import numpy as np
import torch

import common as C
import exp1_cache as X

ROOT = pathlib.Path(__file__).resolve().parent
OUT = ROOT / "runs"
PROMPT = b"Il etait une fois "


def words_of(v):
    if isinstance(v, (bytes, bytearray)):
        v = np.frombuffer(bytes(v), dtype=np.uint8)
    m = ((v >= 65) & (v <= 90)) | ((v >= 97) & (v <= 122)) | (v >= 128)
    dm = np.diff(np.r_[0, m.astype(np.int8), 0])
    st = np.where(dm == 1)[0]
    en = np.where(dm == -1)[0]
    return [bytes(v[s:e]) for s, e in zip(st, en)]


def cache_dist(cache, ctx, order=5, alpha=1.0):
    p = cache.p1.copy()
    for k in range(2, order + 1):
        if len(ctx) < k - 1:
            break
        key = 0
        for b in ctx[-(k - 1):]:
            key = (key << 8) | int(b)
        nctx = cache.lookup(k - 1, np.array([key], dtype=np.uint64))[0]
        cont = np.zeros(256)
        keys = np.array([((key << 8) | b) for b in range(256)], dtype=np.uint64)
        cont[:] = cache.lookup(k, keys)
        p = (cont + alpha * p) / (nctx + alpha)
    return p


def sample(model, cache, lam, n_bytes, rng, order=5):
    """Temperature 0,7 ; etat du GRU conserve d'un octet a l'autre."""
    seq = bytearray(PROMPT)
    model.eval()
    h = None
    with torch.no_grad():
        for b in PROMPT:
            logits, h = model(torch.tensor([[b]]), h)
        for _ in range(n_bytes):
            p_model = torch.softmax(logits[0, -1] / 0.7, -1).numpy().astype(np.float64)
            if lam >= 1.0:
                p = p_model
            else:
                pc = cache_dist(cache, np.frombuffer(bytes(seq[-8:]), dtype=np.uint8), order)
                pc = pc ** (1 / 0.7)
                pc = pc / pc.sum()
                p = lam * p_model + (1 - lam) * pc
                p = p / p.sum()
            p = np.maximum(p, 1e-12)
            p = p / p.sum()
            b = int(rng.choice(256, p=p))
            seq.append(b)
            logits, h = model(torch.tensor([[b]]), h)
    return bytes(seq)


def main():
    sets = {k: X.load(k) for k in ("train", "tune")}
    cache = C.NGramCache(sets["train"], max_order=5)
    train_words = set(words_of(sets["train"]))
    model = C.ByteGRU(32, 128)
    model.load_state_dict(torch.load(OUT / "seed0.pt"))
    # lambda regle sur TUNE (comme dans l'exp. 1)
    pt = C.eval_probs(model, sets["tune"], seq=64, batch=64)
    pc = cache.prob_targets(sets["tune"], 5)
    lam = max((0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
              key=lambda l: -C.bpc_blend(pt, pc, l))
    print(f"lambda retenu sur TUNE : {lam}")
    out = {}
    for name, l in (("modele", 1.0), (f"modele+cache (lam={lam})", lam)):
        rng = np.random.default_rng(11)
        toks = 0
        good = 0
        per = []
        texts = []
        for _ in range(10):
            t = sample(model, cache, l, 400, rng)
            texts.append(t)
            ws = words_of(t)
            ok = sum(1 for w in ws if w in train_words)
            per.append(ok / max(1, len(ws)))
            toks += len(ws)
            good += ok
        out[name] = {"mots_attestes": round(good / toks, 4),
                     "par_echantillon": [round(x, 3) for x in per],
                     "mots_par_echantillon": round(toks / 10, 1)}
        print(name, out[name])
        (OUT / f"r2_sample_{'modele' if l == 1.0 else 'cache'}.txt").write_text(
            "\n\n".join(texts[i * 2].decode("utf-8", "replace") for i in range(5)))
    (OUT / "r2_sample.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
