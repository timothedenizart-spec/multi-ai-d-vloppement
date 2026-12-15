"""Mesure les doublons d'un corpus Gutenberg francais brut (apres retrait des
en-tetes/pieds Project Gutenberg).

Niveaux : paragraphe exact, phrase exacte, quasi-doublon de paragraphe
(MinHash sur n-grammes de 5 mots, Jaccard >= 0.8, LSH 16 bandes x 4 lignes).
"""
import csv
import hashlib
import os
import re
import sys

import numpy as np

import tokexp as T

PARA = re.compile(r"\n\s*\n")
SENT = re.compile(r"[^.!?\n]{20,}[.!?]")


def mh_signatures(items, perms=64, k=5, seed=0):
    rng = np.random.default_rng(seed)
    M = 2 ** 61 - 1
    a = rng.integers(1, M, perms)
    b = rng.integers(0, M, perms)
    sig = np.zeros((len(items), perms), dtype=np.int64)
    for j, p in enumerate(items):
        w = re.findall(r"\w+", p.lower())
        if len(w) < k:
            sig[j] = 0
            continue
        hs = np.array([int(hashlib.blake2b(" ".join(w[i:i + k]).encode(),
                                           digest_size=7).hexdigest(), 16)
                       for i in range(len(w) - k + 1)], dtype=np.int64)
        sig[j] = ((a[None, :] * hs[:, None] + b[None, :]) % M).min(axis=0)
    return sig


def near_dup_rate(paras, perms=64, thr=0.8, seed=0):
    """LSH : 16 bandes de 4 lignes ; verification exacte du Jaccard MinHash."""
    sig = mh_signatures(paras, perms, seed=seed)
    bands = sig.reshape(len(paras), 16, 4)
    bucket = {}
    dup = np.zeros(len(paras), dtype=bool)
    for j in range(len(paras)):
        cand = set()
        for bi in range(16):
            key = (bi, bands[j, bi].tobytes())
            cand |= bucket.get(key, set())
        for k in cand:
            if not dup[k] and np.mean(sig[j] == sig[k]) >= thr:
                dup[j] = True
                break
        for bi in range(16):
            bucket.setdefault((bi, bands[j, bi].tobytes()), set()).add(j)
    return dup


def stats(text, name):
    paras = [p.strip() for p in PARA.split(text) if len(p.strip()) >= 40]
    sents = [s.strip() for s in SENT.findall(text)]
    def ex(items):
        seen, d = set(), 0
        for s in items:
            h = hashlib.blake2b(s.encode(), digest_size=16).digest()
            if h in seen:
                d += 1
            else:
                seen.add(h)
        return d, len(items)
    dp, np_ = ex(paras)
    ds, ns = ex(sents)
    dupn = near_dup_rate(paras)
    row = dict(corpus=name, chars=len(text), paras=np_, para_dup=dp,
               para_dup_pct=round(100 * dp / max(1, np_), 2),
               sents=ns, sent_dup=ds, sent_dup_pct=round(100 * ds / max(1, ns), 2),
               paras_near_dup=int(dupn.sum()),
               para_near_dup_pct=round(100 * dupn.sum() / max(1, np_), 2))
    return row


if __name__ == "__main__":
    os.makedirs(os.path.join(T.HERE, "dedup"), exist_ok=True)
    rows = []
    full = "\n".join(T.book(i) for i in T.TRAIN_IDS)
    rows.append(stats(full, "pool_train_complet_15M"))
    one = T.raw_train_text(1_000_000)
    rows.append(stats(one, "corpus_1M"))
    with open(os.path.join(T.HERE, "dedup", "dedup_stats.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)
