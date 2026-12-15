"""Préparation des données : corpus, BPE, tenseurs de tokens et table des longueurs.

La métrique « bits par caractère » exige de savoir combien de caractères chaque
token représente. On construit donc une table ``n_chars[token]`` :
espace -> 1, mot fusionné -> longueur du texte (le ``</w>`` ne compte pas).
"""
from __future__ import annotations

import os
import sys
from typing import Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pulse.bpe import BPE, END  # noqa: E402

DATA = "data"


def prepare(root: str = ".", n_merges: int = 300, max_chars: int = 1_400_000):
    path = os.path.join(root, DATA, "corpus.txt")
    if not os.path.exists(path):
        from scripts.get_corpus import fetch

        fetch(root)
    with open(path, encoding="utf-8") as f:
        corpus = f.read()[:max_chars]
    a = int(len(corpus) * 0.92)
    b = int(len(corpus) * 0.96)
    tr, va, te = corpus[:a], corpus[a:b], corpus[b:]

    bpe_path = os.path.join(root, DATA, "bpe.json")
    if os.path.exists(bpe_path):
        bpe = BPE.load(bpe_path)
    else:
        bpe = BPE().train(tr, n_merges=n_merges)
        os.makedirs(os.path.join(root, DATA), exist_ok=True)
        bpe.save(bpe_path)
    tok = {k: bpe.encode(t) for k, t in (("train", tr), ("val", va), ("test", te))}
    n_chars = np.ones(len(bpe.vocab), dtype=np.float32)
    for i, t in enumerate(bpe.vocab):
        n_chars[i] = len(t.replace(END, "")) if t not in ("<unk>", "<bos>", " ") else 1.0
    return bpe, tok, n_chars


def save_tensors(root: str = "."):
    bpe, tok, n_chars = prepare(root)
    d = os.path.join(root, DATA, "proc")
    os.makedirs(d, exist_ok=True)
    for k, v in tok.items():
        np.save(os.path.join(d, f"{k}.npy"), np.asarray(v, dtype=np.int32))
    np.save(os.path.join(d, "n_chars.npy"), n_chars)
    n_tok = sum(len(v) for v in tok.values())
    n_chr = sum(float(n_chars[np.asarray(v, dtype=np.int64)].sum()) for v in tok.values())
    print({k: len(v) for k, v in tok.items()}, "vocab", len(bpe.vocab),
          "caracteres/token", round(n_chr / n_tok, 3))


def load_tensors(root: str = ".") -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    d = os.path.join(root, DATA, "proc")
    return tuple(np.load(os.path.join(d, f"{k}.npy"))
                 for k in ("train", "val", "test", "n_chars"))  # type: ignore


if __name__ == "__main__":
    save_tensors(".")
