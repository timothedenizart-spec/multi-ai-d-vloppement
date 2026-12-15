"""Corpus: 3 French Gutenberg texts, BPE 1024, char counts per token for bpc."""
import os, pickle, numpy as np
from pulse import bpe

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(HERE, "data")


def load_text():
    parts = []
    for f in ["candide.txt", "pg13846.txt", "pg17989.txt"]:
        p = os.path.join(DATA, f)
        with open(p, encoding="utf-8", errors="ignore") as fh:
            t = fh.read()
        parts.append(t)
    return "\n".join(parts)


def build(n_merges=1024, force=False):
    cache = os.path.join(DATA, "corpus.pkl")
    if os.path.exists(cache) and not force:
        with open(cache, "rb") as fh:
            return pickle.load(fh)
    text = load_text()
    lines = text.split("\n")
    cut1, cut2 = int(len(lines) * 0.90), int(len(lines) * 0.95)
    train_txt = "\n".join(lines[:cut1])
    val_txt = "\n".join(lines[cut1:cut2])
    test_txt = "\n".join(lines[cut2:])
    tok = bpe.train_bpe(train_txt, n_merges=n_merges)
    V = bpe.vocab_size(tok)
    # char length of each vocab id (decoded surface form)
    chars = np.zeros(V, dtype=np.int64)
    for i, b in enumerate(tok["alphabet"]):
        chars[i] = 1
    for rank, (a, b) in enumerate(tok["merges"]):
        chars[len(tok["alphabet"]) + rank] = chars[a] + chars[b]
    mem = {}
    out = {"tok": tok, "vocab": V, "chars": chars}
    for name, txt in [("train", train_txt), ("val", val_txt), ("test", test_txt)]:
        out[name] = np.array(bpe.encode(txt, tok, mem), dtype=np.int32)
        out[name + "_text"] = txt
    with open(cache, "wb") as fh:
        pickle.dump(out, fh)
    return out


def windows(ids, n_windows, seq_len, rng):
    max_off = len(ids) - seq_len - 2
    starts = rng.integers(0, max_off, size=n_windows)
    x = np.stack([ids[s:s + seq_len] for s in starts])
    y = np.stack([ids[s + 1:s + seq_len + 1] for s in starts])
    ch = np.stack([load_chars()[y[i]] for i in range(len(starts))]).astype(np.int64)
    return x, y, ch


_CHARS = None


def load_chars():
    global _CHARS
    if _CHARS is None:
        _CHARS = build()["chars"]
    return _CHARS


def stats():
    d = build()
    print("vocab", d["vocab"], "train tok", len(d["train"]), "val tok", len(d["val"]),
          "test tok", len(d["test"]), "train chars", int(d["chars"][d["train"]].sum()))


if __name__ == "__main__":
    stats()
