"""Corpus handling: Gutenberg cleaning, contiguous splits, token arrays, batching."""

import json
import os
import re

import numpy as np

from .tokenizer import BPETokenizer

START_MARK = re.compile(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG[^\n]*\n", re.I)
END_MARK = re.compile(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG[^\n]*", re.I)


def clean_gutenberg(raw):
    m = START_MARK.search(raw)
    if m:
        raw = raw[m.end() :]
    m = END_MARK.search(raw)
    if m:
        raw = raw[: m.start()]
    raw = raw.replace("\r\n", "\n").replace("\r", "\n")
    raw = re.sub(r"\n{3,}", "\n\n", raw)
    return raw.strip() + "\n"


def split_text(text, frac=(0.85, 0.075, 0.075)):
    """Contiguous split: train then val then test. No shuffling, no overlap."""
    n = len(text)
    a = int(frac[0] * n)
    b = a + int(frac[1] * n)
    return text[:a], text[a:b], text[b:]


def encode_split(tok, text, chunk=20000):
    """Tokenize a long text into a uint16 numpy array, word-id agnostic."""
    out = []
    for i in range(0, len(text), chunk):
        out.extend(tok.encode(text[i : i + chunk]))
    return np.asarray(out, dtype=np.uint16)


def sample_batch(tokens, batch, ctx, rng):
    """Deterministic random windows: returns int64 array (batch, ctx+1)."""
    n = len(tokens) - ctx - 1
    starts = rng.integers(0, n, size=batch)
    idx = np.empty((batch, ctx + 1), dtype=np.int64)
    for k, s in enumerate(starts):
        idx[k] = tokens[s : s + ctx + 1]
    return idx


def fixed_eval_batches(tokens, batch, ctx, n_batches, seed=12345):
    """Fixed, reproducible evaluation windows (same for every arm)."""
    rng = np.random.default_rng(seed)
    n = len(tokens) - ctx - 1
    starts = rng.integers(0, n, size=batch * n_batches)
    out = []
    for b in range(n_batches):
        idx = np.empty((batch, ctx + 1), dtype=np.int64)
        for k in range(batch):
            s = starts[b * batch + k]
            idx[k] = tokens[s : s + ctx + 1]
        out.append(idx)
    return out


def read_prepared(directory):
    with open(os.path.join(directory, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    tok = BPETokenizer.load(os.path.join(directory, "tokenizer.json"))
    arrays = {
        name: np.load(os.path.join(directory, f"{name}_tokens.npy"))
        for name in ("train", "val", "test")
    }
    return tok, meta, arrays
