"""Données, tokenizer BPE 1024 et splits reproductibles."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


CORPUS_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def ensure_corpus(path: Path) -> None:
    if path.exists() and path.stat().st_size > 0:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["curl", "-fsSL", "--max-time", "60", CORPUS_URL, "-o", str(path)], check=True)


def ensure_tokenizer(corpus_path: Path, tokenizer_path: Path, vocab_size: int) -> Tokenizer:
    if tokenizer_path.exists():
        return Tokenizer.from_file(str(tokenizer_path))
    text = corpus_path.read_text()
    # Le tokenizer voit uniquement la partie train (90 % des caractères).
    train_text = text[: int(len(text) * 0.90)]
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator([train_text], trainer=trainer)
    tokenizer_path.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(tokenizer_path))
    return tok


def build_splits(corpus_path: Path, tokenizer_path: Path, vocab_size: int, val_frac: float, test_frac: float):
    ensure_corpus(corpus_path)
    tok = ensure_tokenizer(corpus_path, tokenizer_path, vocab_size)
    text = corpus_path.read_text()
    ids = tok.encode(text).ids
    n = len(ids)
    train_end = int(n * (1.0 - val_frac - test_frac))
    val_end = int(n * (1.0 - test_frac))
    splits = {
        "train": ids[:train_end],
        "val": ids[train_end:val_end],
        "test": ids[val_end:],
    }
    chars = {k: len(tok.decode(v)) for k, v in splits.items()}
    meta = {
        "corpus": str(corpus_path),
        "corpus_chars": len(text),
        "tokenizer": str(tokenizer_path),
        "vocab_size": tok.get_vocab_size(),
        "tokens_total": n,
        "chars_per_token": len(text) / n,
        "splits": {k: {"tokens": len(v), "chars": chars[k]} for k, v in splits.items()},
    }
    return splits, chars, meta
