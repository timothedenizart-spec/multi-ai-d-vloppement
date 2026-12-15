#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tokenizer BPE et encodage direct (sans dependance a torch).

Copie a l'identique des fonctions de agents/essaim-s1/code/train_lm.py.
"""

from __future__ import annotations

import os

import numpy as np


def load_lines(path: str) -> list[str]:
    with open(path, encoding="utf-8") as f:
        return [l.rstrip("\n") for l in f if l.strip()]


def get_tokenizer(tok_path: str, train_lines: list[str] | None,
                  vocab_size: int = 1024):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    if os.path.exists(tok_path):
        return Tokenizer.from_file(tok_path)
    if train_lines is None:
        raise FileNotFoundError(tok_path)
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=True)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["[PAD]", "[BOS]", "[EOS]"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(train_lines, trainer=trainer)
    os.makedirs(os.path.dirname(tok_path), exist_ok=True)
    tok.save(tok_path)
    return tok


def encode_stream(tok, lines: list[str], pad_id: int, bos_id: int,
                  eos_id: int) -> np.ndarray:
    ids: list[int] = []
    for ln in lines:
        ids.append(bos_id)
        ids.extend(tok.encode(ln).ids)
        ids.append(eos_id)
    return np.asarray(ids, dtype=np.int64)


def encode_line_ids(tok, line: str, bos_id: int, eos_id: int) -> list[int]:
    return [bos_id] + tok.encode(line).ids + [eos_id]
