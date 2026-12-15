#!/usr/bin/env python3
"""Plafond intrinseque de la tache a 2 mots de contexte (oracle n-gramme).

Sert a savoir si le plateau de 0,66 de la memoire delta est une limite de
capacite ou le maximum atteignable avec 2 mots de contexte.
"""
import json
import pathlib
from collections import defaultdict

import numpy as np

import exp2_memory as E

ROOT = pathlib.Path(__file__).resolve().parent
OUT = ROOT / "runs"


def ceiling(lang, n=40000, ctx_len=2, seed=123):
    seqs = lang.corpus(n, seed)
    counts = defaultdict(lambda: defaultdict(int))
    for s in seqs:
        for i in range(ctx_len, len(s)):
            counts[tuple(s[i - ctx_len:i])][s[i]] += 1
    tot = sum(sum(d.values()) for d in counts.values())
    best = sum(max(d.values()) for d in counts.values())
    n_ctx = len(counts)
    return best / tot, n_ctx, tot


if __name__ == "__main__":
    lang = E.Lang(0)
    res = {}
    for k in (1, 2, 3, 4):
        acc, n_ctx, tot = ceiling(lang, ctx_len=k)
        res[f"ctx{k}"] = {"plafond_oracle": round(acc, 4), "contextes_distincts": n_ctx,
                          "positions": tot}
        print(f"{k} mot(s) de contexte : plafond oracle = {acc:.4f} "
              f"({n_ctx} contextes distincts) sur les positions i>={k}")
    (OUT / "r2_ceiling.json").write_text(json.dumps(res, indent=2))
