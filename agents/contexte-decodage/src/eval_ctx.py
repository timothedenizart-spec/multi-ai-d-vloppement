"""Évaluation bpc + exactitude top-1 sur les quatre bancs.

Mêmes fenêtres / phrases que assemblage-v6 (val_full, val_sub256, test40, test élargi v3,
test externe v6), plus l'exactitude top-1 des jetons réels.
"""
from __future__ import annotations

import time

import torch
import torch.nn.functional as F

from common import LN2


@torch.no_grad()
def evaluate_val(model: torch.nn.Module, data, seq_len: int = 128, batch_size: int = 32,
                 max_windows: int | None = None) -> dict:
    model.eval()
    ids, lens = data.val_ids, data.val_lens
    n_windows = ids.numel() // (seq_len + 1)
    count = n_windows if max_windows is None else min(int(max_windows), n_windows)
    starts = [int(i * n_windows / count) * (seq_len + 1) for i in range(count)]
    xs = torch.stack([ids[s : s + seq_len] for s in starts])
    ys = torch.stack([ids[s + 1 : s + seq_len + 1] for s in starts])
    yls = torch.stack([lens[s + 1 : s + seq_len + 1] for s in starts])
    total_nll = 0.0
    total_correct = 0
    total_tokens = 0
    total_chars = 0
    t0 = time.time()
    for i in range(0, count, batch_size):
        x = xs[i : i + batch_size]
        y = ys[i : i + batch_size]
        yl = yls[i : i + batch_size]
        logits = model(x)["logits"]
        total_nll += float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                           y.reshape(-1), reduction="sum"))
        total_correct += int((logits.argmax(dim=-1) == y).sum())
        total_tokens += int(y.numel())
        total_chars += int(yl.sum())
    model.train()
    return {
        "bpc": total_nll / max(total_chars, 1) / LN2,
        "top1": total_correct / max(total_tokens, 1),
        "tokens": total_tokens,
        "chars": total_chars,
        "windows": count,
        "seconds": time.time() - t0,
    }


@torch.no_grad()
def evaluate_phrases(model: torch.nn.Module, tok, rows: list[dict],
                     batch_size: int = 16) -> dict:
    model.eval()
    items = []
    for row in rows:
        ids, lens = tok.encode_with_lengths(row["text"])
        items.append((ids[:-1], ids[1:], lens[1:]))
    items.sort(key=lambda z: len(z[0]))
    total_nll = 0.0
    total_correct = 0
    total_tokens = 0
    total_chars = 0
    t0 = time.time()
    for i in range(0, len(items), batch_size):
        chunk = items[i : i + batch_size]
        maxlen = max(len(x) for x, _, _ in chunk)
        xs, ys, yls = [], [], []
        for x, y, yl in chunk:
            pad = maxlen - len(x)
            xs.append(x + [0] * pad)
            ys.append(y + [0] * pad)
            yls.append(yl + [0] * pad)
        x = torch.tensor(xs, dtype=torch.long)
        y = torch.tensor(ys, dtype=torch.long)
        yl = torch.tensor(yls, dtype=torch.long)
        logits = model(x)["logits"]
        logp = F.log_softmax(logits, dim=-1)
        nll_tok = -logp.gather(-1, y.unsqueeze(-1)).squeeze(-1)
        real = yl > 0
        total_nll += float((nll_tok * real).sum())
        total_correct += int(((logits.argmax(dim=-1) == y) & real).sum())
        total_tokens += int(real.sum())
        total_chars += int(yl.sum())
    model.train()
    return {
        "bpc": total_nll / max(total_chars, 1) / LN2,
        "top1": total_correct / max(total_tokens, 1),
        "tokens": total_tokens,
        "chars": total_chars,
        "phrases": len(rows),
        "seconds": time.time() - t0,
    }


@torch.no_grad()
def evaluate_all(model: torch.nn.Module, tok, data, rows40, rows_large, rows_ext,
                 max_windows: int | None = None, max_phrases: int | None = None) -> dict:
    if max_phrases is not None:
        rows40 = rows40[:max_phrases]
        rows_large = rows_large[:max_phrases]
        rows_ext = rows_ext[:max_phrases]
    val_full = evaluate_val(model, data, 128, batch_size=32, max_windows=max_windows)
    val_sub = evaluate_val(model, data, 128, batch_size=8, max_windows=256)
    t40 = evaluate_phrases(model, tok, rows40, batch_size=16)
    tl = evaluate_phrases(model, tok, rows_large, batch_size=16)
    te = evaluate_phrases(model, tok, rows_ext, batch_size=16)
    return {
        "val_full": val_full,
        "val_sub256": val_sub,
        "test40": t40,
        "test_large": tl,
        "test_ext": te,
    }
