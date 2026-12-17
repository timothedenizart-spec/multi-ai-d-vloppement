"""Donnees, tokenizer et evaluations du palier 2 par 2."""
from __future__ import annotations

import bisect
import csv
import hashlib
import json
import math
import os

import numpy as np
import torch
import torch.nn.functional as F

from palier2 import ASSETS, VENDOR
import sys
if VENDOR not in sys.path:
    sys.path.insert(0, VENDOR)

from pulse.tokenizer import BPETokenizer, BPECharFallback, TokenizedCorpus  # noqa: E402

LN2 = math.log(2.0)


def load_tokenizer(assets_dir: str | None = None):
    assets_dir = assets_dir or ASSETS
    bpe = BPETokenizer.load(os.path.join(assets_dir, "e10_bpe1024.json"))
    tok = BPECharFallback.load(os.path.join(assets_dir, "e10_bpe1024_oov.json"), bpe)
    return bpe, tok


def load_phrase_rows(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_task_labels(assets_dir: str | None = None) -> torch.Tensor:
    assets_dir = assets_dir or ASSETS
    with open(os.path.join(assets_dir, "task_labels_v3.json"), "r", encoding="utf-8") as f:
        obj = json.load(f)
    labels = obj["labels"] if isinstance(obj, dict) else obj
    return torch.tensor(labels, dtype=torch.long)


def build_tokenized_from_texts(train_txt: str, val_txt: str, out_pt: str,
                               assets_dir: str | None = None,
                               max_train_chars: int | None = None,
                               max_val_chars: int | None = None) -> dict:
    bpe, tok = load_tokenizer(assets_dir)
    with open(train_txt, "r", encoding="utf-8") as f:
        tr = f.read()
    with open(val_txt, "r", encoding="utf-8") as f:
        va = f.read()
    if max_train_chars:
        tr = tr[:int(max_train_chars)]
    if max_val_chars:
        va = va[:int(max_val_chars)]
    tr_ids, tr_lens = tok.encode_with_lengths(tr)
    va_ids, va_lens = tok.encode_with_lengths(va)
    data = TokenizedCorpus(
        name="bpe1024_oov", train_ids=tr_ids, val_ids=va_ids,
        train_lens=tr_lens, val_lens=va_lens, vocab_size=bpe.vocab_size,
    )
    data.save(out_pt)
    return {
        "tok_pt": out_pt, "train_tokens": len(tr_ids), "val_tokens": len(va_ids),
        "train_chars": len(tr), "val_chars": len(va),
        "sha256": hashlib.sha256(open(out_pt, "rb").read()).hexdigest(),
    }


def build_tiny_tokenized_from_assets(out_pt: str, assets_dir: str | None = None,
                                     n_train_rows: int = 30,
                                     n_val_rows: int = 8) -> dict:
    """Corpus minuscule pour l'essai a blanc (phrases des assets, pas le corpus)."""
    assets_dir = assets_dir or ASSETS
    rows = load_phrase_rows(os.path.join(assets_dir, "test_large_v3.csv"))
    tr_text = "\n".join(r["text"] for r in rows[:n_train_rows])
    va_text = "\n".join(r["text"] for r in rows[n_train_rows:n_train_rows + n_val_rows])
    return build_tokenized_from_texts_from_strings(tr_text, va_text, out_pt, assets_dir)


def build_tokenized_from_texts_from_strings(tr_text: str, va_text: str, out_pt: str,
                                            assets_dir: str | None = None) -> dict:
    bpe, tok = load_tokenizer(assets_dir)
    tr_ids, tr_lens = tok.encode_with_lengths(tr_text)
    va_ids, va_lens = tok.encode_with_lengths(va_text)
    data = TokenizedCorpus(
        name="bpe1024_oov", train_ids=tr_ids, val_ids=va_ids,
        train_lens=tr_lens, val_lens=va_lens, vocab_size=bpe.vocab_size,
    )
    data.save(out_pt)
    return {
        "tok_pt": out_pt, "train_tokens": len(tr_ids), "val_tokens": len(va_ids),
        "train_chars": len(tr_text), "val_chars": len(va_text),
        "sha256": hashlib.sha256(open(out_pt, "rb").read()).hexdigest(),
    }


def build_test_ext_csv(val_txt: str, train_txt: str, tok_pt: str,
                       assets_dir: str | None, out_csv: str) -> dict:
    """Reconstruit le test externe v6 (462 phrases, 40 620 jetons) depuis val.txt."""
    assets_dir = assets_dir or ASSETS
    data = TokenizedCorpus.load(tok_pt)
    with open(val_txt, "r", encoding="utf-8") as f:
        val_text = f.read()
    with open(train_txt, "r", encoding="utf-8") as f:
        train_text = f.read()
    rows_large = load_phrase_rows(os.path.join(assets_dir, "test_large_v3.csv"))
    rows_e10 = load_phrase_rows(os.path.join(assets_dir, "e10_test_phrases.csv"))
    large_set = {r["text"] for r in rows_large}
    e10_set = {r["text"] for r in rows_e10}
    lines = []
    pos = 0
    for ln in val_text.splitlines(keepends=True):
        txt = ln.rstrip("\r\n")
        lines.append((pos, pos + len(txt), txt))
        pos += len(ln)
    cand = [(s, e, t) for s, e, t in lines if len(t) >= 20]
    ids, lens = data.val_ids, data.val_lens
    nw = ids.numel() // 129
    starts = [int(i * nw / 256) * 129 for i in range(256)] if nw >= 1 else []
    intervals = [(s, s + 129) for s in starts]
    cum = torch.cumsum(lens, dim=0).tolist()

    def char_to_tok(c: int) -> int:
        return bisect.bisect_right(cum, c)

    selected = [i for i in range(len(cand)) if i % 20 in (13, 17)]
    excluded = {"in_train_substring": 0, "in_test_large_or_e10": 0, "overlap_val_sub256": 0}
    kept = []
    for i in selected:
        s, e, t = cand[i]
        if t in train_text:
            excluded["in_train_substring"] += 1
            continue
        if t in large_set or t in e10_set:
            excluded["in_test_large_or_e10"] += 1
            continue
        t0 = char_to_tok(s)
        t1 = char_to_tok(e - 1) + 1
        if any(not (t1 <= a or t0 >= b) for a, b in intervals):
            excluded["overlap_val_sub256"] += 1
            continue
        kept.append(t)
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=["id", "text"])
        wr.writeheader()
        for i, tx in enumerate(kept):
            wr.writerow({"id": i + 1, "text": tx})
    return {"phrases": len(kept), "candidates": len(selected), "excluded": excluded,
            "sha256_csv": hashlib.sha256(open(out_csv, "rb").read()).hexdigest(),
            "out_csv": out_csv}


@torch.no_grad()
def eval_val_full(model, data: TokenizedCorpus, seq_len: int = 128,
                  batch_size: int = 32, task_labels: torch.Tensor | None = None) -> dict:
    model.eval()
    ids, lens = data.val_ids, data.val_lens
    n_windows = ids.numel() // (seq_len + 1)
    if n_windows < 1:
        raise ValueError("validation trop courte")
    starts = [i * (seq_len + 1) for i in range(n_windows)]
    total_nll = total_tokens = total_chars = 0
    task_correct = task_total = 0
    use_aux = task_labels is not None and getattr(model, "aux_head", None) is not None
    for i in range(0, n_windows, batch_size):
        st = starts[i:i + batch_size]
        x = torch.stack([ids[s:s + seq_len] for s in st])
        y = torch.stack([ids[s + 1:s + seq_len + 1] for s in st])
        yl = torch.stack([lens[s + 1:s + seq_len + 1] for s in st])
        out = model(x, return_internals=use_aux)
        logits = out["logits"]
        nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1),
                              reduction="sum")
        total_nll += float(nll)
        total_tokens += int(y.numel())
        total_chars += int(yl.sum())
        if use_aux and "task_logits" in out:
            tl = out["task_logits"].argmax(-1)
            lab = task_labels[y]
            task_correct += int((tl == lab).sum())
            task_total += int(y.numel())
    return {
        "val_bpc": total_nll / (total_chars * LN2),
        "val_loss": total_nll / max(total_tokens, 1),
        "val_tokens": total_tokens, "val_chars": total_chars,
        "val_windows": n_windows,
        "val_selection_acc": (task_correct / task_total) if task_total else None,
    }


@torch.no_grad()
def eval_phrases(model, tok, rows: list[dict], batch_size: int = 16,
                 task_labels: torch.Tensor | None = None) -> dict:
    model.eval()
    items = []
    for row in rows:
        ids, lens = tok.encode_with_lengths(row["text"])
        if len(ids) < 2:
            continue
        items.append((ids[:-1], ids[1:], lens[1:]))
    items.sort(key=lambda z: len(z[0]))
    total_nll = total_chars = total_tokens = 0
    task_correct = task_total = 0
    use_aux = task_labels is not None and getattr(model, "aux_head", None) is not None
    for i in range(0, len(items), batch_size):
        chunk = items[i:i + batch_size]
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
        real = yl > 0
        out = model(x, return_internals=use_aux)
        logits = out["logits"]
        logp = F.log_softmax(logits, dim=-1)
        nll_tok = -logp.gather(-1, y.unsqueeze(-1)).squeeze(-1)
        total_nll += float((nll_tok * real).sum())
        total_tokens += int(real.sum())
        total_chars += int(yl.sum())
        if use_aux and "task_logits" in out:
            tl = out["task_logits"].argmax(-1)
            lab = task_labels[y]
            task_correct += int(((tl == lab) & real).sum())
            task_total += int(real.sum())
    return {
        "test_bpc": total_nll / (total_chars * LN2) if total_chars else None,
        "test_nll": total_nll, "test_chars": total_chars,
        "test_tokens": total_tokens, "test_phrases": len(items),
        "selection_acc": (task_correct / task_total) if task_total else None,
    }


def evaluate_all(model, assets_dir: str, tok_pt: str, test_ext_csv: str | None) -> dict:
    assets_dir = assets_dir or ASSETS
    _, tok = load_tokenizer(assets_dir)
    data = TokenizedCorpus.load(tok_pt)
    task_labels = None
    if getattr(model, "aux_head", None) is not None:
        task_labels = load_task_labels(assets_dir)
    model.eval()
    val = eval_val_full(model, data, 128, batch_size=32, task_labels=task_labels)
    rows40 = load_phrase_rows(os.path.join(assets_dir, "e10_test_phrases.csv"))
    rows_large = load_phrase_rows(os.path.join(assets_dir, "test_large_v3.csv"))
    t40 = eval_phrases(model, tok, rows40, batch_size=16, task_labels=task_labels)
    tl = eval_phrases(model, tok, rows_large, batch_size=16, task_labels=task_labels)
    te = None
    if test_ext_csv and os.path.exists(test_ext_csv):
        rows_ext = load_phrase_rows(test_ext_csv)
        if rows_ext:
            te = eval_phrases(model, tok, rows_ext, batch_size=16, task_labels=task_labels)
    out = {
        "val_full_bpc": val["val_bpc"], "val_full_loss": val["val_loss"],
        "val_full_tokens": val["val_tokens"], "val_full_chars": val["val_chars"],
        "val_full_windows": val["val_windows"],
        "test40_bpc": t40["test_bpc"], "test40_tokens": t40["test_tokens"],
        "test40_phrases": t40["test_phrases"],
        "test_large_bpc": tl["test_bpc"], "test_large_tokens": tl["test_tokens"],
        "test_large_phrases": tl["test_phrases"],
        "test_ext_bpc": te["test_bpc"] if te else None,
        "test_ext_tokens": te["test_tokens"] if te else None,
        "test_ext_phrases": te["test_phrases"] if te else None,
        "selection_acc": tl.get("selection_acc"),
        "selection_val_acc": val.get("val_selection_acc"),
    }
    return out
