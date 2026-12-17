"""Utilitaires locaux de la couche AXONE (chemins, évaluation, garde mémoire 5,80 Gio).

Chemins : ROOT = agents/axone-couche ; WORK = pulse-essaim-axone-couche/work
(corpus brut, tokens, checkpoints — jamais commités).
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys
import threading
import time
from pathlib import Path

import psutil
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
WORK = Path(__file__).resolve().parents[4] / "work"
VENDOR = ROOT / "vendor" / "socle_e1"
if str(VENDOR) not in sys.path:
    sys.path.insert(0, str(VENDOR))

LN2 = math.log(2.0)
MEM_LIMIT_GIB = 5.80


def rss_gib() -> float:
    return psutil.Process().memory_info().rss / (1024 ** 3)


def peak_rss_gib() -> float:
    info = psutil.Process().memory_info()
    val = getattr(info, "peak_wset", None) or info.rss
    return val / (1024 ** 3)


class MemoryGuard:
    """Tue le processus (code 42) si le RSS dépasse 5,80 Go."""

    def __init__(self, label: str, limit_gib: float = MEM_LIMIT_GIB, interval: float = 0.05):
        self.label = label
        self.limit = float(limit_gib)
        self.interval = float(interval)
        self.peak = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self) -> None:
        proc = psutil.Process()
        while not self._stop.is_set():
            rss = proc.memory_info().rss / (1024 ** 3)
            if rss > self.peak:
                self.peak = rss
            if rss > self.limit:
                print(f"[MEMORY GUARD] {self.label}: RSS {rss:.3f} GiB > {self.limit:.2f} GiB",
                      file=sys.stderr, flush=True)
                os._exit(42)
            self._stop.wait(self.interval)

    def start(self) -> "MemoryGuard":
        self._thread.start()
        return self

    def stop(self) -> float:
        self._stop.set()
        self._thread.join(timeout=1.0)
        self.peak = max(self.peak, rss_gib())
        return self.peak

    def __enter__(self) -> "MemoryGuard":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()


def load_inputs():
    from pulse.tokenizer import BPETokenizer, BPECharFallback, TokenizedCorpus
    bpe = BPETokenizer.load(WORK / "assets" / "e10_bpe1024.json")
    tok = BPECharFallback.load(WORK / "assets" / "e10_bpe1024_oov.json", bpe)
    data = TokenizedCorpus.load(WORK / "e10_tok.pt")
    return tok, data


def load_test_rows() -> list[dict]:
    return list(csv.DictReader((ROOT / "assets" / "e10_test_phrases.csv").open(encoding="utf-8")))


def load_test_large_rows() -> list[dict]:
    return list(csv.DictReader((ROOT / "assets" / "test_large_v3.csv").open(encoding="utf-8")))


def load_test_ext_rows() -> list[dict]:
    return list(csv.DictReader((WORK / "test_ext_v6.csv").open(encoding="utf-8")))


def make_cfg(seed: int, *, max_steps: int = 2800, lr: float = 3e-3):
    from pulse.langue import LangueConfig
    return LangueConfig(
        d_model=48, n_heads=2, n_subspaces=2, tie_output=True,
        adapter_hidden=4842, vocab_size=1024, tokenizer="bpe1024_oov",
        seq_len=128, batch_size=8, lr=lr, weight_decay=0.01, grad_clip=1.0,
        seed=int(seed), max_steps=int(max_steps), max_seconds=1e9,
        eval_every=500, checkpoint_every=500, val_seq_len=128, val_batches=64,
    )


@torch.no_grad()
def evaluate_val_batched(model, data, seq_len: int = 128, max_windows: int | None = None,
                         batch_size: int = 32) -> dict:
    model.eval()
    ids, lens = data.val_ids, data.val_lens
    n_windows = ids.numel() // (seq_len + 1)
    count = n_windows if max_windows is None else min(int(max_windows), n_windows)
    starts = [int(i * n_windows / count) * (seq_len + 1) for i in range(count)]
    xs = torch.stack([ids[s:s + seq_len] for s in starts])
    ys = torch.stack([ids[s + 1:s + seq_len + 1] for s in starts])
    yls = torch.stack([lens[s + 1:s + seq_len + 1] for s in starts])
    total_nll = total_tokens = total_chars = correct = 0
    t0 = time.time()
    for i in range(0, count, batch_size):
        x, y, yl = xs[i:i + batch_size], ys[i:i + batch_size], yls[i:i + batch_size]
        logits = model(x)["logits"]
        nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="sum")
        total_nll += float(nll)
        total_tokens += int(y.numel())
        total_chars += int(yl.sum())
        correct += int((logits.argmax(dim=-1) == y).sum())
    model.train()
    return {
        "val_loss": total_nll / max(total_tokens, 1),
        "val_bpc": total_nll / (total_chars * LN2),
        "val_top1": correct / max(total_tokens, 1),
        "val_tokens": total_tokens, "val_chars": total_chars,
        "windows": count, "seconds": time.time() - t0,
    }


@torch.no_grad()
def evaluate_phrases_batched(model, tok, rows: list[dict], batch_size: int = 16) -> dict:
    model.eval()
    items = []
    for row in rows:
        ids, lens = tok.encode_with_lengths(row["text"])
        items.append((ids[:-1], ids[1:], lens[1:]))
    items.sort(key=lambda z: len(z[0]))
    total_nll = total_chars = total_tokens = correct = 0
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
        logits = model(x)["logits"]
        logp = F.log_softmax(logits, dim=-1)
        nll_tok = -logp.gather(-1, y.unsqueeze(-1)).squeeze(-1)
        real = yl > 0
        total_nll += float((nll_tok * real).sum())
        total_tokens += int(real.sum())
        total_chars += int(yl.sum())
        correct += int(((logits.argmax(dim=-1) == y) & real).sum())
    model.train()
    return {
        "test_bpc": total_nll / (total_chars * LN2),
        "test_nll": total_nll, "test_chars": total_chars,
        "test_tokens": total_tokens, "test_phrases": len(rows),
        "test_top1": correct / max(total_tokens, 1),
    }


def save_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))
