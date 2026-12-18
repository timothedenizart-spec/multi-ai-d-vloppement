"""Utilitaires partages SG-JEPA : chemins, evaluation bpc, garde memoire.

Le socle P.U.L.S.E. est dans vendor/socle_e1/pulse (copie exacte d'assemblage-v7).
Les donnees non commitees (corpus, tokenise, poids de base, bancs propres) sont lues
dans l'espace de travail, jamais copiees dans la branche.
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys
import time
from pathlib import Path

try:
    import resource
except ImportError:  # Windows
    resource = None

import psutil
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
AGENT = ROOT
WORKTREE = ROOT.parents[1]
WORKSPACE = Path(os.environ.get("SGJEPA_WORKSPACE", str(ROOT.parents[2])))
VENDOR_SOCLE = ROOT / "vendor" / "socle_e1"
if str(VENDOR_SOCLE) not in sys.path:
    sys.path.insert(0, str(VENDOR_SOCLE))

from pulse.langue import LangueConfig, build_model  # noqa: E402
from pulse.tokenizer import BPETokenizer, BPECharFallback, TokenizedCorpus, token_batch  # noqa: E402

LN2 = math.log(2.0)
MEM_LIMIT_GIB = 5.80


def _first_existing(paths):
    for p in paths:
        p = Path(p)
        if p.exists():
            return p
    return Path(paths[0])


def corpus_dir() -> Path:
    return _first_existing([
        WORKSPACE / "fresh" / "agents" / "assemblage-v6" / "work",
        WORKSPACE / "repo" / "agents" / "assemblage-v7" / "work",
    ])


def clean_dir() -> Path:
    return _first_existing([
        WORKSPACE / "fresh" / "agents" / "assemblage-v6" / "work" / "clean",
        WORKSPACE / "clean",
    ])


def base_ckpt_dir() -> Path:
    return _first_existing([
        WORKSPACE / "repo" / "agents" / "assemblage-v7" / "work" / "base",
        WORKSPACE / "fresh" / "agents" / "assemblage-v6" / "work" / "base",
    ])


def rss_gib() -> float:
    return psutil.Process().memory_info().rss / (1024 ** 3)


def peak_rss_gib() -> float:
    if resource is None:
        mi = psutil.Process().memory_info()
        peak = getattr(mi, "peak_wset", mi.rss)
        return peak / (1024 ** 3)
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 2)


class MemoryGuard:
    """Tue le processus (code 42) si le RSS depasse 5,80 Gio."""

    def __init__(self, label: str, limit_gib: float = MEM_LIMIT_GIB, interval: float = 0.05):
        import threading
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


def load_tokenizer() -> BPECharFallback:
    bpe = BPETokenizer.load(ROOT / "assets" / "e10_bpe1024.json")
    return BPECharFallback.load(ROOT / "assets" / "e10_bpe1024_oov.json", bpe)


def load_corpus() -> TokenizedCorpus:
    return TokenizedCorpus.load(corpus_dir() / "e10_tok.pt")


def load_inputs():
    return load_tokenizer(), load_corpus()


def load_base_payload(seed: int) -> dict:
    return torch.load(base_ckpt_dir() / f"base_s{int(seed)}.pt", map_location="cpu",
                      weights_only=False)


def load_base_model(seed: int):
    payload = load_base_payload(seed)
    cfg = LangueConfig.from_dict(payload.get("cfg", make_cfg(seed).to_dict()))
    base = build_model(cfg)
    base.load_state_dict(payload["model"], strict=True)
    base.eval()
    return base, payload


def make_cfg(seed: int, *, max_steps: int = 2800, lr: float = 3e-3) -> LangueConfig:
    return LangueConfig(
        d_model=48, n_heads=2, n_subspaces=2, tie_output=True,
        adapter_hidden=4842, vocab_size=1024, tokenizer="bpe1024_oov",
        seq_len=128, batch_size=8, lr=lr, weight_decay=0.01, grad_clip=1.0,
        seed=int(seed), max_steps=int(max_steps), max_seconds=1e9,
        eval_every=500, checkpoint_every=500, val_seq_len=128, val_batches=64,
    )


def _model_logits(model, x, word_index=None):
    if word_index is not None:
        try:
            return model(x, word_index=word_index)["logits"]
        except TypeError:
            pass
    return model(x)["logits"]


@torch.no_grad()
def evaluate_val_batched(
    model: torch.nn.Module,
    data: TokenizedCorpus,
    seq_len: int = 128,
    max_windows: int | None = None,
    batch_size: int = 32,
    word_index_fn=None,
) -> dict:
    """BPC validation sur les memes fenetres que token_val_windows, par lots."""
    model.eval()
    ids, lens = data.val_ids, data.val_lens
    n_windows = ids.numel() // (seq_len + 1)
    count = n_windows if max_windows is None else min(int(max_windows), n_windows)
    starts = [int(i * n_windows / count) * (seq_len + 1) for i in range(count)]
    xs = torch.stack([ids[s : s + seq_len] for s in starts])
    ys = torch.stack([ids[s + 1 : s + seq_len + 1] for s in starts])
    yls = torch.stack([lens[s + 1 : s + seq_len + 1] for s in starts])
    total_nll = 0.0
    total_tokens = 0
    total_chars = 0
    t0 = time.time()
    for i in range(0, count, batch_size):
        x = xs[i : i + batch_size]
        y = ys[i : i + batch_size]
        yl = yls[i : i + batch_size]
        widx = word_index_fn(x) if word_index_fn is not None else None
        logits = _model_logits(model, x, widx)
        nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1),
                              reduction="sum")
        total_nll += float(nll)
        total_tokens += int(y.numel())
        total_chars += int(yl.sum())
    model.train()
    return {
        "val_loss": total_nll / max(total_tokens, 1),
        "val_bpc": total_nll / (total_chars * LN2),
        "val_tokens": total_tokens,
        "val_chars": total_chars,
        "windows": count,
        "seconds": time.time() - t0,
    }


def load_clean_rows(kind: str) -> list[dict]:
    name = "test_large_v3_clean.csv" if kind == "large" else "test_ext_v6_clean.csv"
    path = clean_dir() / name
    return list(csv.DictReader(path.open(encoding="utf-8")))


@torch.no_grad()
def evaluate_phrases_batched(
    model: torch.nn.Module,
    tok,
    rows: list[dict],
    batch_size: int = 16,
    word_index_fn=None,
) -> dict:
    """Meme bpc que evaluate_test_phrases (v7), lots tries par longueur."""
    model.eval()
    items = []
    for row in rows:
        ids, lens = tok.encode_with_lengths(row["text"])
        items.append((ids[:-1], ids[1:], lens[1:]))
    items.sort(key=lambda z: len(z[0]))
    total_nll = total_chars = total_tokens = 0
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
        widx = word_index_fn(x) if word_index_fn is not None else None
        logits = _model_logits(model, x, widx)
        logp = F.log_softmax(logits, dim=-1)
        nll_tok = -logp.gather(-1, y.unsqueeze(-1)).squeeze(-1)
        real = yl > 0
        total_nll += float((nll_tok * real).sum())
        total_tokens += int(real.sum())
        total_chars += int(yl.sum())
    model.train()
    return {
        "test_bpc": total_nll / (total_chars * LN2),
        "test_nll": total_nll, "test_chars": total_chars,
        "test_tokens": total_tokens, "test_phrases": len(rows),
    }


def save_json(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def load_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
