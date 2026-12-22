"""Utilitaires partagés — invention-couche-calcul.

Réutilise le socle vendorisé (socle-e1) et le protocole apparié v7/sprint-ponts.
Aucun poids n'est écrit dans le dépôt : les checkpoints de base et le corpus tokenisé
sont lus dans un dossier de travail externe (work_root), résolu automatiquement.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import sys
import threading
from pathlib import Path

try:
    import resource
except ImportError:  # Windows
    resource = None

import psutil
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
AGENT_DIR = ROOT
VENDOR_SOCLE = ROOT / "vendor" / "socle_e1"
if str(VENDOR_SOCLE) not in sys.path:
    sys.path.insert(0, str(VENDOR_SOCLE))

from pulse.langue import LangueConfig, build_model  # noqa: E402
from pulse.tokenizer import BPETokenizer, BPECharFallback, TokenizedCorpus, token_batch  # noqa: E402

LN2 = math.log(2.0)
MEM_LIMIT_GIB = 5.80

CLEAN_SHA = {
    "test_large_v3_clean.csv": "db24705829b619412f713804117ae9138e104362aa92f1c323857bf25cd432dd",
    "test_ext_v6_clean.csv": "c56cb312385b208fed10873f75f9ff4b1c33c1d85ca733526ddf6a530248bf26",
}

# Banc independant issu de la branche freebuff/verification-sprint (bench/).
WIKI_SHA = {
    "wiki_ext.csv": "d9327479e97c8d0b09a0864ab7a3de424f37ea09260b4bea58ebebce41896a67",
    "wiki_large.csv": "cfe99caa5f7f12c2d53c99df7a67d870bff69c2bce177a4af2d33244063eeee1",
}
WIKI_PHRASES = {"wiki_ext.csv": 232, "wiki_large.csv": 116}


def resolve_work_root(cli_value: str | None = None) -> Path:
    """Trouve le dossier de travail local (work/) sans le versionner."""
    if cli_value:
        p = Path(cli_value).resolve()
        if not p.exists():
            raise SystemExit(f"work_root introuvable: {p}")
        return p
    env = os.environ.get("PULSE_WORK_ROOT")
    if env:
        p = Path(env).resolve()
        if p.exists():
            return p
    candidates = [ROOT / "work"]
    for base in ROOT.parents:
        candidates.append(base / "sprint-ponts" / "agents" / "sprint-ponts" / "work")
        candidates.append(base / "repo" / "agents" / "assemblage-v7" / "work")
    for cand in candidates:
        if (cand / "base" / "base_s0.pt").exists() and (cand / "e10_tok.pt").exists():
            return cand.resolve()
    raise SystemExit(
        "work_root introuvable (base/base_s0.pt + e10_tok.pt). "
        "Passer --work-root ou définir PULSE_WORK_ROOT."
    )


def rss_gib() -> float:
    return psutil.Process().memory_info().rss / (1024 ** 3)


def peak_rss_gib() -> float:
    if resource is None:
        mi = psutil.Process().memory_info()
        peak = getattr(mi, "peak_wset", mi.rss)
        return peak / (1024 ** 3)
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 2)


class MemoryGuard:
    """Tue le processus (code 42) si le RSS dépasse la garde de 5,80 Go."""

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


def load_tokenizer() -> BPECharFallback:
    bpe = BPETokenizer.load(ROOT / "assets" / "e10_bpe1024.json")
    return BPECharFallback.load(ROOT / "assets" / "e10_bpe1024_oov.json", bpe)


def load_inputs(work_root: Path) -> tuple[BPECharFallback, TokenizedCorpus]:
    tok = load_tokenizer()
    data = TokenizedCorpus.load(Path(work_root) / "e10_tok.pt")
    return tok, data


def load_clean_rows(name: str) -> list[dict]:
    path = ROOT / "assets" / "clean" / name
    got = hashlib.sha256(path.read_bytes()).hexdigest()
    expected = CLEAN_SHA[name]
    if got != expected:
        raise RuntimeError(f"sha256 mismatch {path}: {got} != {expected}")
    return list(csv.DictReader(path.open(encoding="utf-8")))


def load_wiki_rows(name: str) -> list[dict]:
    """Banc independant (wiki_ext.csv ou wiki_large.csv), SHA-256 verifie."""
    path = ROOT / "assets" / "bench" / name
    got = hashlib.sha256(path.read_bytes()).hexdigest()
    expected = WIKI_SHA[name]
    if got != expected:
        raise RuntimeError(f"sha256 mismatch {path}: {got} != {expected}")
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    if len(rows) != WIKI_PHRASES[name]:
        raise RuntimeError(f"nombre de phrases inattendu {path}: {len(rows)}")
    return rows


def make_cfg(seed: int, *, max_steps: int = 2800, lr: float = 3e-3) -> LangueConfig:
    return LangueConfig(
        d_model=48, n_heads=2, n_subspaces=2, tie_output=True,
        adapter_hidden=4842, vocab_size=1024, tokenizer="bpe1024_oov",
        seq_len=128, batch_size=8, lr=lr, weight_decay=0.01, grad_clip=1.0,
        seed=int(seed), max_steps=int(max_steps), max_seconds=1e9,
        eval_every=500, checkpoint_every=500, val_seq_len=128, val_batches=64,
    )


@torch.no_grad()
def evaluate_val_batched(
    model: torch.nn.Module,
    data: TokenizedCorpus,
    seq_len: int = 128,
    max_windows: int | None = None,
    batch_size: int = 32,
) -> dict:
    """BPC validation, mêmes fenêtres que token_val_windows, par lots."""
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
    for i in range(0, count, batch_size):
        x = xs[i : i + batch_size]
        y = ys[i : i + batch_size]
        yl = yls[i : i + batch_size]
        logits = model(x)["logits"]
        nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="sum")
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
    }


@torch.no_grad()
def evaluate_phrases_batched(model: torch.nn.Module, tok, rows: list[dict],
                             batch_size: int = 16) -> dict:
    """Même bpc que evaluate_test_phrases (mêmes phrases, mêmes caractères cibles)."""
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
        logits = model(x)["logits"]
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
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
