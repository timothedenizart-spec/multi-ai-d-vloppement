"""Utilitaires partagés — amélioration des concepts de calcul (SURSAUT, VITAL, NAB)."""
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

WIKI_SHA = {
    "wiki_ext.csv": "d9327479e97c8d0b09a0864ab7a3de424f37ea09260b4bea58ebebce41896a67",
    "wiki_large.csv": "cfe99caa5f7f12c2d53c99df7a67d870bff69c2bce177a4af2d33244063eeee1",
}
WIKI_PHRASES = {"wiki_ext.csv": 232, "wiki_large.csv": 116}


def resolve_work_root(cli_value: str | None = None) -> Path:
    """Trouve le dossier de travail local (base/base_s*.pt + e10_tok.pt), sans le versionner."""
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
    seen = []
    p = ROOT
    for base in [ROOT, *ROOT.parents]:
        seen.append(base / "work")
        seen.append(base / "sprint-ponts" / "agents" / "sprint-ponts" / "work")
        seen.append(base / "repo" / "agents" / "assemblage-v7" / "work")
    for cand in seen:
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


def load_wiki_rows(name: str) -> list[dict]:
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


def load_base(work_root: Path, seed: int):
    payload = torch.load(work_root / "base" / f"base_s{seed}.pt", map_location="cpu",
                         weights_only=False)
    cfg = make_cfg(seed, max_steps=2800)
    base = build_model(cfg)  # fixe le RNG global à cfg.seed, comme le contrôle
    base.load_state_dict(payload["model"], strict=True)
    base.eval()
    for p in base.parameters():
        p.requires_grad = False
    return base


@torch.no_grad()
def evaluate_phrases_batched(model: torch.nn.Module, tok, rows: list[dict],
                             batch_size: int = 16) -> dict:
    """Même bpc que l'évaluateur de référence (phrases, caractères cibles, tri par longueur)."""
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


@torch.no_grad()
def sursaut_selection_diagnostic(model: torch.nn.Module, tok, rows: list[dict]) -> dict:
    """H2 SURSAUT : NLL moyenne des jetons sélectionnés vs non sélectionnés (phrase par phrase)."""
    model.eval()
    nll_sel = 0.0
    n_sel = 0
    nll_other = 0.0
    n_other = 0
    for row in rows:
        ids, lens = tok.encode_with_lengths(row["text"])
        x = torch.tensor([ids[:-1]], dtype=torch.long)
        y = torch.tensor([ids[1:]], dtype=torch.long)
        yl = torch.tensor([lens[1:]], dtype=torch.long)
        out = model(x)
        logits = out["logits"]
        logp = F.log_softmax(logits, dim=-1)
        nll = -logp.gather(-1, y.unsqueeze(-1)).squeeze(-1)[0]
        mask = out.get("sel_mask")
        real = yl[0] > 0
        if mask is None:
            mask = torch.zeros_like(real)
        mask = mask[0] & real
        other = real & ~mask
        nll_sel += float(nll[mask].sum())
        n_sel += int(mask.sum())
        nll_other += float(nll[other].sum())
        n_other += int(other.sum())
    model.train()
    mean_sel = nll_sel / max(n_sel, 1)
    mean_other = nll_other / max(n_other, 1)
    return {
        "nll_selected_mean": mean_sel,
        "nll_unselected_mean": mean_other,
        "selected_token_fraction": n_sel / max(n_sel + n_other, 1),
        "relative_gap": (mean_sel - mean_other) / max(mean_other, 1e-12),
        "tokens_selected": n_sel,
        "tokens_unselected": n_other,
    }


def save_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
