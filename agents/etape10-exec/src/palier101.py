"""Étape 10, palier 10.1 — socle, tokenisation r1 et pont MLP dense 384, en direct.

Modes (CLI) :
  prepare            construit work/e10_tok.pt, work/task_labels.npy, work/test_ext_v6.csv
  socle --seed S     entraîne le socle (socle-e1, 605 538 p, 2 800 pas) et l'évalue
  control --seed S   contrôle socle seul : 600 pas conjoints (3601..4200, lr 1,5e-3)
  bridge --seed S    pont MLP dense 384 sans clé ni mémoire, ordre B :
                     conjoint 600 pas, puis ponts seuls (socle gelé) 800 pas,
                     puis prolongation 1 200 pas (total gelé = 2 000 pas)
  r1                 tokenisation r1 : BPE 1024 sur 3 M de caractères, encodage
                     par tranches de 2 M en direct ET par étapes (vérifie l'égalité SHA-256)
  aggregate          agrège les mesures, deltas appariés, SE, graines gagnantes, p

Aucun poids ni corpus brut n'est commité ; work/ est ignoré par git.
"""
from __future__ import annotations

import argparse
import bisect
import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import psutil
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "vendor" / "socle_e1"
if str(VENDOR) not in sys.path:
    sys.path.insert(0, str(VENDOR))

from pulse.langue import LangueConfig, build_model  # noqa: E402
from pulse.tokenizer import BPETokenizer, BPECharFallback, TokenizedCorpus, token_batch  # noqa: E402

LN2 = math.log(2.0)
MEM_LIMIT_GIB = 5.80
WORK = ROOT / "work"
ASSETS = ROOT / "assets"
MESURES = ROOT / "mesures"

# Recette socle-e1 réellement codée dans le banc (e17_train.py / assemblage-v6).
# Le PLAN écrivait « lot 64, lr 2e-3 » ; le code et le run publié socle-e1
# (e17_next2800_d48_s0/summary.json) utilisent batch_size=8 et lr=3e-3.
SOCLE_STEPS = 2800
SOCLE_BATCH = 8
SOCLE_LR = 3e-3
SOCLE_SEQ = 128
SOCLE_PARAMS = 605538

# Recette assemblage v6 (ordre B).
JOINT_STEPS = 600
FROZEN_STEPS = 800
EXTRA_FROZEN_STEPS = 1200
LR_BASE_JOINT = 1.5e-3
LR_BRIDGE = 3e-3
BRIDGE_HIDDEN = 384
BRIDGE_VARIANT = "d_mlp384"


def rss_gib() -> float:
    return psutil.Process().memory_info().rss / (1024 ** 3)


class MemoryGuard:
    """Tue le processus (code 42) si le RSS dépasse la garde de 5,80 Gio."""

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


def save_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- #
# Données, configuration, évaluation
# --------------------------------------------------------------------------- #
def load_inputs():
    bpe = BPETokenizer.load(ASSETS / "e10_bpe1024.json")
    tok = BPECharFallback.load(ASSETS / "e10_bpe1024_oov.json", bpe)
    data = TokenizedCorpus.load(WORK / "e10_tok.pt")
    return tok, data


def load_test_rows() -> list[dict]:
    return list(csv.DictReader((ASSETS / "e10_test_phrases.csv").open(encoding="utf-8")))


def load_test_large_rows() -> list[dict]:
    return list(csv.DictReader((ASSETS / "test_large_v3.csv").open(encoding="utf-8")))


def load_test_ext_rows() -> list[dict]:
    return list(csv.DictReader((WORK / "test_ext_v6.csv").open(encoding="utf-8")))


def load_task_labels() -> torch.Tensor:
    import numpy as np
    arr = np.load(WORK / "task_labels.npy").astype(np.int64)
    return torch.from_numpy(arr)


def make_cfg(seed: int, *, max_steps: int = SOCLE_STEPS, batch_size: int = SOCLE_BATCH,
             lr: float = SOCLE_LR) -> LangueConfig:
    return LangueConfig(
        d_model=48, n_heads=2, n_subspaces=2, tie_output=True,
        adapter_hidden=4842, vocab_size=1024, tokenizer="bpe1024_oov",
        seq_len=SOCLE_SEQ, batch_size=int(batch_size), lr=float(lr),
        weight_decay=0.01, grad_clip=1.0,
        seed=int(seed), max_steps=int(max_steps), max_seconds=1e9,
        eval_every=500, checkpoint_every=500, val_seq_len=SOCLE_SEQ, val_batches=64,
    )


@torch.no_grad()
def evaluate_val_batched(model, data, seq_len: int = 128, max_windows: int | None = None,
                        batch_size: int = 32) -> dict:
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
        logits = model(x)["logits"]
        nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="sum")
        total_nll += float(nll)
        total_tokens += int(y.numel())
        total_chars += int(yl.sum())
    return {
        "val_loss": total_nll / max(total_tokens, 1),
        "val_bpc": total_nll / (total_chars * LN2),
        "val_tokens": total_tokens,
        "val_chars": total_chars,
        "windows": count,
        "seconds": time.time() - t0,
    }


@torch.no_grad()
def evaluate_phrases_batched(model, tok, rows: list[dict], batch_size: int = 16,
                             task_labels: torch.Tensor | None = None) -> dict:
    model.eval()
    items = []
    for row in rows:
        ids, lens = tok.encode_with_lengths(row["text"])
        items.append((ids[:-1], ids[1:], lens[1:]))
    items.sort(key=lambda z: len(z[0]))
    total_nll = total_chars = total_tokens = 0
    sel_hits = sel_total = 0
    target_deciles: list[int] = []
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
        if task_labels is not None:
            pred = logits.argmax(dim=-1)
            yreal = y[real]
            preal = pred[real]
            hit = task_labels[preal] == task_labels[yreal]
            sel_hits += int(hit.sum())
            sel_total += int(yreal.numel())
            target_deciles.extend(task_labels[yreal].tolist())
    out = {
        "test_bpc": total_nll / (total_chars * LN2),
        "test_nll": total_nll, "test_chars": total_chars,
        "test_tokens": total_tokens, "test_phrases": len(rows),
    }
    if task_labels is not None:
        out["selection_decile_acc"] = sel_hits / max(sel_total, 1)
        if target_deciles:
            counts = [target_deciles.count(k) for k in range(10)]
            out["selection_decile_majority"] = max(counts) / len(target_deciles)
        out["selection_decile_tokens"] = sel_total
    return out


def eval_suite(model, tok, data, rows40, rows_large, rows_ext, task_labels) -> dict:
    val = evaluate_val_batched(model, data, SOCLE_SEQ, max_windows=None, batch_size=32)
    t40 = evaluate_phrases_batched(model, tok, rows40, batch_size=16, task_labels=task_labels)
    tl = evaluate_phrases_batched(model, tok, rows_large, batch_size=16, task_labels=task_labels)
    te = evaluate_phrases_batched(model, tok, rows_ext, batch_size=16, task_labels=task_labels)
    return {
        "val_bpc_full": val["val_bpc"],
        "test_bpc_e10": t40["test_bpc"],
        "test_bpc_e10_tokens": t40["test_tokens"],
        "test_bpc_large": tl["test_bpc"],
        "test_large_tokens": tl["test_tokens"],
        "test_large_phrases": tl["test_phrases"],
        "test_bpc_ext": te["test_bpc"],
        "test_ext_tokens": te["test_tokens"],
        "test_ext_phrases": te["test_phrases"],
        "test_ext_chars": te["test_chars"],
        "selection_decile_large": tl["selection_decile_acc"],
        "selection_decile_large_majority": tl["selection_decile_majority"],
        "selection_decile_ext": te["selection_decile_acc"],
        "selection_decile_ext_majority": te["selection_decile_majority"],
        "eval_seconds": val["seconds"],
    }


# --------------------------------------------------------------------------- #
# Modèle pont : MLP dense 384, sans clé ni mémoire (variante d_mlp de v6)
# --------------------------------------------------------------------------- #
class DenseBridgeMLP(nn.Module):
    """MLP résiduel 48 -> hidden -> 48, porte vectorielle par canal (48)."""

    def __init__(self, d_model: int = 48, hidden: int = 384):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.inp = nn.Linear(d_model, hidden)
        self.out = nn.Linear(hidden, d_model)
        with torch.no_grad():
            self.out.weight.mul_(0.5)
            self.out.bias.zero_()
        self.gate = nn.Parameter(torch.full((d_model,), 0.1))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.gate * self.out(F.gelu(self.inp(self.norm(h))))


class PulseBridge(nn.Module):
    """Socle + pont MLP dense (sans clé ni mémoire). Même ordre que assemblage-v6."""

    def __init__(self, base: nn.Module, hidden: int = BRIDGE_HIDDEN, with_bridge: bool = True):
        super().__init__()
        self.base = base
        self.d_model = base.d_model
        self.mlp = DenseBridgeMLP(self.d_model, hidden=hidden) if with_bridge else None

    def bridge_params(self) -> list[nn.Parameter]:
        return list(self.mlp.parameters()) if self.mlp is not None else []

    def base_params(self) -> list[nn.Parameter]:
        return list(self.base.parameters())

    def forward(self, x: torch.Tensor) -> dict:
        if self.mlp is None:
            return {"logits": self.base(x)["logits"]}
        h = self.base.emb(x)
        h = h + self.base.memory(h)
        h = h + self.mlp(h)
        ctm = self.base.ctm(h)
        h = h + ctm["latents"][:, -1]
        h = self.base.refine(h, detach_between_steps=True)["out"]
        for k, (branch, gate) in enumerate(zip(self.base.branches, self.base.gates)):
            h = h + gate * branch(self.base.ortho.project_out(h, n_locked=k))
        if self.base.adapter is not None:
            h = h + self.base.adapter(h)
        logits = self.base.head(self.base.norm(h)) + self.base.aux_scale * ctm["logits"].mean(dim=1)
        return {"logits": logits}

    def gates_info(self) -> dict:
        if self.mlp is None:
            return {}
        g = self.mlp.gate.detach()
        return {
            "mlp_gate_abs_mean": float(g.abs().mean()),
            "mlp_gate_norm": float(g.norm()),
            "mlp_gate_numel": int(g.numel()),
        }

    def param_groups_counts(self) -> dict:
        count = lambda mod: int(sum(p.numel() for p in mod.parameters())) if mod is not None else 0
        return {
            "base": count(self.base),
            "key": 0,
            "memory": 0,
            "mlp": count(self.mlp),
            "total": int(sum(p.numel() for p in self.parameters())),
        }


# --------------------------------------------------------------------------- #
# Préparation des données
# --------------------------------------------------------------------------- #
def prepare_data() -> int:
    torch.set_num_threads(1)
    WORK.mkdir(parents=True, exist_ok=True)
    train_text = (WORK / "train.txt").read_text(encoding="utf-8")
    val_text = (WORK / "val.txt").read_text(encoding="utf-8")
    assert len(train_text) == 13_251_160, len(train_text)
    assert len(val_text) == 1_474_533, len(val_text)

    bpe = BPETokenizer.load(ASSETS / "e10_bpe1024.json")
    tok = BPECharFallback.load(ASSETS / "e10_bpe1024_oov.json", bpe)
    train_ids, train_lens = tok.encode_with_lengths(train_text)
    val_ids, val_lens = tok.encode_with_lengths(val_text)
    data = TokenizedCorpus(
        name="bpe1024_oov", train_ids=train_ids, val_ids=val_ids,
        train_lens=train_lens, val_lens=val_lens, vocab_size=bpe.vocab_size,
    )
    data.save(WORK / "e10_tok.pt")

    # task_labels.npy : déciles de fréquence, identiques à task_labels_v3.json
    import numpy as np
    counts = torch.bincount(data.train_ids, minlength=1024).numpy().astype(np.int64)
    total = int(counts.sum())
    order = np.argsort(-counts, kind="stable")
    csum = np.cumsum(counts[order])
    labels = np.zeros(1024, dtype=np.int64)
    for k in range(10):
        lo = 0 if k == 0 else int(np.searchsorted(csum, total * k / 10.0, side="right"))
        hi = 1024 if k == 9 else int(np.searchsorted(csum, total * (k + 1) / 10.0, side="right"))
        for tid in order[lo:hi]:
            labels[int(tid)] = k
    labels[counts == 0] = 9
    np.save(WORK / "task_labels.npy", labels)
    meta = json.loads((ASSETS / "task_labels_v3.json").read_text(encoding="utf-8"))
    labels_match = [int(x) for x in labels] == [int(x) for x in meta["labels"]]

    # Test externe v6, reconstruit exactement comme build_test_ext.py
    rows_large = load_test_large_rows()
    rows_e10 = load_test_rows()
    large_set = {r["text"] for r in rows_large}
    e10_set = {r["text"] for r in rows_e10}
    lines = []
    pos = 0
    for ln in val_text.splitlines(keepends=True):
        txt = ln.rstrip("\r\n")
        lines.append((pos, pos + len(txt), txt))
        pos += len(ln)
    cand = [(s, e, t) for s, e, t in lines if len(t) >= 20]
    ids = data.val_ids
    lens = data.val_lens
    nw = ids.numel() // 129
    starts = [int(i * nw / 256) * 129 for i in range(256)]
    intervals = [(s, s + 129) for s in starts]
    cum = torch.cumsum(lens, dim=0).tolist()

    def char_to_tok(c: int) -> int:
        return bisect.bisect_right(cum, c)

    selected = [i for i, (_, _, _) in enumerate(cand) if i % 20 in (13, 17)]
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
    rows = [{"id": i + 1, "text": tx} for i, tx in enumerate(kept)]
    out_csv = WORK / "test_ext_v6.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=["id", "text"])
        wr.writeheader()
        wr.writerows(rows)
    n_tokens = n_chars = 0
    for r in rows:
        ii, ll = tok.encode_with_lengths(r["text"])
        n_tokens += len(ii) - 1
        n_chars += int(sum(ll[1:]))
    sha_ext = sha256_file(out_csv)
    large_tokens = sum(len(tok.encode_with_lengths(r["text"])[0]) - 1 for r in rows_large)
    res = {
        "train_chars": len(train_text), "val_chars": len(val_text),
        "train_tokens": int(data.train_ids.numel()), "val_tokens": int(data.val_ids.numel()),
        "train_sha256": hashlib.sha256(train_text.encode("utf-8")).hexdigest(),
        "val_sha256": hashlib.sha256(val_text.encode("utf-8")).hexdigest(),
        "task_labels_match_v3_json": labels_match,
        "test_ext": {
            "phrases": len(rows), "tokens": n_tokens, "chars": n_chars,
            "excluded": excluded, "sha256": sha_ext,
            "phrases_ref": 462, "tokens_ref": 40620, "chars_ref": 115610,
            "sha256_ref": "1ee1481996335e327ba8a84088218603fc75c02f763a1427f05c20d96c6fe4c8",
        },
        "test_large": {"phrases": len(rows_large), "tokens": large_tokens, "tokens_ref": 24827},
        "test_e10": {"phrases": len(rows_e10)},
        "checks": {
            "ext_phrases_ok": len(rows) == 462,
            "ext_tokens_ok": n_tokens == 40620,
            "ext_chars_ok": n_chars == 115610,
            "ext_sha_ok": sha_ext == "1ee1481996335e327ba8a84088218603fc75c02f763a1427f05c20d96c6fe4c8",
            "large_tokens_ok": large_tokens == 24827,
            "labels_ok": labels_match,
        },
    }
    save_json(MESURES / "preparation.json", res)
    print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)
    assert all(res["checks"].values())
    return 0


# --------------------------------------------------------------------------- #
# Entraînement du socle
# --------------------------------------------------------------------------- #
def load_base(seed: int):
    payload = torch.load(WORK / "base" / f"base_s{seed}.pt", map_location="cpu",
                         weights_only=False)
    cfg = make_cfg(seed, max_steps=SOCLE_STEPS)
    base = build_model(cfg)
    base.load_state_dict(payload["model"], strict=True)
    return base, cfg, payload


def _atomic_save(obj, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def train_socle(seed: int) -> int:
    torch.set_num_threads(1)
    base_dir = WORK / "base"
    base_dir.mkdir(parents=True, exist_ok=True)
    log_path = WORK / "logs" / f"socle_s{seed}.jsonl"
    resume_path = base_dir / f"resume_socle_s{seed}.pt"
    guard = MemoryGuard(f"socle_s{seed}").start()
    t0 = time.time()
    tok, data = load_inputs()
    cfg = make_cfg(seed, max_steps=SOCLE_STEPS, batch_size=SOCLE_BATCH, lr=SOCLE_LR)
    model = build_model(cfg)
    params = int(sum(p.numel() for p in model.parameters()))
    assert params == SOCLE_PARAMS, params
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    start_step = 1
    train_seconds = 0.0
    if resume_path.exists():
        rs = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(rs["model"])
        opt.load_state_dict(rs["opt"])
        start_step = int(rs["step"]) + 1
        train_seconds = float(rs.get("train_seconds", 0.0))
        print(f"[socle s{seed}] reprise au pas {start_step}", flush=True)
    train_start = time.time()
    model.train()
    with log_path.open("a", encoding="utf-8") as fh:
        for step in range(start_step, SOCLE_STEPS + 1):
            x, y, _ = token_batch(data, cfg.batch_size, cfg.seq_len, step, seed=seed)
            opt.zero_grad(set_to_none=True)
            logits = model(x)["logits"]
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
            loss.backward()
            gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip))
            opt.step()
            if step <= 2 or step % 200 == 0 or step == SOCLE_STEPS:
                elapsed = train_seconds + (time.time() - train_start)
                row = {"part": "socle", "seed": seed, "step": step,
                       "train_loss": float(loss.detach()), "grad_norm": gnorm,
                       "elapsed_s": elapsed, "rss_gib": guard.peak}
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                print(f"[socle s{seed}] {step}/{SOCLE_STEPS} loss {row['train_loss']:.4f} "
                      f"g {gnorm:.3f} {elapsed:.1f}s", flush=True)
            if step % 200 == 0 and step < SOCLE_STEPS:
                _atomic_save({"model": model.state_dict(), "opt": opt.state_dict(),
                              "step": step, "seed": seed,
                              "train_seconds": train_seconds + (time.time() - train_start)},
                             resume_path)
    train_seconds += time.time() - train_start
    model.eval()
    rows40, rows_large, rows_ext = load_test_rows(), load_test_large_rows(), load_test_ext_rows()
    task_labels = load_task_labels()
    final = eval_suite(model, tok, data, rows40, rows_large, rows_ext, task_labels)
    peak = guard.stop()
    payload = {
        "model": model.state_dict(), "cfg": cfg.to_dict(), "step": SOCLE_STEPS,
        "params": params, "seed": seed, "final": final,
        "peak_rss_gib": peak, "seconds": time.time() - t0,
    }
    torch.save(payload, base_dir / f"base_s{seed}.pt")
    if resume_path.exists():
        resume_path.unlink()
    metrics = {
        "part": "socle", "seed": seed, "params": params,
        "recipe": {
            "tokenizer": "e10_bpe1024_oov", "d_model": 48, "seq_len": SOCLE_SEQ,
            "batch_size": SOCLE_BATCH, "lr": SOCLE_LR, "weight_decay": 0.01,
            "grad_clip": 1.0, "steps": SOCLE_STEPS,
            "note": "recette du code socle-e1/assemblage-v6 (e17_next2800_d48) ; "
                    "le PLAN écrivait lot 64/lr 2e-3 mais le run publié est lot 8/lr 3e-3",
        },
        "final": final,
        "train_seconds": train_seconds,
        "totals": {"seconds": time.time() - t0, "peak_rss_gib": peak},
    }
    save_json(MESURES / f"socle_s{seed}.json", metrics)
    print(f"[socle s{seed}] FINAL val_full {final['val_bpc_full']:.6f} "
          f"test40 {final['test_bpc_e10']:.6f} large {final['test_bpc_large']:.6f} "
          f"ext {final['test_bpc_ext']:.6f} {metrics['totals']['seconds']:.1f}s "
          f"rss {peak:.3f}", flush=True)
    return 0


# --------------------------------------------------------------------------- #
# Contrôle socle seul (600 pas conjoints, lr 1,5e-3, CE_LM)
# --------------------------------------------------------------------------- #
def train_control(seed: int) -> int:
    torch.set_num_threads(1)
    guard = MemoryGuard(f"control_s{seed}").start()
    t0 = time.time()
    tok, data = load_inputs()
    base, cfg, _payload = load_base(seed)
    rows40, rows_large, rows_ext = load_test_rows(), load_test_large_rows(), load_test_ext_rows()
    task_labels = load_task_labels()
    model = PulseBridge(base, with_bridge=False)
    opt = torch.optim.AdamW(model.base_params(), lr=LR_BASE_JOINT, weight_decay=0.01)
    resume_path = WORK / "full" / f"resume_control_s{seed}.pt"
    start_step = 1
    train_seconds = 0.0
    if resume_path.exists():
        rs = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(rs["model"]); opt.load_state_dict(rs["opt"])
        start_step = int(rs["step"]) + 1
        train_seconds = float(rs.get("train_seconds", 0.0))
        print(f"[control s{seed}] reprise au pas {start_step}", flush=True)
    model.train()
    train_start = time.time()
    log_path = WORK / "logs" / f"control_s{seed}.jsonl"
    with log_path.open("a", encoding="utf-8") as fh:
        for step in range(start_step, JOINT_STEPS + 1):
            x, y, _ = token_batch(data, SOCLE_BATCH, SOCLE_SEQ, 3600 + step, seed=seed)
            opt.zero_grad(set_to_none=True)
            logits = model(x)["logits"]
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
            loss.backward()
            gnorm = float(torch.nn.utils.clip_grad_norm_(model.base_params(), 1.0))
            opt.step()
            if step == 1 or step % 100 == 0 or step == JOINT_STEPS:
                elapsed = train_seconds + (time.time() - train_start)
                row = {"part": "control", "seed": seed, "step": step,
                       "lm_loss": float(loss.detach()), "grad_norm": gnorm,
                       "elapsed_s": elapsed, "rss_gib": guard.peak}
                fh.write(json.dumps(row) + "\n"); fh.flush()
                print(f"[control s{seed}] {step}/{JOINT_STEPS} lm {row['lm_loss']:.4f} "
                      f"g {gnorm:.3f} {elapsed:.1f}s", flush=True)
            if step % 200 == 0 and step < JOINT_STEPS:
                _atomic_save({"model": model.state_dict(), "opt": opt.state_dict(),
                              "step": step, "seed": seed,
                              "train_seconds": train_seconds + (time.time() - train_start)},
                             resume_path)
    train_seconds += time.time() - train_start
    model.eval()
    final = eval_suite(model, tok, data, rows40, rows_large, rows_ext, task_labels)
    peak = guard.stop()
    torch.save({"model": model.state_dict(), "seed": seed, "variant": "ctrl"},
               WORK / "full" / f"ctrl_s{seed}.pt")
    if resume_path.exists():
        resume_path.unlink()
    metrics = {
        "part": "control", "seed": seed, "params": model.param_groups_counts(),
        "recipe": {"steps": JOINT_STEPS, "batches": [3601, 4200], "lr_socle": LR_BASE_JOINT,
                   "loss": "CE_LM", "bridge": None},
        "final": final, "train_seconds": train_seconds,
        "totals": {"seconds": time.time() - t0, "peak_rss_gib": peak},
    }
    save_json(MESURES / f"control_s{seed}.json", metrics)
    print(f"[control s{seed}] FINAL val_full {final['val_bpc_full']:.6f} "
          f"test40 {final['test_bpc_e10']:.6f} large {final['test_bpc_large']:.6f} "
          f"ext {final['test_bpc_ext']:.6f} {metrics['totals']['seconds']:.1f}s "
          f"rss {peak:.3f}", flush=True)
    return 0


# --------------------------------------------------------------------------- #
# Pont MLP dense 384, sans clé ni mémoire — ordre B v6
# --------------------------------------------------------------------------- #
def _run_steps(model, opt, params, data, seed, start_batch, n_steps, phase,
               loss_tag, log_fh, guard, t_phase, milestones=()):
    model.train()
    total_loss = 0.0
    for step in range(1, n_steps + 1):
        x, y, _ = token_batch(data, SOCLE_BATCH, SOCLE_SEQ, start_batch + step, seed=seed)
        opt.zero_grad(set_to_none=True)
        logits = model(x)["logits"]
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        opt.step()
        total_loss += float(loss.detach())
        if step <= 2 or step % 100 == 0 or step == n_steps:
            row = {"part": "bridge", "phase": phase, "seed": seed, "step": step,
                   "batch": start_batch + step, "lm_loss": float(loss.detach()),
                   "grad_norm": gnorm, "elapsed_s": time.time() - t_phase,
                   "rss_gib": guard.peak}
            log_fh.write(json.dumps(row) + "\n"); log_fh.flush()
            print(f"[bridge s{seed} {phase}] {step}/{n_steps} lm {row['lm_loss']:.4f} "
                  f"g {gnorm:.3f} {row['elapsed_s']:.1f}s", flush=True)
    return total_loss / max(n_steps, 1)


def train_bridge(seed: int) -> int:
    torch.set_num_threads(1)
    guard = MemoryGuard(f"bridge_s{seed}").start()
    t0 = time.time()
    tok, data = load_inputs()
    base, cfg, _payload = load_base(seed)
    rows40, rows_large, rows_ext = load_test_rows(), load_test_large_rows(), load_test_ext_rows()
    task_labels = load_task_labels()
    model = PulseBridge(base, hidden=BRIDGE_HIDDEN, with_bridge=True)
    params = model.param_groups_counts()
    assert params["mlp"] == 37440 and params["base"] == SOCLE_PARAMS, params

    resume_path = WORK / "full" / f"resume_bridge_s{seed}.pt"
    x0, _, _ = token_batch(data, SOCLE_BATCH, SOCLE_SEQ, 3600, seed=seed)
    rs = torch.load(resume_path, map_location="cpu", weights_only=False) if resume_path.exists() else None
    if rs is None:
        # Écart initial aux logits du socle (porte du MLP initialisée à 0,1 comme en v6).
        with torch.no_grad():
            model.eval()
            ctrl_logits = PulseBridge(base, with_bridge=False)(x0)["logits"]
            bridge_logits = model(x0)["logits"]
            initial_delta = float((bridge_logits - ctrl_logits).abs().max())
        metrics = {
            "part": "bridge", "variant": BRIDGE_VARIANT, "seed": seed,
            "params": params,
            "architecture": "MLP dense 48->384->48, LayerNorm, GELU, porte vectorielle 48, "
                            "sans clé ni mémoire",
            "recipe": {
                "order": "B", "joint_steps": JOINT_STEPS, "joint_batches": [3601, 4200],
                "lr_socle_joint": LR_BASE_JOINT, "lr_bridge": LR_BRIDGE,
                "frozen_800_steps": FROZEN_STEPS, "frozen_800_batches": [2801, 3600],
                "frozen_2000_extra_steps": EXTRA_FROZEN_STEPS,
                "frozen_2000_batches": [8001, 9200],
                "optimizer": "AdamW wd 0.01, clip 1.0, CE_LM",
                "batch_size": SOCLE_BATCH, "seq_len": SOCLE_SEQ,
            },
            "initial_delta_logits_max": initial_delta,
            "stages": {}, "evals": {},
        }
        phase_idx = 0
        start_step = 1
        phase_prev_seconds = 0.0
        phase_loss_sum = 0.0
    else:
        model.load_state_dict(rs["model"])
        metrics = rs["metrics"]
        phase_idx = int(rs["phase_idx"])
        start_step = int(rs["step"]) + 1
        phase_prev_seconds = float(rs.get("phase_elapsed", 0.0))
        phase_loss_sum = float(rs.get("phase_loss_sum", 0.0))
        print(f"[bridge s{seed}] reprise phase {phase_idx} pas {start_step}", flush=True)

    phases = [
        {"name": "joint", "log_tag": "joint", "start_batch": 3600,
         "n_steps": JOINT_STEPS, "train_base": True, "eval_after": None},
        {"name": "frozen_800", "log_tag": "frozen800", "start_batch": 2800,
         "n_steps": FROZEN_STEPS, "train_base": False, "eval_after": "frozen_800"},
        {"name": "frozen_2000_extra", "log_tag": "frozen2000", "start_batch": 8000,
         "n_steps": EXTRA_FROZEN_STEPS, "train_base": False, "eval_after": "frozen_2000"},
    ]
    log_path = WORK / "logs" / f"bridge_s{seed}.jsonl"
    with log_path.open("a", encoding="utf-8") as fh:
        while phase_idx < len(phases):
            ph = phases[phase_idx]
            for p in model.base.parameters():
                p.requires_grad = bool(ph["train_base"])
            for p in model.bridge_params():
                p.requires_grad = True
            pg = []
            if ph["train_base"]:
                pg.append({"params": model.base_params(), "lr": LR_BASE_JOINT})
            pg.append({"params": model.bridge_params(), "lr": LR_BRIDGE})
            opt = torch.optim.AdamW(pg, weight_decay=0.01)
            if rs is not None and phase_idx == int(rs["phase_idx"]) and int(rs["step"]) > 0:
                opt.load_state_dict(rs["opt"])
            trainable = [p for p in model.parameters() if p.requires_grad]
            tp = time.time()
            model.train()
            n_steps = int(ph["n_steps"])
            for step in range(start_step, n_steps + 1):
                x, y, _ = token_batch(data, SOCLE_BATCH, SOCLE_SEQ,
                                      int(ph["start_batch"]) + step, seed=seed)
                opt.zero_grad(set_to_none=True)
                logits = model(x)["logits"]
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
                loss.backward()
                gnorm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0))
                opt.step()
                phase_loss_sum += float(loss.detach())
                if step <= 2 or step % 100 == 0 or step == n_steps:
                    elapsed = phase_prev_seconds + (time.time() - tp)
                    row = {"part": "bridge", "phase": ph["log_tag"], "seed": seed,
                           "step": step, "batch": int(ph["start_batch"]) + step,
                           "lm_loss": float(loss.detach()), "grad_norm": gnorm,
                           "elapsed_s": elapsed, "rss_gib": guard.peak}
                    fh.write(json.dumps(row) + "\n"); fh.flush()
                    print(f"[bridge s{seed} {ph['log_tag']}] {step}/{n_steps} "
                          f"lm {row['lm_loss']:.4f} g {gnorm:.3f} {elapsed:.1f}s", flush=True)
                if step % 200 == 0 and step < n_steps:
                    _atomic_save({"model": model.state_dict(), "opt": opt.state_dict(),
                                  "phase_idx": phase_idx, "step": step, "metrics": metrics,
                                  "phase_elapsed": phase_prev_seconds + (time.time() - tp),
                                  "phase_loss_sum": phase_loss_sum}, resume_path)
            phase_seconds = phase_prev_seconds + (time.time() - tp)
            metrics["stages"][ph["name"]] = {
                "seconds": phase_seconds, "avg_lm_loss": phase_loss_sum / max(n_steps, 1),
                "gates": model.gates_info(),
            }
            # état sauvé avant l'évaluation : si coupé pendant l'éval, on reprend ici
            _atomic_save({"model": model.state_dict(), "opt": opt.state_dict(),
                          "phase_idx": phase_idx, "step": n_steps, "metrics": metrics,
                          "phase_elapsed": phase_seconds, "phase_loss_sum": phase_loss_sum},
                         resume_path)
            if ph["name"] == "joint":
                model.eval()
                with torch.no_grad():
                    base.eval()
                    ctrl_logits = base(x0)["logits"]
                    bridge_logits = model(x0)["logits"]
                    djoint = float((bridge_logits - ctrl_logits).abs().max())
                metrics["stages"]["joint"]["delta_logits_vs_ctrl_max"] = djoint
            if ph["eval_after"] is not None:
                model.eval()
                metrics["evals"][ph["eval_after"]] = eval_suite(
                    model, tok, data, rows40, rows_large, rows_ext, task_labels)
            phase_idx += 1
            start_step = 1
            phase_prev_seconds = 0.0
            phase_loss_sum = 0.0
            rs = None
            if phase_idx < len(phases):
                _atomic_save({"model": model.state_dict(), "opt": opt.state_dict(),
                              "phase_idx": phase_idx, "step": 0, "metrics": metrics,
                              "phase_elapsed": 0.0, "phase_loss_sum": 0.0}, resume_path)
    peak = guard.stop()
    torch.save({"model": model.state_dict(), "seed": seed, "variant": BRIDGE_VARIANT},
               WORK / "full" / f"bridge384_s{seed}.pt")
    if resume_path.exists():
        resume_path.unlink()
    metrics["totals"] = {"seconds": time.time() - t0, "peak_rss_gib": peak}
    save_json(MESURES / f"bridge384_s{seed}.json", metrics)
    f800 = metrics["evals"]["frozen_800"]
    f2000 = metrics["evals"]["frozen_2000"]
    print(f"[bridge s{seed}] FINAL 800 large {f800['test_bpc_large']:.6f} ext "
          f"{f800['test_bpc_ext']:.6f} | 2000 large {f2000['test_bpc_large']:.6f} ext "
          f"{f2000['test_bpc_ext']:.6f} val {f2000['val_bpc_full']:.6f} "
          f"{metrics['totals']['seconds']:.1f}s rss {peak:.3f}", flush=True)
    return 0


# --------------------------------------------------------------------------- #
# Tokenisation r1 : BPE 1024 sur 3 M de caractères, encodage 2 M par tranche
# --------------------------------------------------------------------------- #
R1_CHARS = 3_000_000
R1_VOCAB = 1024
R1_MIN_FREQ = 2
R1_SLICE = 2_000_000


def _r1_prep(run_dir: Path) -> dict:
    """Prépare train.txt (copie du corpus), toktext 3 M et valid.txt (val entier)."""
    prep = run_dir / "ckpt" / "prep_train"
    prep.mkdir(parents=True, exist_ok=True)
    train_src = WORK / "train.txt"
    text = train_src.read_text(encoding="utf-8")
    (prep / "train.txt").write_text(text, encoding="utf-8")
    (prep / "toktext.txt").write_text(text[:R1_CHARS], encoding="utf-8")
    val_prep = run_dir / "ckpt" / "prep_valid"
    val_prep.mkdir(parents=True, exist_ok=True)
    val_text = (WORK / "val.txt").read_text(encoding="utf-8")
    (val_prep / "valid.txt").write_text(val_text, encoding="utf-8")
    return {
        "chars": len(text), "tokchars": min(R1_CHARS, len(text)),
        "valid_chars": len(val_text),
        "sha256_train": sha256_file(prep / "train.txt"),
        "sha256_toktext": sha256_file(prep / "toktext.txt"),
        "sha256_valid": sha256_file(val_prep / "valid.txt"),
    }


def _r1_train_bpe(run_dir: Path) -> dict:
    from tokenizers import ByteLevelBPETokenizer
    toktext = (run_dir / "ckpt" / "prep_train" / "toktext.txt").read_text(encoding="utf-8")
    out_dir = run_dir / "ckpt" / "train_bpe"
    out_dir.mkdir(parents=True, exist_ok=True)
    tk = ByteLevelBPETokenizer()
    tk.train_from_iterator([toktext], vocab_size=R1_VOCAB, min_frequency=R1_MIN_FREQ,
                           show_progress=False)
    tmpdir = out_dir / "_bpe_tmp"
    tmpdir.mkdir(parents=True, exist_ok=True)
    base = tmpdir / "bpe"
    tk.save(str(base))
    blob = base.read_bytes()
    (out_dir / "bpe.json").write_bytes(blob)
    shutil.rmtree(tmpdir, ignore_errors=True)
    Vv = tk.get_vocab_size()
    meta = {
        "vocab_requested": R1_VOCAB, "vocab": Vv, "min_frequency": R1_MIN_FREQ,
        "chars_trained": len(toktext), "tokenizer_bytes": len(blob),
        "sha256_tokenizer": hashlib.sha256(blob).hexdigest(),
    }
    (out_dir / "bpe_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def _r1_encode_slices(tokenizer_path: Path, text: str) -> list:
    from tokenizers import Tokenizer
    import numpy as np
    tk = Tokenizer.from_file(str(tokenizer_path))
    parts = []
    for i in range(0, max(1, len(text)), R1_SLICE):
        ids = tk.encode(text[i : i + R1_SLICE], add_special_tokens=False).ids
        parts.append(np.asarray(ids, dtype=np.int64))
    return parts


def r1_direct(run_dir: Path, guard: MemoryGuard, with_prep: bool = True) -> dict:
    t0 = time.time()
    if with_prep:
        prep_info = _r1_prep(run_dir)
    else:
        prep_info = {}
    t_bpe = time.time()
    bpe_info = _r1_train_bpe(run_dir)
    bpe_seconds = time.time() - t_bpe
    t_enc = time.time()
    text = (run_dir / "ckpt" / "prep_train" / "train.txt").read_text(encoding="utf-8")
    parts = _r1_encode_slices(run_dir / "ckpt" / "train_bpe" / "bpe.json", text)
    import numpy as np
    train_ids = np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)
    val_text = (run_dir / "ckpt" / "prep_valid" / "valid.txt").read_text(encoding="utf-8")
    valid_ids = np.concatenate(_r1_encode_slices(
        run_dir / "ckpt" / "train_bpe" / "bpe.json", val_text))
    enc_seconds = time.time() - t_enc
    out = run_dir / "direct"
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "train_ids.npy", train_ids)
    np.save(out / "valid_ids.npy", valid_ids)
    shutil.copyfile(run_dir / "ckpt" / "train_bpe" / "bpe.json", out / "bpe.json")
    files = {fn: {"bytes": (out / fn).stat().st_size, "sha256": sha256_file(out / fn)}
             for fn in ("bpe.json", "train_ids.npy", "valid_ids.npy")}
    res = {
        "mode": "direct (un seul processus, sans paquets)",
        "prep": prep_info, "bpe": bpe_info, "files": files,
        "packets_train": len(parts), "train_tokens": int(train_ids.size),
        "valid_tokens": int(valid_ids.size),
        "train_dtype": str(train_ids.dtype),
        "bpe_seconds": bpe_seconds, "encode_seconds": enc_seconds,
        "seconds": time.time() - t0, "peak_rss_gib": guard.peak,
    }
    save_json(run_dir / "direct_metrics.json", res)
    return res


def _r1_worker(args) -> int:
    """Exécute une étape R1 dans son propre processus et écrit worker.json."""
    run_dir = Path(args.run_dir)
    guard = MemoryGuard(f"r1_{args.stage}").start()
    t0 = time.time()
    stage = args.stage
    out_dir = run_dir / "ckpt" / stage
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = {}
    try:
        if stage == "prep":
            info = _r1_prep(run_dir)
            metrics.update(info)
        elif stage == "train_bpe":
            metrics.update(_r1_train_bpe(run_dir))
        elif stage.startswith("encode_train_"):
            idx = int(stage.split("_")[-1])
            text = (run_dir / "ckpt" / "prep_train" / "train.txt").read_text(encoding="utf-8")
            start, end = idx * R1_SLICE, min((idx + 1) * R1_SLICE, len(text))
            piece = text[start:end]
            import numpy as np
            from tokenizers import Tokenizer
            tk = Tokenizer.from_file(str(run_dir / "ckpt" / "train_bpe" / "bpe.json"))
            arr = np.asarray(tk.encode(piece, add_special_tokens=False).ids, dtype=np.int64)
            np.save(out_dir / "ids.npy", arr)
            metrics = {"index": idx, "start": start, "end": end, "chars": len(piece),
                       "tokens": int(arr.size), "dtype": str(arr.dtype),
                       "sha256_array": sha256_file(out_dir / "ids.npy")}
        elif stage == "concat_train":
            import numpy as np
            packet_dirs = sorted((run_dir / "ckpt").glob("encode_train_*"),
                                 key=lambda p: int(p.name.split("_")[-1]))
            indices = [int(p.name.split("_")[-1]) for p in packet_dirs]
            if indices != list(range(len(indices))):
                raise RuntimeError(f"ordre des paquets invalide: {indices}")
            arrs = [np.load(p / "ids.npy", mmap_mode="r") for p in packet_dirs]
            total = 0
            for a in arrs:
                total += int(a.shape[0])
            tmp = out_dir / "train_ids.npy.tmp"
            mm = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.int64, shape=(total,))
            h = hashlib.sha256()
            off = 0
            for a in arrs:
                mm[off:off + a.shape[0]] = a
                h.update(np.asarray(a).tobytes())
                off += int(a.shape[0])
            mm.flush()
            del mm
            os.replace(tmp, out_dir / "train_ids.npy")
            metrics = {"packets": len(packet_dirs), "indices": indices, "tokens": total,
                       "sha256_data": h.hexdigest()}
        elif stage == "encode_valid":
            import numpy as np
            from tokenizers import Tokenizer
            text = (run_dir / "ckpt" / "prep_valid" / "valid.txt").read_text(encoding="utf-8")
            tk = Tokenizer.from_file(str(run_dir / "ckpt" / "train_bpe" / "bpe.json"))
            parts = [np.asarray(tk.encode(text[i:i + R1_SLICE], add_special_tokens=False).ids,
                                dtype=np.int64)
                     for i in range(0, max(1, len(text)), R1_SLICE)]
            arr = np.concatenate(parts)
            np.save(out_dir / "valid_ids.npy", arr)
            metrics = {"chars": len(text), "tokens": int(arr.size),
                       "dtype": str(arr.dtype)}
        elif stage == "manifest":
            entries = {}
            for name, rel in {
                "bpe": "ckpt/train_bpe/bpe.json",
                "train_ids": "ckpt/concat_train/train_ids.npy",
                "valid_ids": "ckpt/encode_valid/valid_ids.npy",
            }.items():
                p = run_dir / rel
                entries[name] = {"file": rel, "bytes": p.stat().st_size,
                                 "sha256": sha256_file(p)}
            metrics = {"files": entries}
            (out_dir / "manifest.json").write_text(
                json.dumps(metrics, indent=2), encoding="utf-8")
        else:
            raise ValueError(f"étape inconnue: {stage}")
    finally:
        peak = guard.stop()
    (out_dir / "worker.json").write_text(json.dumps({
        "ok": True, "stage": stage, "metrics": metrics,
        "wall_seconds": time.time() - t0, "peak_rss_gib": peak,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


def r1_staged(run_dir: Path) -> dict:
    t0 = time.time()
    stages = ["prep", "train_bpe"]
    text = (WORK / "train.txt").read_text(encoding="utf-8")
    n_packets = int(math.ceil(len(text) / R1_SLICE))
    stages.extend(f"encode_train_{i:02d}" for i in range(n_packets))
    stages.extend(["concat_train", "encode_valid", "manifest"])
    rows = []
    wall_total = 0.0
    peak_max = 0.0
    for stage in stages:
        ts = time.time()
        cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "--mode", "r1_worker",
               "--stage", stage, "--run-dir", str(run_dir)]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        wall = time.time() - ts
        wall_total += wall
        if proc.returncode != 0:
            raise RuntimeError(f"r1 stage {stage} rc={proc.returncode}\n{proc.stderr[-2000:]}")
        wj = json.loads((run_dir / "ckpt" / stage / "worker.json").read_text(encoding="utf-8"))
        peak_max = max(peak_max, float(wj["peak_rss_gib"]))
        rows.append({"stage": stage, "wall_seconds": wall,
                     "worker_seconds": wj["wall_seconds"],
                     "peak_rss_gib": wj["peak_rss_gib"],
                     "tokens": wj["metrics"].get("tokens")})
    concat = json.loads((run_dir / "ckpt" / "concat_train" / "worker.json").read_text(encoding="utf-8"))
    valid = json.loads((run_dir / "ckpt" / "encode_valid" / "worker.json").read_text(encoding="utf-8"))
    bpe = json.loads((run_dir / "ckpt" / "train_bpe" / "worker.json").read_text(encoding="utf-8"))
    files = {}
    for name, rel in {
        "bpe.json": "ckpt/train_bpe/bpe.json",
        "train_ids.npy": "ckpt/concat_train/train_ids.npy",
        "valid_ids.npy": "ckpt/encode_valid/valid_ids.npy",
    }.items():
        p = run_dir / rel
        files[name] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
    res = {
        "mode": "par étapes (un processus par étape, paquets de 2 000 000 caractères)",
        "stages": rows, "files": files,
        "packets_train": n_packets,
        "train_tokens": concat["metrics"]["tokens"],
        "valid_tokens": valid["metrics"]["tokens"],
        "bpe": bpe["metrics"],
        "seconds": time.time() - t0, "wall_stages_sum_seconds": wall_total,
        "peak_rss_gib": peak_max,
    }
    save_json(run_dir / "staged_metrics.json", res)
    return res


def r1_invariance() -> int:
    torch.set_num_threads(1)
    run_dir = WORK / "r1_run"
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    # Direct : un seul processus, tout en mémoire, sans paquets sur disque.
    guard = MemoryGuard("r1_direct").start()
    direct = r1_direct(run_dir, guard)
    direct["peak_rss_gib"] = guard.stop()
    save_json(run_dir / "direct_metrics.json", direct)
    # Étapes : workers séparés + concaténation memmap dans l'ordre 0..N-1.
    staged = r1_staged(run_dir)
    checks = {}
    for fn in ("bpe.json", "train_ids.npy", "valid_ids.npy"):
        checks[fn] = direct["files"][fn]["sha256"] == staged["files"][fn]["sha256"]
    checks["dtype"] = direct["train_dtype"] == "int64"
    checks["tokens"] = (direct["train_tokens"] == staged["train_tokens"]
                        and direct["valid_tokens"] == staged["valid_tokens"])
    all_ok = all(checks.values())
    res = {
        "recipe": {
            "tokenizer": "ByteLevelBPETokenizer (tokenizers 0.23.3)",
            "vocab_size": R1_VOCAB, "min_frequency": R1_MIN_FREQ,
            "bpe_trained_on_chars": R1_CHARS, "slice_chars": R1_SLICE,
            "corpus": "agents/socle-e1/data/corpus2/train.txt (13 251 160 car.)",
            "validation": "agents/socle-e1/data/corpus2/val.txt (1 474 533 car.)",
            "mode_palier": "direct, sans paquets",
        },
        "direct": direct, "staged": staged,
        "identical_bit_for_bit": all_ok, "checks": checks,
    }
    save_json(MESURES / "r1_tokenisation.json", res)
    print("R1 direct:", json.dumps({k: direct[k] for k in
          ("train_tokens", "valid_tokens", "bpe_seconds", "encode_seconds", "seconds", "peak_rss_gib")}),
          flush=True)
    print("R1 staged:", json.dumps({k: staged[k] for k in
          ("train_tokens", "valid_tokens", "seconds", "peak_rss_gib")}), flush=True)
    print("R1 checks:", checks, "TOUT IDENTIQUE:", all_ok, flush=True)
    assert all_ok
    return 0


# --------------------------------------------------------------------------- #
# Agrégats et statistiques appariées
# --------------------------------------------------------------------------- #
def _paired_stats(deltas: list[float], lower_is_better: bool = True) -> dict:
    import numpy as np
    from scipy import stats
    n = len(deltas)
    arr = np.asarray(deltas, dtype=float)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if n > 1 else 0.0
    se = std / math.sqrt(n) if n > 0 else float("nan")
    if se == 0.0:
        t = 0.0 if mean == 0.0 else math.copysign(float("inf"), mean)
        p = 1.0 if mean == 0.0 else 0.0
    else:
        t = mean / se
        p = float(2.0 * stats.t.sf(abs(t), df=n - 1))
    wins = int(sum((d < 0) if lower_is_better else (d > 0) for d in deltas))
    return {"n": n, "mean": mean, "std": std, "se": se, "t": t, "p_two_sided": p,
            "wins": wins, "win_rate": wins / max(n, 1), "deltas": [float(d) for d in deltas]}


def aggregate() -> int:
    metrics = ["val_bpc_full", "test_bpc_e10", "test_bpc_large", "test_bpc_ext",
               "selection_decile_large", "selection_decile_ext"]
    lower = {"val_bpc_full": True, "test_bpc_e10": True, "test_bpc_large": True,
             "test_bpc_ext": True, "selection_decile_large": False,
             "selection_decile_ext": False}
    seeds = sorted(int(p.stem.split("_s")[-1]) for p in MESURES.glob("socle_s*.json"))
    controls = {}
    bridges = {}
    socles = {}
    for s in seeds:
        socles[s] = json.loads((MESURES / f"socle_s{s}.json").read_text(encoding="utf-8"))
        controls[s] = json.loads((MESURES / f"control_s{s}.json").read_text(encoding="utf-8"))
        bridges[s] = json.loads((MESURES / f"bridge384_s{s}.json").read_text(encoding="utf-8"))

    def summarize(d: dict) -> dict:
        vals = {}
        for m in metrics:
            arr = [d[s]["final"][m] for s in seeds]
            import numpy as np
            vals[m] = {"mean": float(np.mean(arr)), "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
                       "values": arr}
        # Bridge uses evals.frozen_2000 at final
        return vals

    def bridge_eval(s, point):
        return bridges[s]["evals"][point]

    out = {
        "seeds": seeds,
        "n_seeds": len(seeds),
        "socle": {
            "summary": summarize(socles),
            "params": SOCLE_PARAMS,
            "peak_rss_gib_max": max(socles[s]["totals"]["peak_rss_gib"] for s in seeds),
            "seconds_mean": float(sum(socles[s]["totals"]["seconds"] for s in seeds) / len(seeds)),
        },
        "control": {
            "summary": summarize(controls),
            "params": controls[seeds[0]]["params"],
            "peak_rss_gib_max": max(controls[s]["totals"]["peak_rss_gib"] for s in seeds),
            "seconds_mean": float(sum(controls[s]["totals"]["seconds"] for s in seeds) / len(seeds)),
        },
    }
    for point in ("frozen_800", "frozen_2000"):
        bsum = {}
        for m in metrics:
            arr = [bridge_eval(s, point)[m] for s in seeds]
            import numpy as np
            bsum[m] = {"mean": float(np.mean(arr)),
                       "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
                       "values": arr}
        comps = {}
        for m in metrics:
            deltas = [bridge_eval(s, point)[m] - controls[s]["final"][m] for s in seeds]
            comps[f"bridge_{point}_minus_control_{m}"] = _paired_stats(deltas, lower[m])
        out[f"bridge_{point}"] = {
            "summary": bsum,
            "params": bridges[seeds[0]]["params"],
            "peak_rss_gib_max": max(bridges[s]["totals"]["peak_rss_gib"] for s in seeds),
            "seconds_mean": float(sum(bridges[s]["totals"]["seconds"] for s in seeds) / len(seeds)),
            "comparisons_vs_control": comps,
        }
    # Comparaison interne 2000 - 800
    comp = {}
    for m in metrics:
        deltas = [bridge_eval(s, "frozen_2000")[m] - bridge_eval(s, "frozen_800")[m] for s in seeds]
        comp[f"bridge_frozen2000_minus_frozen800_{m}"] = _paired_stats(deltas, lower[m])
    out["bridge_frozen2000_vs_frozen800"] = comp
    save_json(MESURES / "palier101_resume.json", out)
    print(json.dumps({k: v for k, v in out.items() if k not in ("socle",)}, ensure_ascii=False, indent=1)[:4000])
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True,
                    choices=["prepare", "socle", "control", "bridge", "r1", "r1_worker", "aggregate"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stage", default="")
    ap.add_argument("--run-dir", default=str(WORK / "r1_run"))
    args = ap.parse_args()
    if args.mode == "prepare":
        return prepare_data()
    if args.mode == "socle":
        return train_socle(args.seed)
    if args.mode == "control":
        return train_control(args.seed)
    if args.mode == "bridge":
        return train_bridge(args.seed)
    if args.mode == "r1":
        return r1_invariance()
    if args.mode == "r1_worker":
        return _r1_worker(args)
    if args.mode == "aggregate":
        return aggregate()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
