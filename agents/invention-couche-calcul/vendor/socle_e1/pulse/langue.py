"""Boucle d'entraînement de langue pour P.U.L.S.E.

Ce module ne cache rien :

* le modèle est le P.U.L.S.E. assemblé (``pulse.model.PULSE``), sans tête de copie
  et sans encodeur d'octets inutilisé ;
* la perte est l'entropie croisée du prochain octet, en nats, puis convertie en
  **bits par caractère** (``bpc = perte / ln 2``) ;
* un point de contrôle contient le modèle, l'optimiseur, le pas, le temps déjà
  consommé et l'état du générateur aléatoire, donc une reprise continue la même
  trajectoire ;
* l'arrêt est borné par ``max_seconds`` (vérifié à chaque pas) et par
  ``max_steps``.  Un arrêt sur le temps écrit quand même le point de contrôle et
  la dernière mesure.

Trois références sont fournies, sur les mêmes octets et le même découpage :

* ``UniformByte`` — probabilité uniforme sur l'alphabet observé ;
* ``CharNgram`` — n-gramme de caractères d'ordre 3, avec repli ;
* ``GRULM`` — petit réseau récurrent de taille comparable (environ 124 k
  paramètres).  Il est plus rapide que P.U.L.S.E. sur CPU : le budget comparé est
  le nombre de pas et de jetons, pas le temps machine.

Les métriques de texte (mots français, trigrammes, première faute) sont ici aussi,
pour que l'expérience E7 n'ait pas sa propre définition des chiffres.
"""

from __future__ import annotations

import csv
import json
import math
import os
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from pulse import corpus as corpus_mod
from pulse.model import PULSE
from pulse.tokenizer import TokenizedCorpus, token_batch, token_val_windows

__all__ = [
    "LangueConfig",
    "build_model",
    "evaluate",
    "evaluate_tokens",
    "validation_sequences",
    "bpc_from_loss",
    "train",
    "train_tokens",
    "load_checkpoint",
    "UniformByte",
    "CharNgram",
    "GRULM",
    "train_gru",
    "sample_texts",
    "sample_token_texts",
    "word_validity",
    "trigram_hit_rate",
    "first_fault",
    "sentence_rate",
    "sample_metrics",
    "LOG_FIELDS",
    "STEPS_FIELDS",
]

LOG_FIELDS = [
    "step",
    "train_loss",
    "val_loss",
    "val_bpc",
    "lr",
    "grad_norm",
    "elapsed_s",
    "tokens_seen",
    "params",
    "stop_reason",
]

# One row per training step.  Validation is measured every ``eval_every`` steps;
# the last measured value is carried on the other rows, and ``evaluated`` says
# whether that row contains a fresh validation measurement.
STEPS_FIELDS = [
    "step",
    "train_loss",
    "val_loss",
    "val_bpc",
    "lr",
    "grad_norm",
    "elapsed_s",
    "tokens_seen",
    "params",
    "evaluated",
]
LN2 = math.log(2.0)


@dataclass
class LangueConfig:
    """Everything that changes a training run, in one serialisable place."""

    d_model: int = 68
    n_heads: int = 4
    n_ticks: int = 1
    n_steps: int = 1
    seq_len: int = 128
    batch_size: int = 8
    lr: float = 3e-3
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    seed: int = 0
    max_steps: int = 800
    max_seconds: float = 900.0
    eval_every: int = 100
    checkpoint_every: int = 200
    val_seq_len: int = 128
    val_batches: int = 32
    sample_every: int = 200
    sample_chars: int = 80
    temperature: float = 0.7
    vocab_size: int = 256
    n_subspaces: int = 4
    tie_output: bool = False
    adapter_hidden: int = 0
    tokenizer: str = "byte"
    patience_fraction: float = 0.15

    def __post_init__(self) -> None:
        if self.n_subspaces < 1:
            raise ValueError("n_subspaces must be >= 1")
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if self.d_model % self.n_subspaces != 0:
            raise ValueError("d_model must be divisible by n_subspaces (orthogonal subspaces)")
        if self.adapter_hidden < 0:
            raise ValueError("adapter_hidden must be >= 0")
        if not 0.0 <= self.patience_fraction < 1.0:
            raise ValueError("patience_fraction must be in [0, 1)")
        if self.seq_len < 2 or self.batch_size < 1:
            raise ValueError("seq_len must be >= 2 and batch_size >= 1")
        if self.max_steps < 1 or self.max_seconds <= 0:
            raise ValueError("max_steps and max_seconds must be positive")
        if not 0.0 < self.temperature:
            raise ValueError("temperature must be positive")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "LangueConfig":
        fields = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in fields})


def build_model(cfg: LangueConfig, *, seed: int | None = None) -> PULSE:
    """Build the language model.  Fixed seed, byte vocabulary, no copy head."""
    torch.manual_seed(cfg.seed if seed is None else int(seed))
    return PULSE(
        vocab_size=cfg.vocab_size,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        n_ticks=cfg.n_ticks,
        n_steps=cfg.n_steps,
        key_shift=1,
        copy_head=False,
        use_byte_encoder=False,
        n_subspaces=cfg.n_subspaces,
        tie_output=cfg.tie_output,
        adapter_hidden=cfg.adapter_hidden,
    )


def bpc_from_loss(loss: float) -> float:
    """Convert a natural-log cross entropy into bits per character."""
    return float(loss) / LN2


def _eval_windows(corpus: corpus_mod.Corpus, cfg: LangueConfig, max_batches: int | None = None):
    windows = corpus_mod.val_batches(
        corpus.val_bytes, cfg.val_seq_len,
        max_batches=cfg.val_batches if max_batches is None else int(max_batches),
    )
    for start in range(0, len(windows), cfg.batch_size):
        chunk = windows[start : start + cfg.batch_size]
        x = torch.cat([w[0] for w in chunk], dim=0)
        y = torch.cat([w[1] for w in chunk], dim=0)
        yield x, y


def validation_sequences(
    corpus: corpus_mod.Corpus, cfg: LangueConfig, max_batches: int | None = None
) -> list[list[int]]:
    """The exact byte sequences scored by :func:`evaluate`, with their context.

    A window is ``context + targets``: the first byte is only context, the 128
    following bytes are the targets.  The 3-gramme is scored on these same
    sequences, so the comparison uses one sample, not two.
    """
    sequences: list[list[int]] = []
    for x, y in _eval_windows(corpus, cfg, max_batches=max_batches):
        # x and y are shifted by one; x[:, 0] is the context of y[:, 0].
        row = torch.cat([x[:, :1], y], dim=1)[0]
        sequences.append([int(v) for v in row.tolist()])
    return sequences


@torch.no_grad()
def evaluate(
    model: nn.Module,
    corpus: corpus_mod.Corpus,
    cfg: LangueConfig,
    *,
    max_batches: int | None = None,
) -> dict:
    """Validation loss and bits per character, over fixed windows.

    ``max_batches`` overrides the cap: pass a number larger than the number of
    windows to evaluate the complete validation set.
    """
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for x, y in _eval_windows(corpus, cfg, max_batches=max_batches):
        logits = model(x)["logits"]
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="sum")
        total_loss += float(loss)
        total_tokens += int(y.numel())
    loss = total_loss / max(1, total_tokens)
    return {
        "val_loss": loss,
        "val_bpc": bpc_from_loss(loss),
        "val_tokens": total_tokens,
    }


def _atomic_save(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_checkpoint(path: str | Path, model: nn.Module | None = None, optimizer=None) -> dict:
    """Load a checkpoint; optionally restore the model and the optimiser."""
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    if model is not None:
        model.load_state_dict(payload["model"])
    if optimizer is not None and "optimizer" in payload:
        optimizer.load_state_dict(payload["optimizer"])
    if "torch_rng" in payload:
        torch.set_rng_state(payload["torch_rng"])
    return payload


def _check_resume_config(saved: dict, cfg: LangueConfig) -> None:
    fixed = ("d_model", "n_heads", "n_ticks", "n_steps", "seq_len", "batch_size",
             "seed", "vocab_size", "n_subspaces", "adapter_hidden")
    defaults = {"n_subspaces": 4, "adapter_hidden": 0}
    for key in fixed:
        if int(saved.get(key, defaults.get(key, -1))) != int(getattr(cfg, key)):
            raise ValueError(
                f"resume config mismatch for {key}: checkpoint={saved.get(key)} now={getattr(cfg, key)}"
            )


def train(
    corpus: corpus_mod.Corpus,
    cfg: LangueConfig,
    run_dir: str | Path,
    *,
    resume: bool = False,
    on_eval: Callable[[int, nn.Module, dict], None] | None = None,
    verbose: bool = True,
) -> dict:
    """Train P.U.L.S.E. on the byte corpus, with checkpoints and a CSV journal.

    Returns a dict with ``model``, ``step``, ``elapsed``, ``params``, ``rows`` and
    ``stop_reason``.  The function never runs past ``max_seconds``; it saves the
    checkpoint before returning.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = run_dir / "checkpoint.pt"
    log_path = run_dir / "log.csv"
    steps_path = run_dir / "steps.csv"

    model = build_model(cfg)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    step = 0
    elapsed = 0.0
    tokens_seen = 0
    rows: list[dict] = []
    stop_reason = "steps"
    best_val = float("inf")

    if resume and checkpoint_path.exists():
        # Check the architecture before touching the weights: a mismatched
        # checkpoint must fail with a clear message, not a shape RuntimeError.
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        _check_resume_config(payload.get("cfg", {}), cfg)
        model.load_state_dict(payload["model"])
        if "optimizer" in payload:
            optimizer.load_state_dict(payload["optimizer"])
        # The CSV must say the learning rate the optimiser really uses.  A resume
        # with a new --lr is allowed, but it must take effect, not be cosmetic.
        for group in optimizer.param_groups:
            group["lr"] = cfg.lr
            group["weight_decay"] = cfg.weight_decay
        if "torch_rng" in payload:
            torch.set_rng_state(payload["torch_rng"])
        step = int(payload.get("step", 0))
        elapsed = float(payload.get("elapsed", 0.0))
        tokens_seen = int(payload.get("tokens_seen", 0))
        best_val = float(payload.get("best_val", float("inf")))
        if verbose:
            print(f"resume: step {step}, {elapsed:.1f}s already used")

    write_header = not (resume and log_path.exists())
    log_has_rows = log_path.exists() and log_path.stat().st_size > 0
    steps_has_rows = steps_path.exists() and steps_path.stat().st_size > 0
    log_fh = log_path.open("a" if resume and log_has_rows else "w", newline="", encoding="utf-8")
    writer = csv.DictWriter(log_fh, fieldnames=LOG_FIELDS)
    if not (resume and log_has_rows) or write_header:
        writer.writeheader()

    steps_fh = steps_path.open(
        "a" if resume and steps_has_rows else "w", newline="", encoding="utf-8"
    )
    steps_writer = csv.DictWriter(steps_fh, fieldnames=STEPS_FIELDS)
    if not (resume and steps_has_rows):
        steps_writer.writeheader()
    last_metrics = {"val_loss": float("nan"), "val_bpc": float("nan")}

    def write_step(current_step: int, train_loss: float, grad_norm: float,
                   evaluated: int) -> None:
        steps_writer.writerow({
            "step": current_step,
            "train_loss": train_loss,
            "val_loss": last_metrics["val_loss"],
            "val_bpc": last_metrics["val_bpc"],
            "lr": cfg.lr,
            "grad_norm": grad_norm,
            "elapsed_s": used(),
            "tokens_seen": tokens_seen,
            "params": params,
            "evaluated": int(evaluated),
        })

    params = int(model.num_parameters())
    pending: list[float] = []
    started = time.time()
    last_grad_norm = float("nan")

    def used() -> float:
        return elapsed + (time.time() - started)

    def record(current_step: int, train_loss: float, reason: str) -> dict:
        nonlocal best_val
        metrics = evaluate(model, corpus, cfg)
        last_metrics["val_loss"] = metrics["val_loss"]
        last_metrics["val_bpc"] = metrics["val_bpc"]
        best_val = min(best_val, metrics["val_bpc"])
        row = {
            "step": current_step,
            "train_loss": train_loss,
            "val_loss": metrics["val_loss"],
            "val_bpc": metrics["val_bpc"],
            "lr": cfg.lr,
            "grad_norm": last_grad_norm,
            "elapsed_s": used(),
            "tokens_seen": tokens_seen,
            "params": params,
            "stop_reason": reason,
        }
        writer.writerow(row)
        rows.append(row)
        if verbose:
            print(
                f"step {current_step:>5} | train {train_loss:6.3f} | "
                f"val {metrics['val_loss']:6.3f} | bpc {metrics['val_bpc']:5.3f} | "
                f"{used():6.1f}s",
                flush=True,
            )
        model.train()
        if on_eval is not None:
            on_eval(current_step, model, row)
        return row

    model.train()
    record(step, float("nan"), "start")
    write_step(step, float("nan"), float("nan"), 1)

    while step < cfg.max_steps:
        # max_seconds bounds one session, not the sum of all sessions.  A resumed
        # run with the same budget can therefore do useful work instead of
        # stopping immediately on the previous session's time.
        if time.time() - started >= cfg.max_seconds:
            stop_reason = "time"
            break
        step += 1
        x, y = corpus_mod.batch(
            corpus.train_bytes, cfg.batch_size, cfg.seq_len, step, seed=cfg.seed
        )
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)["logits"]
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        loss.backward()
        last_grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip))
        optimizer.step()
        tokens_seen += int(y.numel())
        pending.append(float(loss.detach()))

        evaluated = 1 if step % cfg.eval_every == 0 else 0
        if evaluated:
            record(step, sum(pending) / len(pending), "running")
            pending.clear()
        write_step(step, float(loss.detach()), last_grad_norm, evaluated)

        if step % cfg.checkpoint_every == 0:
            _atomic_save(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "step": step,
                    "elapsed": used(),
                    "tokens_seen": tokens_seen,
                    "cfg": cfg.to_dict(),
                    "params": params,
                    "best_val": best_val,
                    "torch_rng": torch.get_rng_state(),
                    "stop_reason": "running",
                },
                checkpoint_path,
            )

    if stop_reason == "steps" and step and (not rows or rows[-1]["step"] != step):
        record(step, sum(pending) / len(pending) if pending else float("nan"), "final")
    elif stop_reason == "time":
        record(step, sum(pending) / len(pending) if pending else float("nan"), "time")

    _atomic_save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "step": step,
            "elapsed": used(),
            "tokens_seen": tokens_seen,
            "cfg": cfg.to_dict(),
            "params": params,
            "best_val": best_val,
            "torch_rng": torch.get_rng_state(),
            "stop_reason": stop_reason,
        },
        checkpoint_path,
    )
    log_fh.flush()
    log_fh.close()
    steps_fh.flush()
    steps_fh.close()
    return {
        "model": model,
        "step": step,
        "elapsed": used(),
        "params": params,
        "rows": rows,
        "stop_reason": stop_reason,
        "best_val_bpc": best_val,
        "checkpoint": str(checkpoint_path),
        "log": str(log_path),
        "steps_log": str(steps_path),
    }


@torch.no_grad()
def evaluate_tokens(
    model: nn.Module,
    data: TokenizedCorpus,
    cfg: LangueConfig,
    *,
    max_batches: int | None = None,
) -> dict:
    """Validation loss and bits per **character** for a token model.

    The cross-entropy is measured per token, then divided by the number of
    source characters represented by the targets.  A token that covers three
    characters is therefore not counted as three times easier or harder.
    """
    model.eval()
    total_nll = 0.0
    total_tokens = 0
    total_chars = 0
    for x, y, yl in token_val_windows(
        data, cfg.val_seq_len,
        max_batches=cfg.val_batches if max_batches is None else int(max_batches),
    ):
        logits = model(x)["logits"]
        nll = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="sum"
        )
        total_nll += float(nll)
        total_tokens += int(y.numel())
        total_chars += int(yl.sum())
    if total_tokens == 0 or total_chars == 0:
        raise ValueError("empty validation windows")
    loss = total_nll / total_tokens
    return {
        "val_loss": loss,
        "val_bpc": total_nll / (total_chars * LN2),
        "val_tokens": total_tokens,
        "val_chars": total_chars,
    }


def train_tokens(
    data: TokenizedCorpus,
    cfg: LangueConfig,
    run_dir: str | Path,
    *,
    resume: bool = False,
    model: nn.Module | None = None,
    on_eval: Callable[[int, nn.Module, dict], None] | None = None,
    verbose: bool = True,
) -> dict:
    """Train a token model with checkpoints, per-step CSV and early stopping.

    ``max_seconds`` is a hard per-session cap.  Early stopping is the second
    stop rule: if validation bpc has not improved for ``patience_fraction`` of
    the time budget, the run stops cleanly and records ``stop_reason=early``.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = run_dir / "checkpoint.pt"
    log_path = run_dir / "log.csv"
    steps_path = run_dir / "steps.csv"

    model = model if model is not None else build_model(cfg)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    step = 0
    elapsed = 0.0
    tokens_seen = 0
    chars_seen = 0
    rows: list[dict] = []
    stop_reason = "steps"
    best_val = float("inf")
    best_step = 0
    best_elapsed = 0.0

    if resume and checkpoint_path.exists():
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        _check_resume_config(payload.get("cfg", {}), cfg)
        model.load_state_dict(payload["model"])
        if "optimizer" in payload:
            optimizer.load_state_dict(payload["optimizer"])
        for group in optimizer.param_groups:
            group["lr"] = cfg.lr
            group["weight_decay"] = cfg.weight_decay
        if "torch_rng" in payload:
            torch.set_rng_state(payload["torch_rng"])
        step = int(payload.get("step", 0))
        elapsed = float(payload.get("elapsed", 0.0))
        tokens_seen = int(payload.get("tokens_seen", 0))
        chars_seen = int(payload.get("chars_seen", 0))
        best_val = float(payload.get("best_val", float("inf")))
        best_step = int(payload.get("best_step", 0))
        best_elapsed = float(payload.get("best_elapsed", 0.0))
        if verbose:
            print(f"resume: step {step}, {elapsed:.1f}s already used", flush=True)

    log_has_rows = log_path.exists() and log_path.stat().st_size > 0
    steps_has_rows = steps_path.exists() and steps_path.stat().st_size > 0
    log_fh = log_path.open("a" if resume and log_has_rows else "w", newline="", encoding="utf-8")
    writer = csv.DictWriter(log_fh, fieldnames=LOG_FIELDS)
    if not (resume and log_has_rows):
        writer.writeheader()
    steps_fh = steps_path.open("a" if resume and steps_has_rows else "w", newline="", encoding="utf-8")
    steps_writer = csv.DictWriter(steps_fh, fieldnames=STEPS_FIELDS)
    if not (resume and steps_has_rows):
        steps_writer.writeheader()

    params = int(sum(p.numel() for p in model.parameters()))
    pending: list[float] = []
    started = time.time()
    last_grad_norm = float("nan")
    last_metrics = {"val_loss": float("nan"), "val_bpc": float("nan")}
    patience_s = max(0.0, float(cfg.patience_fraction)) * float(cfg.max_seconds)

    def used() -> float:
        return elapsed + (time.time() - started)

    def write_step(current_step: int, train_loss: float, grad_norm: float, evaluated: int) -> None:
        steps_writer.writerow({
            "step": current_step,
            "train_loss": train_loss,
            "val_loss": last_metrics["val_loss"],
            "val_bpc": last_metrics["val_bpc"],
            "lr": cfg.lr,
            "grad_norm": grad_norm,
            "elapsed_s": used(),
            "tokens_seen": tokens_seen,
            "params": params,
            "evaluated": int(evaluated),
        })

    def record(current_step: int, train_loss: float, reason: str, allow_early: bool) -> dict:
        nonlocal best_val, best_step, best_elapsed, stop_reason
        metrics = evaluate_tokens(model, data, cfg)
        last_metrics["val_loss"] = metrics["val_loss"]
        last_metrics["val_bpc"] = metrics["val_bpc"]
        if metrics["val_bpc"] < best_val:
            best_val = metrics["val_bpc"]
            best_step = current_step
            best_elapsed = used()
        row = {
            "step": current_step,
            "train_loss": train_loss,
            "val_loss": metrics["val_loss"],
            "val_bpc": metrics["val_bpc"],
            "lr": cfg.lr,
            "grad_norm": last_grad_norm,
            "elapsed_s": used(),
            "tokens_seen": tokens_seen,
            "params": params,
            "stop_reason": reason,
        }
        writer.writerow(row)
        rows.append(row)
        if verbose:
            print(
                f"step {current_step:>5} | train {train_loss:6.3f} | "
                f"val {metrics['val_loss']:6.3f} | bpc {metrics['val_bpc']:5.3f} | "
                f"{used():6.1f}s",
                flush=True,
            )
        model.train()
        if on_eval is not None:
            on_eval(current_step, model, row)
        if allow_early and patience_s > 0 and used() - best_elapsed >= patience_s:
            stop_reason = "early"
        return row

    model.train()
    record(step, float("nan"), "start", allow_early=False)
    write_step(step, float("nan"), float("nan"), 1)
    if resume:
        # A new session gets a fresh patience window, just as it gets a fresh
        # max_seconds; the best value itself is kept.
        best_elapsed = used()

    while step < cfg.max_steps:
        # ``used()`` already contains the time since ``started``; subtracting
        # ``started`` again would make the cap unreachable (fixed after the
        # first E8 smoke test).  ``max_seconds`` bounds this session only.
        if time.time() - started >= cfg.max_seconds:
            stop_reason = "time"
            break
        step += 1
        x, y, yl = token_batch(
            data, cfg.batch_size, cfg.seq_len, step, seed=cfg.seed
        )
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)["logits"]
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        loss.backward()
        last_grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip))
        optimizer.step()
        tokens_seen += int(y.numel())
        chars_seen += int(yl.sum())
        pending.append(float(loss.detach()))

        evaluated = 1 if step % cfg.eval_every == 0 else 0
        if evaluated:
            record(step, sum(pending) / len(pending), "running", allow_early=True)
            pending.clear()
        write_step(step, float(loss.detach()), last_grad_norm, evaluated)

        if step % cfg.checkpoint_every == 0:
            _atomic_save(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "step": step,
                    "elapsed": used(),
                    "tokens_seen": tokens_seen,
                    "chars_seen": chars_seen,
                    "cfg": cfg.to_dict(),
                    "params": params,
                    "best_val": best_val,
                    "best_step": best_step,
                    "best_elapsed": best_elapsed,
                    "torch_rng": torch.get_rng_state(),
                    "stop_reason": stop_reason,
                },
                checkpoint_path,
            )
        if stop_reason == "early":
            break

    if stop_reason == "steps" and step and (not rows or rows[-1]["step"] != step):
        record(step, sum(pending) / len(pending) if pending else float("nan"), "final", allow_early=False)
    elif stop_reason == "time":
        record(step, sum(pending) / len(pending) if pending else float("nan"), "time", allow_early=False)

    _atomic_save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "step": step,
            "elapsed": used(),
            "tokens_seen": tokens_seen,
            "chars_seen": chars_seen,
            "cfg": cfg.to_dict(),
            "params": params,
            "best_val": best_val,
            "best_step": best_step,
            "best_elapsed": best_elapsed,
            "torch_rng": torch.get_rng_state(),
            "stop_reason": stop_reason,
        },
        checkpoint_path,
    )
    log_fh.flush(); log_fh.close()
    steps_fh.flush(); steps_fh.close()
    return {
        "model": model,
        "step": step,
        "elapsed": used(),
        "tokens_seen": tokens_seen,
        "chars_seen": chars_seen,
        "params": params,
        "rows": rows,
        "stop_reason": stop_reason,
        "best_val_bpc": best_val,
        "best_step": best_step,
        "checkpoint": str(checkpoint_path),
        "log": str(log_path),
        "steps_log": str(steps_path),
    }


class UniformByte:
    """Reference: one probability per observed byte, identical everywhere."""

    def __init__(self, train_bytes: bytes):
        alphabet = sorted(set(train_bytes))
        if not alphabet:
            raise ValueError("empty training text")
        self.alphabet = alphabet
        self.bpc = math.log2(len(alphabet))

    def evaluate(self, val_bytes: bytes) -> float:
        unseen = set(val_bytes) - set(self.alphabet)
        if unseen:
            raise ValueError(f"validation contains bytes absent from training: {sorted(unseen)}")
        return self.bpc


class CharNgram:
    """Character 3-gram with backoff to 2-gram, 1-gram, then uniform.

    Add-``alpha`` smoothing is applied inside a context.  An unseen context backs
    off to the next shorter one; this is simple, deterministic, and needs no
    tuning on the validation set.  The probability mass is therefore not a single
    normalised model over all orders, but every token gets a valid probability.
    """

    def __init__(self, order: int = 3, alpha: float = 0.5):
        if order < 1:
            raise ValueError("order must be >= 1")
        if alpha <= 0:
            raise ValueError("alpha must be positive")
        self.order = int(order)
        self.alpha = float(alpha)
        self.counts: list[dict[tuple[int, ...], Counter]] = [dict() for _ in range(order + 1)]
        self.alphabet: list[int] = []

    def fit(self, text: bytes) -> "CharNgram":
        values = list(text)
        if not values:
            raise ValueError("empty training text")
        self.alphabet = sorted(set(values))
        for n in range(1, self.order + 1):
            table = self.counts[n]
            for i in range(n, len(values)):
                context = tuple(values[i - n : i])
                table.setdefault(context, Counter())[values[i]] += 1
        self.counts[0][()] = Counter(values)
        return self

    def log2_prob(self, byte: int, context: tuple[int, ...] | list[int]) -> float:
        vocab = len(self.alphabet)
        if vocab == 0:
            raise RuntimeError("call fit() first")
        context = tuple(context)
        for n in range(min(self.order, len(context)), -1, -1):
            key = context[-n:] if n else ()
            counter = self.counts[n].get(key)
            if not counter:
                continue
            total = sum(counter.values())
            count = counter.get(int(byte), 0)
            probability = (count + self.alpha) / (total + self.alpha * vocab)
            return math.log2(probability)
        return -math.log2(vocab)

    def bits_per_char(self, text: bytes) -> float:
        values = list(text)
        if not values:
            raise ValueError("empty validation text")
        total = 0.0
        for i, byte in enumerate(values):
            total += -self.log2_prob(byte, values[max(0, i - self.order) : i])
        return total / len(values)

    def bits_per_char_windows(self, sequences: list[list[int]]) -> float:
        """Same windows as the neural models: context resets at every window."""
        total = 0.0
        count = 0
        for values in sequences:
            for i in range(1, len(values)):
                total += -self.log2_prob(values[i], values[max(0, i - self.order) : i])
                count += 1
        if count == 0:
            raise ValueError("empty validation windows")
        return total / count

    @property
    def entries(self) -> int:
        return sum(len(table) for table in self.counts)


class GRULM(nn.Module):
    """Small recurrent reference: embedding -> GRU -> byte logits."""

    def __init__(self, vocab_size: int = 256, d_model: int = 64, hidden: int = 128):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed = nn.Embedding(vocab_size, d_model)
        self.gru = nn.GRU(d_model, hidden, batch_first=True)
        self.head = nn.Linear(hidden, vocab_size)

    def forward(self, x: torch.Tensor) -> dict:
        h, _ = self.gru(self.embed(x))
        return {"logits": self.head(h)}

    @torch.no_grad()
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def train_gru(
    corpus: corpus_mod.Corpus,
    cfg: LangueConfig,
    *,
    d_model: int = 64,
    hidden: int = 128,
    max_seconds: float | None = None,
    eval_every: int | None = None,
    verbose: bool = True,
) -> dict:
    """Train the GRU reference on exactly the same batches and budget."""
    torch.manual_seed(cfg.seed)
    model = GRULM(cfg.vocab_size, d_model=d_model, hidden=hidden)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    eval_every = eval_every or cfg.eval_every
    limit = cfg.max_seconds if max_seconds is None else float(max_seconds)
    started = time.time()
    rows: list[dict] = []
    pending: list[float] = []
    step = 0
    stop_reason = "steps"
    model.train()
    initial = evaluate(model, corpus, cfg)
    model.train()

    while step < cfg.max_steps:
        if time.time() - started >= limit:
            stop_reason = "time"
            break
        step += 1
        x, y = corpus_mod.batch(
            corpus.train_bytes, cfg.batch_size, cfg.seq_len, step, seed=cfg.seed
        )
        opt.zero_grad(set_to_none=True)
        logits = model(x)["logits"]
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()
        pending.append(float(loss.detach()))
        if step % eval_every == 0:
            metrics = evaluate(model, corpus, cfg)
            model.train()
            row = {
                "step": step,
                "train_loss": sum(pending) / len(pending),
                **metrics,
                "elapsed_s": time.time() - started,
                "params": int(model.num_parameters()),
            }
            rows.append(row)
            if verbose:
                print(
                    f"gru  step {step:>5} | train {row['train_loss']:6.3f} | "
                    f"bpc {row['val_bpc']:5.3f} | {time.time() - started:6.1f}s",
                    flush=True,
                )
            pending.clear()
    final = evaluate(model, corpus, cfg)
    return {
        "model": model,
        "params": int(model.num_parameters()),
        "step": step,
        "seconds": time.time() - started,
        "rows": rows,
        "initial": initial,
        "final": final,
        "stop_reason": stop_reason,
    }


@torch.no_grad()
def sample_texts(
    model: nn.Module,
    prompts: str | list[str],
    n_chars: int,
    *,
    temperature: float = 0.7,
    seed: int = 0,
    allowed_bytes: str | bytes | list[int] | None = None,
    context_len: int = 128,
) -> list[str]:
    """Autoregressive byte sampling, several prompts in parallel.

    ``allowed_bytes`` restricts the draw to the corpus alphabet.  This is a
    decoder constraint, stated in the doc: the raw model still has 256 outputs,
    and its validation loss is measured without this mask.
    """
    if n_chars < 1:
        raise ValueError("n_chars must be positive")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if isinstance(prompts, str):
        prompts = [prompts]
    if not prompts:
        raise ValueError("at least one prompt is required")
    if allowed_bytes is None:
        allowed = list(range(256))
    elif isinstance(allowed_bytes, bytes):
        allowed = list(allowed_bytes)
    elif isinstance(allowed_bytes, str):
        allowed = [ord(c) for c in allowed_bytes]
    else:
        allowed = [int(v) for v in allowed_bytes]
    allowed = sorted(set(v for v in allowed if 0 <= v < 256))
    if not allowed:
        raise ValueError("allowed_bytes is empty")

    encoded = [p.encode("ascii", errors="replace") for p in prompts]
    width = max(len(p) for p in encoded)
    if width == 0:
        encoded = [b" "] * len(encoded)
        width = 1
    # Left-pad with spaces: the model can read them, and no synthetic token is
    # introduced outside the byte vocabulary.
    rows = [b" " * (width - len(p)) + p for p in encoded]
    seq = torch.tensor([list(r) for r in rows], dtype=torch.long)
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    allowed_tensor = torch.zeros(256, dtype=torch.bool)
    allowed_tensor[torch.tensor(allowed, dtype=torch.long)] = True

    was_training = model.training
    model.eval()
    for _ in range(n_chars):
        context = seq[:, -context_len:]
        logits = model(context)["logits"][:, -1].float()
        logits = logits.masked_fill(~allowed_tensor.unsqueeze(0), -1e9)
        probs = torch.softmax(logits / float(temperature), dim=-1)
        nxt = torch.multinomial(probs, num_samples=1, generator=generator)
        seq = torch.cat([seq, nxt], dim=1)
    if was_training:
        model.train()
    return [corpus_mod.decode(row.tolist()) for row in seq]


@torch.no_grad()
def sample_token_texts(
    model: nn.Module,
    tokenizer,
    prompts: str | list[str],
    n_chars: int = 120,
    *,
    temperature: float = 0.7,
    seed: int = 0,
    context_len: int = 128,
    max_new_tokens: int = 512,
) -> list[str]:
    """Autoregressive sampling for a BPE or word model.

    The model samples tokens; decoding is the tokenizer's exact inverse for BPE
    and the documented ``?`` replacement for an unknown word token.  Sampling
    stops when the decoded text reaches ``n_chars`` characters.
    """
    if n_chars < 1 or temperature <= 0:
        raise ValueError("n_chars and temperature must be positive")
    if isinstance(prompts, str):
        prompts = [prompts]
    if not prompts:
        raise ValueError("at least one prompt is required")
    was_training = model.training
    model.eval()
    outputs: list[str] = []
    for offset, prompt in enumerate(prompts):
        # A trailing space becomes a standalone space token.  The corpus never
        # uses that token before a new word; stripping it keeps generation on
        # the same token distribution as training.
        prompt = prompt.rstrip()
        if not prompt:
            raise ValueError("prompt is empty after stripping trailing whitespace")
        ids = list(tokenizer.encode(prompt))
        if not ids:
            raise ValueError("prompt encodes to an empty sequence")
        seq = torch.tensor([ids], dtype=torch.long)
        generator = torch.Generator(device="cpu").manual_seed(int(seed) + offset)
        for _ in range(max_new_tokens):
            context = seq[:, -context_len:]
            logits = model(context)["logits"][:, -1].float()
            probs = torch.softmax(logits / float(temperature), dim=-1)
            nxt = torch.multinomial(probs, num_samples=1, generator=generator)
            seq = torch.cat([seq, nxt], dim=1)
            text = tokenizer.decode(seq[0].tolist())
            if len(text) >= n_chars:
                break
        outputs.append(tokenizer.decode(seq[0].tolist())[:n_chars])
    if was_training:
        model.train()
    return outputs


def word_validity(samples: list[str], dictionary: frozenset[str]) -> dict:
    """Fraction of generated words that are in the French word list."""
    total = 0
    valid = 0
    for sample in samples:
        for word in corpus_mod.tokenize_words(sample):
            total += 1
            if word in dictionary:
                valid += 1
    return {
        "words": total,
        "valid_words": valid,
        "word_validity": valid / total if total else 0.0,
    }


def trigram_hit_rate(samples: list[str], trigrams: set[tuple[str, str, str]]) -> dict:
    """Fraction of generated word trigrams that occur in the corpus."""
    total = 0
    hits = 0
    for sample in samples:
        words = corpus_mod.tokenize_words(sample)
        for trigram in zip(words, words[1:], words[2:]):
            total += 1
            if trigram in trigrams:
                hits += 1
    return {
        "trigrams": total,
        "trigram_hits": hits,
        "trigram_hit_rate": hits / total if total else 0.0,
    }


def first_fault(
    samples: list[str],
    dictionary: frozenset[str],
    *,
    unknown_marker: str | None = None,
) -> dict:
    """Characters generated before the first fault.

    A fault is an out-of-dictionary word, or ``unknown_marker`` when given
    (the word tokenizer decodes ``<unk>`` as ``?``).  Samples with no fault are
    reported separately and are not averaged into ``mean_chars`` (that would
    understate the length).  ``median_chars`` uses the same faulty samples.
    """
    import re

    lengths: list[int] = []
    no_fault = 0
    for sample in samples:
        positions: list[int] = []
        for match in re.finditer(r"[a-z]+", sample):
            if match.group(0) not in dictionary:
                positions.append(match.start())
        if unknown_marker:
            marker_at = sample.find(unknown_marker)
            if marker_at >= 0:
                positions.append(marker_at)
        if positions:
            lengths.append(min(positions))
        else:
            no_fault += 1
    lengths_sorted = sorted(lengths)
    if lengths_sorted:
        mid = len(lengths_sorted) // 2
        median = (
            lengths_sorted[mid]
            if len(lengths_sorted) % 2
            else (lengths_sorted[mid - 1] + lengths_sorted[mid]) / 2
        )
    else:
        median = 0.0
    return {
        "samples": len(samples),
        "no_fault": no_fault,
        "faulty_samples": len(lengths),
        "no_fault_rate": no_fault / len(samples) if samples else 0.0,
        "mean_chars": sum(lengths) / len(lengths) if lengths else 0.0,
        "median_chars": float(median),
        "max_chars": max(lengths) if lengths else 0,
    }


def sentence_rate(
    samples: list[str], *, min_words: int = 4, dictionary: frozenset[str] | None = None
) -> dict:
    """Fraction of samples with a sentence-like span.

    A span is a run between ``. ! ?`` with at least ``min_words`` words.  If a
    dictionary is given, every word of the span must be a French word.  This is
    still a cheap proxy, not a grammar checker; the hand check on 30 samples is
    the real test for level B.  Without the dictionary condition, random text
    with a period scores highly, which would be misleading.
    """
    if min_words < 1:
        raise ValueError("min_words must be positive")
    good = 0
    for sample in samples:
        normalized = sample.replace("\n", " ").replace("!", ".").replace("?", ".")
        for segment in normalized.split("."):
            words = corpus_mod.tokenize_words(segment)
            if len(words) < min_words:
                continue
            if dictionary is not None and any(word not in dictionary for word in words):
                continue
            good += 1
            break
    return {"samples": len(samples), "sentence_samples": good,
            "sentence_rate": good / len(samples) if samples else 0.0}


def sample_metrics(
    samples: list[str],
    dictionary: frozenset[str],
    trigrams: set[tuple[str, str, str]],
    *,
    unknown_marker: str | None = None,
) -> dict:
    """All text-level measures, in one dict."""
    metrics: dict = {}
    metrics.update(word_validity(samples, dictionary))
    metrics.update(trigram_hit_rate(samples, trigrams))
    metrics.update(first_fault(samples, dictionary, unknown_marker=unknown_marker))
    metrics.update(sentence_rate(samples, dictionary=dictionary))
    metrics["mean_words"] = (
        sum(len(corpus_mod.tokenize_words(s)) for s in samples) / len(samples)
        if samples else 0.0
    )
    return metrics


def write_json(path: str | Path, payload: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
