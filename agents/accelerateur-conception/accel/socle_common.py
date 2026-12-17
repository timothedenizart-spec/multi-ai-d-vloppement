"""Accès en lecture seule au vrai socle P.U.L.S.E. (palier 10.1).

Réutilise les poids ``base_s*.pt`` et le corpus tokenisé ``e10_tok.pt`` du
dossier de travail du chat 10.1, sans jamais y écrire. L'entraînement, les
formules et la configuration sont exactement ceux de
``agents/etape10-exec/src/palier101.py`` (socle : 605 538 paramètres, BPE 1024,
d48, seq 128, lot 8, lr 3e-3).
"""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

# .../434ac.../accelerateur-conception/agents/accelerateur-conception/accel/socle_common.py
PROJECT_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_ETAPE10_EXEC = PROJECT_ROOT / "work" / "repo" / "agents" / "etape10-exec"
ETAPE10_EXEC = Path(os.environ.get("SOCLE_EXEC_ROOT", str(DEFAULT_ETAPE10_EXEC)))
SOCLE_WORK = ETAPE10_EXEC / "work"
SOCLE_ASSETS = ETAPE10_EXEC / "assets"
SOCLE_VENDOR = ETAPE10_EXEC / "vendor" / "socle_e1"

SOCLE_STEPS = 2800
SOCLE_BATCH = 8
SOCLE_LR = 3e-3
SOCLE_SEQ = 128
SOCLE_PARAMS = 605538

_SETUP_DONE = False


def setup_vendor() -> None:
    global _SETUP_DONE
    if _SETUP_DONE:
        return
    if str(SOCLE_VENDOR) not in sys.path:
        sys.path.insert(0, str(SOCLE_VENDOR))
    _SETUP_DONE = True


def load_inputs():
    setup_vendor()
    from pulse.tokenizer import BPETokenizer, BPECharFallback, TokenizedCorpus

    bpe = BPETokenizer.load(SOCLE_ASSETS / "e10_bpe1024.json")
    tok = BPECharFallback.load(SOCLE_ASSETS / "e10_bpe1024_oov.json", bpe)
    data = TokenizedCorpus.load(SOCLE_WORK / "e10_tok.pt")
    return tok, data


def make_cfg(seed: int = 0, *, max_steps: int = SOCLE_STEPS, batch_size: int = SOCLE_BATCH,
             lr: float = SOCLE_LR):
    setup_vendor()
    from pulse.langue import LangueConfig

    return LangueConfig(
        d_model=48, n_heads=2, n_subspaces=2, tie_output=True,
        adapter_hidden=4842, vocab_size=1024, tokenizer="bpe1024_oov",
        seq_len=SOCLE_SEQ, batch_size=int(batch_size), lr=float(lr),
        weight_decay=0.01, grad_clip=1.0,
        seed=int(seed), max_steps=int(max_steps), max_seconds=1e9,
        eval_every=500, checkpoint_every=500, val_seq_len=SOCLE_SEQ, val_batches=64,
    )


def build_model(seed: int = 0):
    setup_vendor()
    from pulse.langue import build_model as _build

    return _build(make_cfg(seed))


def load_saved_base(seed: int = 0):
    """Charge les poids entraînés ``base_s{seed}.pt`` (lecture seule)."""
    setup_vendor()
    payload = torch.load(SOCLE_WORK / "base" / f"base_s{seed}.pt", map_location="cpu", weights_only=False)
    model = build_model(seed)
    model.load_state_dict(payload["model"], strict=True)
    return model, payload


def token_batch(data, batch_size: int, seq_len: int, step: int, *, seed: int = 0):
    setup_vendor()
    from pulse.tokenizer import token_batch as _tb

    return _tb(data, batch_size, seq_len, step, seed=seed)


def canonical_state_bytes(model: nn.Module) -> bytes:
    """Octets canoniques de tous les paramètres/tampons, dans l'ordre du module."""
    chunks: list[bytes] = []
    for name, tensor in model.state_dict().items():
        t = tensor.detach().cpu().contiguous()
        chunks.append(name.encode("utf-8") + b"\x00" + str(t.dtype).encode("ascii") + b"\x00")
        chunks.append(str(tuple(t.shape)).encode("ascii") + b"\x00")
        chunks.append(t.numpy().tobytes())
    return b"".join(chunks)


def canonical_state_hash(model: nn.Module) -> tuple[str, int]:
    b = canonical_state_bytes(model)
    return hashlib.sha256(b).hexdigest(), len(b)


def one_step(model: nn.Module, opt: torch.optim.Optimizer, data, step: int, *, seed: int = 0,
             params=None) -> tuple[float, float, dict[str, float]]:
    """Un pas d'entraînement identique à ``train_socle`` de palier101.py.

    Retourne (loss, grad_norm, timings détaillés). Aucune formule n'est changée.
    """
    import time as _time

    timings: dict[str, float] = {}
    t0 = _time.perf_counter()
    x, y, _ = token_batch(data, SOCLE_BATCH, SOCLE_SEQ, step, seed=seed)
    timings["data_s"] = _time.perf_counter() - t0

    t0 = _time.perf_counter()
    opt.zero_grad(set_to_none=True)
    logits = model(x)["logits"]
    timings["forward_s"] = _time.perf_counter() - t0

    t0 = _time.perf_counter()
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
    timings["loss_s"] = _time.perf_counter() - t0

    t0 = _time.perf_counter()
    loss.backward()
    timings["backward_s"] = _time.perf_counter() - t0

    t0 = _time.perf_counter()
    params = list(model.parameters()) if params is None else params
    gnorm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
    timings["clip_s"] = _time.perf_counter() - t0

    t0 = _time.perf_counter()
    opt.step()
    timings["opt_s"] = _time.perf_counter() - t0
    return float(loss.detach()), gnorm, timings


def make_optimizer(model: nn.Module):
    return torch.optim.AdamW(model.parameters(), lr=SOCLE_LR, weight_decay=0.01)
