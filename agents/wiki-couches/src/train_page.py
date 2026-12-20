"""Couche 4 : entrainement sur une page (200 passes) + garde-fous memoire.

Choix documente : « 200 fois dessus » = 200 epoques sur les passages de la page
(une epoque = un passage sur tous les passages de la page, sequence 128 jetons
BPE). Le nombre de passages depend de la longueur de la page ; ils sont comptes
et journalises. Chaque epoque fait un pas de gradient par passage.

Garde-fous :
- sauvegarde de l'etat avant chaque page (versions/), rollback bit a bit verifie ;
- mesure de la perte sur la page avant/apres chaque page ;
- mesure de retention sur les bancs v6 (val_full, test40, test large, test externe).
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from common import SEQ_LEN, forward_logits, save_json
from common import LN2


def passages_from_ids(ids: list[int], seq_len: int = SEQ_LEN) -> list[tuple[list[int], list[int]]]:
    """Decoupe une suite de jetons en passages (x, y) jusqu'a seq_len jetons.

    Le dernier passage est garde meme s'il est plus court que seq_len (au moins
    3 jetons), sinon toute page de moins de seq_len+1 jetons etait jetee et la
    fin de chaque page etait perdue.
    """
    out = []
    n = len(ids)
    for s in range(0, max(0, n - 1), seq_len):
        L = min(seq_len, n - 1 - s)
        if L < 3:
            continue
        x = ids[s:s + L]
        y = ids[s + 1:s + 1 + L]
        out.append((x, y))
    return out


def state_hash(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for name, t in sorted(model.state_dict().items()):
        h.update(name.encode("utf-8"))
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def save_state(model: torch.nn.Module, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = state_hash(model)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save({"state_dict": model.state_dict(), "sha256": digest}, tmp)
    tmp.replace(path)
    return digest


def restore_state(model: torch.nn.Module, path: Path) -> str:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(payload["state_dict"], strict=True)
    got = state_hash(model)
    if got != payload.get("sha256"):
        raise RuntimeError(f"rollback non bit-exact : {got} != {payload.get('sha256')}")
    return got


@torch.no_grad()
def evaluate_passages(model, passages, batch_size: int = 8) -> dict:
    model.eval()
    total_nll = total_tok = 0.0
    for i in range(0, len(passages), batch_size):
        chunk = passages[i:i + batch_size]
        maxlen = max(len(x) for x, _ in chunk)
        xs, ys, ms = [], [], []
        for x, y in chunk:
            pad = maxlen - len(x)
            xs.append(x + [0] * pad)
            ys.append(y + [0] * pad)
            ms.append([1] * len(x) + [0] * pad)
        x = torch.tensor(xs, dtype=torch.long)
        y = torch.tensor(ys, dtype=torch.long)
        m = torch.tensor(ms, dtype=torch.float32)
        logits = forward_logits(model, x)
        nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="none")
        total_nll += float((nll * m.reshape(-1)).sum())
        total_tok += float(m.sum())
    model.train()
    return {"loss_nats": total_nll / max(total_tok, 1.0), "tokens": int(total_tok),
            "passages": len(passages)}


def train_on_passages(model, passages, epochs: int = 200, lr: float = 1e-4,
                      seed: int = 0, grad_clip: float = 1.0,
                      log_every: int = 50, log: list | None = None) -> dict:
    """200 epoques : une passe AdamW par passage et par epoque (ordre melange)."""
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    gen = torch.Generator().manual_seed(seed)
    t0 = time.time()
    losses = []
    for epoch in range(1, epochs + 1):
        order = torch.randperm(len(passages), generator=gen).tolist() if len(passages) > 1 else [0]
        ep_loss = 0.0
        for idx in order:
            x_ids, y_ids = passages[idx]
            x = torch.tensor([x_ids], dtype=torch.long)
            y = torch.tensor([y_ids], dtype=torch.long)
            opt.zero_grad(set_to_none=True)
            logits = forward_logits(model, x)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            ep_loss += float(loss.detach())
        ep_loss /= max(1, len(order))
        losses.append(ep_loss)
        if log is not None and (epoch % log_every == 0 or epoch == epochs):
            log.append({"epoch": epoch, "loss_nats": ep_loss, "elapsed_s": round(time.time() - t0, 2)})
    return {"epochs": epochs, "passages": len(passages), "lr": lr,
            "loss_first": losses[0] if losses else None,
            "loss_last": losses[-1] if losses else None,
            "seconds": round(time.time() - t0, 2),
            "steps": epochs * len(passages)}
