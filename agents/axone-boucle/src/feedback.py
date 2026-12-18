"""Apprentissage avec like / dislike, correction humaine, versionnage et rollback.

- like : renforcer la reponse approuvee (descente de gradient sur la CE de la reponse).
- dislike : penaliser la reponse rejetee (montee de gradient sur la CE : pousser sa probabilite vers le bas).
- correction : entrainer sur la bonne reponse (question, bonne reponse) fournie par l'humain.

Chaque action mesure la probabilite (ou -log p) de la reponse avant et apres.
Chaque action cree une version dans le magasin de versions ; le rollback restaure
l'etat precedent et verifie qu'il est identique au bit (sha256 de l'etat).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from common import encode_socle, forward_logits, save_json
from couches import signal_tensor


def state_hash(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for name, t in sorted(model.state_dict().items()):
        h.update(name.encode("utf-8"))
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class VersionStore:
    """Magasin de versions : etat sauvegarde + hash, journal, rollback bit-exact."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.journal = self.root / "versions.jsonl"

    def save(self, model: torch.nn.Module, label: str) -> dict:
        digest = state_hash(model)
        n = len(self.list())
        path = self.root / f"v{n:04d}_{label}.pt"
        torch.save({"state_dict": model.state_dict(), "sha256": digest, "label": label}, path)
        rec = {"version": n, "label": label, "path": str(path), "sha256": digest}
        with self.journal.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    def list(self) -> list[dict]:
        if not self.journal.exists():
            return []
        return [json.loads(l) for l in self.journal.read_text(encoding="utf-8").splitlines() if l.strip()]

    def rollback(self, model: torch.nn.Module, version: int | None = None) -> dict:
        versions = self.list()
        if not versions:
            raise RuntimeError("aucune version sauvegardee")
        rec = versions[version if version is not None else -1]
        payload = torch.load(rec["path"], map_location="cpu", weights_only=False)
        model.load_state_dict(payload["state_dict"], strict=True)
        got = state_hash(model)
        if got != payload["sha256"]:
            raise RuntimeError(f"rollback non bit-exact : {got} != {payload['sha256']}")
        return {**rec, "restored": True}


def encode_qa(tok, question: str, answer: str) -> tuple[list[int], int]:
    """Jetons de question + reponse ; start = premier indice cible de la reponse."""
    ids_q, _ = encode_socle(tok, question)
    ids, _ = encode_socle(tok, question + " " + answer)
    start = max(1, len(ids_q))
    if start >= len(ids):
        start = max(1, len(ids) - 1)
    return list(ids), start


def answer_nll(model, tok, question: str, answer: str, grad: bool = False) -> float:
    ids, start = encode_qa(tok, question, answer)
    x = torch.tensor([ids[:-1]], dtype=torch.long)
    y = torch.tensor([ids[1:]], dtype=torch.long)
    ctx = torch.no_grad() if not grad else torch.enable_grad()
    with ctx:
        logits = forward_logits(model, x)
        nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="none")
        nll = nll.reshape(-1)
        mask = torch.zeros_like(nll, dtype=torch.bool)
        mask[max(0, start - 1):] = True
        loss = nll[mask].mean()
    return loss


def _step(model, tok, question: str, answer: str, direction: int, lr: float) -> float:
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    opt.zero_grad(set_to_none=True)
    loss = answer_nll(model, tok, question, answer, grad=True)
    (direction * loss).backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    return float(loss.detach())


def apply_feedback(model, tok, question: str, kind: str, target_answer: str,
                   lr: float = 1e-3, steps: int = 1, weight: float = 1.0,
                   feedback_vec: torch.Tensor | None = None, signal: bool = False) -> dict:
    """Applique like / dislike / correction et retourne la mesure avant/apres.

    kind : "like" (renforce target_answer), "dislike" (penalise target_answer),
           "correction" (entraine sur la bonne reponse target_answer).
    """
    if kind not in ("like", "dislike", "correction"):
        raise ValueError(f"retour inconnu : {kind}")
    before = float(answer_nll(model, tok, question, target_answer))
    sig = signal_tensor([question]) if signal else None
    fb = feedback_vec.reshape(1, -1) if feedback_vec is not None else None
    direction = -1 if kind == "dislike" else 1
    losses = []
    for _ in range(max(1, steps)):
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=lr)
        opt.zero_grad(set_to_none=True)
        ids, start = encode_qa(tok, question, target_answer)
        x = torch.tensor([ids[:-1]], dtype=torch.long)
        y = torch.tensor([ids[1:]], dtype=torch.long)
        out_kw = {}
        if sig is not None or fb is not None:
            out_kw["signal"] = sig
            out_kw["feedback_vec"] = fb
        logits = forward_logits(model, x, **out_kw)
        nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="none")
        nll = nll.reshape(-1)
        mask = torch.zeros_like(nll, dtype=torch.bool)
        mask[max(0, start - 1):] = True
        loss = nll[mask].mean()
        (direction * weight * loss).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.detach()))
    after = float(answer_nll(model, tok, question, target_answer))
    prob_before = float(torch.exp(-torch.tensor(before)))
    prob_after = float(torch.exp(-torch.tensor(after)))
    return {
        "kind": kind, "question": question, "answer": target_answer,
        "nll_before": before, "nll_after": after,
        "prob_before": prob_before, "prob_after": prob_after,
        "delta_prob": prob_after - prob_before, "steps": steps, "lr": lr,
        "losses": losses,
        "effect_ok": (prob_after > prob_before) if kind != "dislike" else (prob_after < prob_before),
    }
