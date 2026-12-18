"""Distillation sur reponse : deux variantes a budget egal.

- `text` : entrainement sur la reponse texte de l'enseignant (CE sur ses jetons).
- `distribution` : alignement de la distribution de l'eleve sur celle de
  l'enseignant (KL symetrique/forward avec temperature).

Enseignant reel disponible ici : AXONE fournit une reponse TEXTE (vocabulaire
mots 1723), pas de logits alignes sur le vocabulaire BPE 1024 de P.U.L.S.E.
La variante `distribution` exige donc un fournisseur de logits enseignant ;
sans lui elle est declaree indisponible (pas de simulation).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from common import encode_socle, forward_logits
from feedback import answer_nll, encode_qa


def distill_text(model, tok, question: str, teacher_answer: str, lr: float = 1e-3,
                 steps: int = 1, weight: float = 1.0) -> dict:
    """Distillation sur la reponse texte de l'enseignant (budget : steps, weight)."""
    before = float(answer_nll(model, tok, question, teacher_answer))
    losses = []
    for _ in range(max(1, steps)):
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=lr)
        opt.zero_grad(set_to_none=True)
        loss = weight * answer_nll(model, tok, question, teacher_answer, grad=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.detach()) / max(weight, 1e-12))
    after = float(answer_nll(model, tok, question, teacher_answer))
    return {"mode": "text", "question": question, "nll_before": before, "nll_after": after,
            "delta_nll": after - before, "steps": steps, "weight": weight, "lr": lr,
            "losses": losses}


def distill_distribution(model, input_ids: list[int], teacher_logits: torch.Tensor,
                         lr: float = 1e-3, steps: int = 1, weight: float = 1.0,
                         temperature: float = 1.0) -> dict:
    """Distillation sur la distribution de l'enseignant (KL eleve || enseignant).

    input_ids : jetons d'entree de l'eleve (longueur S+1) ;
    teacher_logits : logits enseignant [S, V] alignes sur les cibles input_ids[1:].
    """
    if teacher_logits is None:
        raise ValueError("logits enseignant requis pour la distillation sur distribution")
    x = torch.tensor([input_ids[:-1]], dtype=torch.long)
    T = float(temperature)
    t_probs = F.softmax(teacher_logits / T, dim=-1)
    t_log = F.log_softmax(teacher_logits / T, dim=-1)

    @torch.no_grad()
    def kl_now() -> float:
        logits = forward_logits(model, x)[0]
        s_log = F.log_softmax(logits / T, dim=-1)
        return float(F.kl_div(s_log, t_probs, reduction="batchmean") * (T * T))

    before = kl_now()
    losses = []
    for _ in range(max(1, steps)):
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=lr)
        opt.zero_grad(set_to_none=True)
        logits = forward_logits(model, x)[0]
        s_log = F.log_softmax(logits / T, dim=-1)
        loss = weight * F.kl_div(s_log, t_probs, reduction="batchmean") * (T * T)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.detach()) / max(weight, 1e-12))
    after = kl_now()
    return {"mode": "distribution", "kl_before": before, "kl_after": after,
            "delta_kl": after - before, "steps": steps, "weight": weight, "lr": lr,
            "temperature": T, "losses": losses}


def distill_answer(model, tok, question: str, teacher_answer: str, mode: str = "text",
                   teacher_logits: torch.Tensor | None = None, **kw) -> dict:
    """Point d'entree unique ; `distribution` sans logits enseignant est refusee."""
    if mode == "text":
        return distill_text(model, tok, question, teacher_answer, **kw)
    if mode == "distribution":
        if teacher_logits is None:
            return {"mode": "distribution", "available": False,
                    "reason": "AXONE fournit une reponse texte (vocabulaire mots), pas des logits "
                              "alignes sur le vocabulaire BPE 1024 de P.U.L.S.E. ; "
                              "aucun fournisseur de logits enseignant n'est defini."}
        ids, _ = encode_socle(tok, question + " " + teacher_answer)
        return distill_distribution(model, list(ids), teacher_logits, **kw)
    raise ValueError(f"mode de distillation inconnu : {mode}")
