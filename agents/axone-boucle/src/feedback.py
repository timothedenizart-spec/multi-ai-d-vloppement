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


def capture_anchor_state(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Capture une ancre figee (copies detachees des parametres) a appeler une fois."""
    return {n: p.detach().clone() for n, p in model.named_parameters()}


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
                   feedback_vec: torch.Tensor | None = None, signal: bool = False,
                   wrong_answer: str | None = None, wrong_weight: float = 1.0,
                   wrong_cap: float = 8.0,
                   allowed_token_ids: list[int] | None = None,
                   anchor_alpha: float = 0.0,
                   anchor_to: str | None = None,
                   anchor_state: dict[str, torch.Tensor] | None = None,
                   update_scope: str = "all",
                   head_rows: list[int] | None = None) -> dict:
    """Applique like / dislike / correction et retourne la mesure avant/apres.

    kind : "like" (renforce target_answer), "dislike" (penalise target_answer),
           "correction" (entraine sur la bonne reponse target_answer).
    correction avec wrong_answer : ajoute une penalite contrastive qui pousse
    aussi la probabilite de la mauvaise reponse vers le bas (NLL poussee vers le
    haut, plafonnee a wrong_cap pour eviter la divergence).
    allowed_token_ids (optionnel, correction seulement) : restreint la softmax de
    la perte aux lignes du vocabulaire listees (masque -inf ailleurs). Sans lui,
    comportement inchange.
    anchor_alpha (optionnel, dans [0, 1]) : ancrage L2 decouple vers les poids de
    depart apres chaque pas (p <- (1-alpha)*p + alpha*p_depart). 0 = inchange.
    anchor_to (optionnel) : None = ancre recapturee au debut de cet appel
    (comportement historique) ; "original" = ancre figee fournie par anchor_state
    (capturee une seule fois avec capture_anchor_state au debut d'une serie), donc
    identique pour toutes les lecons de la serie. anchor_state est obligatoire
    avec anchor_to="original".
    update_scope : "all" (defaut) ou "head" (seule la couche de sortie bouge).
    head_rows : si fourni, seules ces lignes de la couche de sortie recoivent
    une mise a jour (gradient nul sur les autres lignes).
    """
    if kind not in ("like", "dislike", "correction"):
        raise ValueError(f"retour inconnu : {kind}")
    allowed_ids = None
    if allowed_token_ids is not None:
        allowed_ids = torch.tensor(sorted(set(int(i) for i in allowed_token_ids)), dtype=torch.long)
    before = float(answer_nll(model, tok, question, target_answer))
    use_wrong = kind == "correction" and wrong_answer is not None and wrong_answer.strip() != ""
    wrong_before = float(answer_nll(model, tok, question, wrong_answer)) if use_wrong else None
    sig = signal_tensor([question]) if signal else None
    fb = feedback_vec.reshape(1, -1) if feedback_vec is not None else None
    direction = -1 if kind == "dislike" else 1
    losses = []
    head_names = ("base.ctm.readout.weight", "base.ctm.readout.bias",
                  "base.head.weight", "base.head.bias")
    if update_scope not in ("all", "head"):
        raise ValueError(f"update_scope inconnu : {update_scope}")
    anchor_sd = None
    if anchor_alpha > 0:
        if anchor_to == "original":
            if anchor_state is None:
                raise ValueError("anchor_to='original' exige anchor_state")
            anchor_sd = anchor_state
        elif anchor_to is None:
            anchor_sd = capture_anchor_state(model)
        else:
            raise ValueError(f"anchor_to inconnu : {anchor_to}")
    elif anchor_to is not None:
        raise ValueError("anchor_to exige anchor_alpha > 0")
    if update_scope == "head" or head_rows is not None:
        opt_params = [p for n, p in model.named_parameters() if n in head_names]
    else:
        opt_params = list(model.parameters())
    rows_idx = None
    if head_rows is not None:
        rows_idx = torch.tensor(sorted(set(int(i) for i in head_rows)), dtype=torch.long)
    for _ in range(max(1, steps)):
        model.train()
        opt = torch.optim.AdamW(opt_params, lr=lr)
        opt.zero_grad(set_to_none=True)
        ids, start = encode_qa(tok, question, target_answer)
        x = torch.tensor([ids[:-1]], dtype=torch.long)
        y = torch.tensor([ids[1:]], dtype=torch.long)
        out_kw = {}
        if sig is not None or fb is not None:
            out_kw["signal"] = sig
            out_kw["feedback_vec"] = fb
        logits = forward_logits(model, x, **out_kw)
        if allowed_ids is not None:
            mask = torch.full_like(logits, -1e9)
            mask[..., allowed_ids] = 0.0
            logits = logits + mask
        nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="none")
        nll = nll.reshape(-1)
        mask_tok = torch.zeros_like(nll, dtype=torch.bool)
        mask_tok[max(0, start - 1):] = True
        loss = nll[mask_tok].mean()
        if use_wrong:
            if allowed_ids is None:
                wrong_loss = answer_nll(model, tok, question, wrong_answer, grad=True)
            else:
                ids_w, start_w = encode_qa(tok, question, wrong_answer)
                xw = torch.tensor([ids_w[:-1]], dtype=torch.long)
                yw = torch.tensor([ids_w[1:]], dtype=torch.long)
                logits_w = forward_logits(model, xw, **out_kw)
                mask_w2 = torch.full_like(logits_w, -1e9)
                mask_w2[..., allowed_ids] = 0.0
                logits_w = logits_w + mask_w2
                nll_w = F.cross_entropy(logits_w.reshape(-1, logits_w.shape[-1]),
                                        yw.reshape(-1), reduction="none").reshape(-1)
                mask_w = torch.zeros_like(nll_w, dtype=torch.bool)
                mask_w[max(0, start_w - 1):] = True
                wrong_loss = nll_w[mask_w].mean()
            obj = weight * loss - weight * wrong_weight * torch.clamp(wrong_loss, max=wrong_cap)
        else:
            obj = direction * weight * loss
        obj.backward()
        if rows_idx is not None:
            for n, p in model.named_parameters():
                if n in head_names and p.grad is not None:
                    rm = torch.zeros(p.shape[0], dtype=torch.float32)
                    rm[rows_idx] = 1.0
                    p.grad.mul_(rm.view(-1, *([1] * (p.grad.dim() - 1))))
        torch.nn.utils.clip_grad_norm_(opt_params, 1.0)
        opt.step()
        if anchor_sd is not None:
            with torch.no_grad():
                for n, p in model.named_parameters():
                    p.mul_(1.0 - anchor_alpha).add_(anchor_sd[n], alpha=anchor_alpha)
        losses.append(float(loss.detach()))
    after = float(answer_nll(model, tok, question, target_answer))
    prob_before = float(torch.exp(-torch.tensor(before)))
    prob_after = float(torch.exp(-torch.tensor(after)))
    out = {
        "kind": kind, "question": question, "answer": target_answer,
        "nll_before": before, "nll_after": after,
        "prob_before": prob_before, "prob_after": prob_after,
        "delta_prob": prob_after - prob_before, "steps": steps, "lr": lr,
        "losses": losses,
        "effect_ok": (prob_after > prob_before) if kind != "dislike" else (prob_after < prob_before),
    }
    if wrong_before is not None:
        wrong_after = float(answer_nll(model, tok, question, wrong_answer))
        wp_before = float(torch.exp(-torch.tensor(wrong_before)))
        wp_after = float(torch.exp(-torch.tensor(wrong_after)))
        out.update({
            "wrong_answer": wrong_answer,
            "wrong_nll_before": wrong_before, "wrong_nll_after": wrong_after,
            "wrong_prob_before": wp_before, "wrong_prob_after": wp_after,
            "wrong_delta_prob": wp_after - wp_before,
            "wrong_decreased": bool(wp_after < wp_before),
            "wrong_weight": wrong_weight, "wrong_cap": wrong_cap,
        })
    return out
