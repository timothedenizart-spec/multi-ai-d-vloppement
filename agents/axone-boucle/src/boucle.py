"""Boucle complete : question -> reponse -> verification -> (raffinage si erreur)
-> like/dislike -> (correction humaine) -> entrainement -> nouvelle version -> remesure.

Chaque etape est reelle (generation, gradient, version, rollback) et journalisee.
"""
from __future__ import annotations

import datetime
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from common import encode_socle, forward_logits
from feedback import VersionStore, answer_nll, apply_feedback
from verification import Verifier, refine_if_error


def now() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


@torch.no_grad()
def generate_greedy(model, tok, prompt: str, max_new_tokens: int = 24) -> str:
    model.eval()
    ids_q, _ = encode_socle(tok, prompt)
    ids = list(ids_q) or [0]
    out_ids = []
    for _ in range(max_new_tokens):
        x = torch.tensor([ids[-128:]], dtype=torch.long)
        logits = forward_logits(model, x)[0, -1]
        nxt = int(logits.argmax())
        ids.append(nxt)
        out_ids.append(nxt)
        if hasattr(tok, "eos_id") and tok.eos_id is not None and nxt == tok.eos_id:
            break
    try:
        text = tok.decode(out_ids)
    except Exception:
        text = " ".join(str(i) for i in out_ids)
    return text.strip()


def bank_loss(model, tok, rows: list[dict], limit: int | None = None) -> dict:
    """Perte moyenne (-log p par jeton) sur des paires (question, answer)."""
    rows = rows[:limit] if limit else rows
    tot = 0.0
    for r in rows:
        tot += float(answer_nll(model, tok, r["question"], r["answer"]))
    return {"n": len(rows), "mean_nll": tot / max(1, len(rows))}


def run_boucle(model, tok, store: VersionStore, question: str, expected: str | None = None,
               feedback: str | None = None, correction: str | None = None,
               verifier: Verifier | None = None, refine_fn=None,
               lr: float = 1e-3, steps: int = 1, max_new_tokens: int = 24,
               eval_rows: list[dict] | None = None, journal_path: Path | None = None,
               anchor_alpha: float = 0.0, anchor_to: str | None = None,
               anchor_state: dict | None = None) -> dict:
    """Un cycle complet sur une question. Retourne le journal du cycle."""
    t0 = time.time()
    verifier = verifier or Verifier()
    record: dict = {"ts": now(), "question": question, "expected": expected}

    # 1. version initiale (avant tout)
    v_before = store.save(model, "avant_cycle")

    # 2. reponse du modele
    answer = generate_greedy(model, tok, question, max_new_tokens)

    # 3. verification : expected si fourni, sinon confiance du modele
    conf = float(answer_nll(model, tok, question, answer))
    if expected is not None:
        check_kw = {"expected": expected}
    else:
        check_kw = {"model_conf": conf}

    def _regen(q: str, bad: str) -> str:
        if refine_fn is not None:
            return refine_fn(q, bad)
        return generate_greedy(model, tok, q + " Reponse : " + bad + " Correction :", max_new_tokens)

    ver = refine_if_error(question, answer, verifier, _regen, **check_kw)
    final = ver["final"]
    record["answer"] = answer
    record["final"] = final
    record["verification"] = ver["check"]
    record["refined"] = ver["refined"]
    record["self_confidence"] = conf

    # 4. retour like / dislike ou correction humaine -> entrainement reel
    fb_result = None
    if correction is not None:
        wrong_for_penalty = answer if answer.strip() and answer != correction else None
        fb_result = apply_feedback(model, tok, question, "correction", correction,
                                   lr=lr, steps=steps, wrong_answer=wrong_for_penalty,
                                   anchor_alpha=anchor_alpha, anchor_to=anchor_to,
                                   anchor_state=anchor_state)
        fb_result["kind"] = "correction"
        fb_result["corrected_prob_before"] = fb_result["prob_before"]
        fb_result["corrected_prob_after"] = fb_result["prob_after"]
        if answer != correction:
            wrong_nll_before = float(answer_nll(model, tok, question, answer))
            fb_result["old_answer_nll_before"] = wrong_nll_before
    elif feedback in ("like", "dislike"):
        target = final if final else answer
        fb_result = apply_feedback(model, tok, question, feedback, target, lr=lr, steps=steps)
    else:
        fb_result = {"kind": None, "effect_ok": None}
    record["feedback"] = fb_result

    # 5. versionnage apres entrainement (seulement si le modele a change)
    model_changed = fb_result.get("kind") in ("like", "dislike", "correction")
    v_after = store.save(model, fb_result.get("kind") or "sans_changement") if model_changed \
        else store.list()[-1]
    record["version_before"] = v_before
    record["version_after"] = v_after

    # 6. remesure sur le banc fige
    if eval_rows is not None:
        # perte avant deja impossible a recalculer sans l'ancien etat : on restaure, mesure, on remet
        if model_changed:
            store.rollback(model, v_before["version"])
            loss_before = bank_loss(model, tok, eval_rows)
            store.rollback(model, v_after["version"])
            loss_after = bank_loss(model, tok, eval_rows)
        else:
            loss_before = loss_after = bank_loss(model, tok, eval_rows)
        record["eval_before"] = loss_before
        record["eval_after"] = loss_after
        record["eval_delta"] = loss_after["mean_nll"] - loss_before["mean_nll"]
    record["seconds"] = round(time.time() - t0, 3)

    if journal_path is not None:
        journal_path = Path(journal_path)
        journal_path.parent.mkdir(parents=True, exist_ok=True)
        with journal_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record
