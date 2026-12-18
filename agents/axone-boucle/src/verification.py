"""Couche de verification / auto-controle : ne raffine QUE si une erreur est detectee.

Signaux disponibles :
- `expected` : reponse attendue (banque de reponses predefinies) -> similarite lexicale ;
- `second_answer` : second passage du modele -> similarite entre les deux reponses ;
- `model_conf` : confiance moyenne du modele (-log p) sur sa reponse.
Sans aucun signal, la verification ne peut pas conclure (pas de reecriture systematique).
"""
from __future__ import annotations

import re
import time

from feedback import answer_nll

WORD_RE = re.compile(r"[0-9a-zà-öø-ÿ]+")


def words(text: str) -> list[str]:
    return WORD_RE.findall((text or "").lower())


def similarity(a: str, b: str) -> float:
    """F1 sur les mots (multisets simples), entre 0 et 1."""
    wa, wb = words(a), words(b)
    if not wa and not wb:
        return 1.0
    if not wa or not wb:
        return 0.0
    sa, sb = set(wa), set(wb)
    inter = len(sa & sb)
    if inter == 0:
        return 0.0
    prec = inter / len(sa)
    rec = inter / len(sb)
    return 2 * prec * rec / (prec + rec)


def normalize_answer(text: str) -> str:
    return " ".join(words(text))


class Verifier:
    def __init__(self, similarity_threshold: float = 0.5, confidence_threshold: float = 1.5):
        self.sim_threshold = similarity_threshold
        self.conf_threshold = confidence_threshold

    def check(self, answer: str, expected: str | None = None, second_answer: str | None = None,
              model_conf: float | None = None) -> dict:
        if expected is not None:
            sim = similarity(answer, expected)
            return {"has_error": sim < self.sim_threshold, "signal": "expected",
                    "score": sim, "threshold": self.sim_threshold,
                    "reason": f"similarite {sim:.3f} avec la reponse attendue"}
        if second_answer is not None:
            sim = similarity(answer, second_answer)
            return {"has_error": sim < self.sim_threshold, "signal": "second_pass",
                    "score": sim, "threshold": self.sim_threshold,
                    "reason": f"similarite {sim:.3f} entre deux passages"}
        if model_conf is not None:
            return {"has_error": model_conf > self.conf_threshold, "signal": "confidence",
                    "score": model_conf, "threshold": self.conf_threshold,
                    "reason": f"confiance -log p {model_conf:.3f}"}
        return {"has_error": None, "signal": "none", "score": None, "threshold": None,
                "reason": "aucun signal de verification disponible"}


def refine_if_error(question: str, answer: str, verifier: Verifier, regenerate_fn,
                    expected: str | None = None, second_answer: str | None = None,
                    model_conf: float | None = None) -> dict:
    """Ne raffine que si la verification detecte une erreur."""
    check = verifier.check(answer, expected=expected, second_answer=second_answer,
                           model_conf=model_conf)
    t0 = time.time()
    refined = False
    final = answer
    if check["has_error"] is True:
        final = regenerate_fn(question, answer)
        refined = True
    return {"answer": answer, "final": final, "check": check, "refined": refined,
            "seconds": round(time.time() - t0, 4)}


def evaluate_verifier(records: list[dict]) -> dict:
    """records : {"has_error": bool|None, "really_wrong": bool}.

    false_alarm = erreur detectee alors que la reponse etait correcte ;
    missed = erreur non detectee alors que la reponse etait fausse.
    """
    n_wrong = n_right = fa = det = missed = 0
    for r in records:
        he, wrong = r.get("has_error"), bool(r.get("really_wrong"))
        if he is None:
            continue
        if wrong:
            n_wrong += 1
            if he:
                det += 1
            else:
                missed += 1
        else:
            n_right += 1
            if he:
                fa += 1
    return {
        "n_wrong": n_wrong, "n_right": n_right,
        "detected": det, "missed": missed, "false_alarms": fa,
        "detection_rate": (det / n_wrong) if n_wrong else None,
        "false_alarm_rate": (fa / n_right) if n_right else None,
    }


def model_self_confidence(model, tok, question: str, answer: str) -> float:
    return float(answer_nll(model, tok, question, answer))
