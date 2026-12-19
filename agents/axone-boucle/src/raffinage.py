"""Variantes de raffinage apres detection d'erreur (agent C).

Chaque variante prend (model, tok, question, bad_answer) et retourne une chaine.
Les variantes autonomes n'utilisent pas `expected` pour generer ou choisir.
La variante `gradient_supervise` utilise `expected` comme enseignant (correction
par gradient) : elle est fournie et mesuree separement, clairement etiquetee.

- `refine_current` : comportement actuel de la boucle (prompt de correction, 16 jetons).
- `refine_prompt_feedback` : retour explicite dans le prompt + 32 jetons.
- `refine_candidates_confidence` : 3 candidats, choix par confiance du modele
  (NLL la plus basse), sans reponse attendue.
- `refine_gradient_supervise` : correction contrastive (bonne reponse + penalite
  de la mauvaise) puis regeneration ; utilise `expected`.
"""
from __future__ import annotations

from boucle import generate_greedy
from feedback import answer_nll, apply_feedback

PROMPT_FEEDBACK_SUFFIX = " Mauvaise reponse : {bad} Ne repete pas cette reponse. Reponse correcte :"


def refine_current(model, tok, question: str, bad_answer: str, max_new_tokens: int = 16) -> str:
    return generate_greedy(model, tok, question + " Reponse : " + bad_answer + " Correction :",
                           max_new_tokens)


def refine_prompt_feedback(model, tok, question: str, bad_answer: str,
                           max_new_tokens: int = 32) -> str:
    prompt = question + PROMPT_FEEDBACK_SUFFIX.format(bad=bad_answer)
    return generate_greedy(model, tok, prompt, max_new_tokens)


def refine_candidates_confidence(model, tok, question: str, bad_answer: str) -> str:
    prompts = [
        (question, 16),
        (question + " Reponse : " + bad_answer + " Correction :", 16),
        (question + PROMPT_FEEDBACK_SUFFIX.format(bad=bad_answer), 32),
    ]
    best, best_nll = None, None
    for prompt, ntok in prompts:
        cand = generate_greedy(model, tok, prompt, ntok)
        nll = float(answer_nll(model, tok, question, cand))
        if best_nll is None or nll < best_nll:
            best, best_nll = cand, nll
    return best if best is not None else ""


def refine_gradient_supervise(model, tok, question: str, bad_answer: str, expected: str,
                              lr: float = 3e-3, steps: int = 10,
                              max_new_tokens: int = 16) -> str:
    """ATTENTION : utilise `expected` (supervision) ; ce n'est pas autonome."""
    apply_feedback(model, tok, question, "correction", expected, lr=lr, steps=steps,
                   wrong_answer=bad_answer if bad_answer != expected else None)
    return generate_greedy(model, tok, question, max_new_tokens)
