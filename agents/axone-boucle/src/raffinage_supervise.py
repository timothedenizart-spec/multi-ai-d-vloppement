"""Variante de raffinage SUPERVISEE par gradient (section 7, non autonome).

ATTENTION : cette fonction utilise `expected` comme enseignant. Elle est isolee
ici pour que `raffinage.py` (raffinage autonome) n'utilise jamais `expected`.
"""
from __future__ import annotations

from boucle import generate_greedy
from feedback import apply_feedback


def refine_gradient_supervise(model, tok, question: str, bad_answer: str, expected: str,
                              lr: float = 3e-3, steps: int = 10,
                              max_new_tokens: int = 16) -> str:
    """Utilise `expected` (supervision) ; ce n'est pas un raffinage autonome."""
    apply_feedback(model, tok, question, "correction", expected, lr=lr, steps=steps,
                   wrong_answer=bad_answer if bad_answer != expected else None)
    return generate_greedy(model, tok, question, max_new_tokens)
