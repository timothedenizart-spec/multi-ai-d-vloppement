"""Variantes de raffinage apres detection d'erreur (agent C).

Chaque variante prend (model, tok, question, bad_answer) et retourne une chaine.
AUCUNE variante de ce module n'utilise `expected` : il ne sert qu'a mesurer la
similarite apres coup. La variante supervisee par gradient (section 7, qui utilise
`expected` comme enseignant) est isolee dans `raffinage_supervise.py`.

- `refine_current` : comportement actuel de la boucle (prompt de correction, 16 jetons).
- `refine_prompt_feedback` : retour explicite dans le prompt + 32 jetons.
- `refine_candidates_confidence` : 3 candidats, choix par confiance du modele
  (NLL la plus basse), sans reponse attendue.
"""
from __future__ import annotations

from collections import defaultdict
import re

import torch
import torch.nn.functional as F

from boucle import generate_greedy
from common import encode_socle, forward_logits, sanitize_for_socle
from feedback import answer_nll

QUESTION_TEMPLATE_WORDS = frozenset(
    "explique quels sont les principes de du des que sais tu sur donne moi un conseil "
    "et la le l d a un une les au aux en pour par avec".split()
)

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




# ---------------------------------------------------------------------------
# Raffinage autonome (section 8) : N'UTILISE JAMAIS `expected`.
# Seuls la question, la reponse candidate et le modele servent.
# ---------------------------------------------------------------------------

def _word_set(text: str) -> set[str]:
    return set(re.findall(r"[0-9a-zà-öø-ÿ]+", (text or "").lower()))


def _full_word_tokens(tok) -> dict[str, list[int]]:
    by_word: dict[str, list[int]] = defaultdict(list)
    for i, t in enumerate(tok.tokens):
        s = t.strip()
        if s and re.fullmatch(r"[a-z]+", s):
            by_word[s].append(i)
    return by_word


@torch.no_grad()
def _constrained_decode(model, tok, prompt: str, allowed_words: set[str],
                        max_new_tokens: int = 16, norepeat: bool = True,
                        temperature: float | None = None, seed: int = 0) -> str:
    """Generation gloutonne (ou echantillonnee) masquee sur un vocabulaire de mots."""
    by_word = _full_word_tokens(tok)
    ids, _ = encode_socle(tok, prompt)
    ids = list(ids) or [0]
    gen = torch.Generator().manual_seed(seed)
    used: set[str] = set()
    out: list[int] = []
    for _ in range(max_new_tokens):
        cand = [i for w in allowed_words if w in by_word for i in by_word[w]
                if not (norepeat and w in used)]
        if not cand:
            break
        logits = forward_logits(model, torch.tensor([ids[-128:]], dtype=torch.long))[0, -1]
        mask = torch.full((tok.vocab_size,), float("-inf"))
        mask[cand] = 0.0
        logits = logits + mask
        if temperature is None:
            nxt = int(logits.argmax())
        else:
            nxt = int(torch.multinomial(F.softmax(logits / temperature, dim=-1), 1,
                                        generator=gen))
        used.add(tok.tokens[nxt].strip())
        ids.append(nxt)
        out.append(nxt)
    return tok.decode(out).strip()


def refine_constrained_greedy(model, tok, question: str, bad_answer: str,
                              max_new_tokens: int = 16) -> str:
    """Piste 1 : decodage contraint aux mots de la question et de la reponse candidate."""
    allowed = _word_set(question) | _word_set(bad_answer)
    prompt = question + " Reponse : " + bad_answer + " Correction :"
    return _constrained_decode(model, tok, prompt, allowed, max_new_tokens,
                               norepeat=True)


def refine_question_seed(model, tok, question: str, bad_answer: str) -> str:
    """Piste 1 (amorce) : ajoute les mots de contenu de la question a la reponse candidate.

    Extrait les mots de la question hors mots de gabarit ("explique", "quels", ...),
    sans regarder `expected`.
    """
    content = [w for w in re.findall(r"[a-z]+", sanitize_for_socle(question))
               if w not in QUESTION_TEMPLATE_WORDS]
    if not content:
        return bad_answer
    return (bad_answer + " " + " ".join(content)).strip()


def refine_question_seed_weighted(model, tok, question: str, bad_answer: str,
                                  top_k: int = 2) -> str:
    """Piste 4 (section 9) : amorce question ponderee par la vraisemblance du modele.

    Extrait les mots de contenu uniques de la question (hors mots de gabarit),
    note chacun par sa NLL conditionnelle juste apres (question + reponse
    candidate) sous le modele, garde les `top_k` plus probables et les ajoute a
    la reponse candidate. Aucun acces a `expected`.
    """
    words: list[str] = []
    for w in re.findall(r"[a-z]+", sanitize_for_socle(question)):
        if w not in QUESTION_TEMPLATE_WORDS and w not in words:
            words.append(w)
    if not words:
        return bad_answer
    prefix = question + " Reponse : " + bad_answer
    scored = sorted(words, key=lambda w: float(answer_nll(model, tok, prefix, w)))
    chosen = scored[:max(1, min(top_k, len(scored)))]
    return (bad_answer + " " + " ".join(chosen)).strip()


@torch.no_grad()
def _sample_tokens(model, tok, prompt: str, max_new_tokens: int, temperature: float,
                   seed: int, top_k: int = 40) -> str:
    ids, _ = encode_socle(tok, prompt)
    ids = list(ids) or [0]
    gen = torch.Generator().manual_seed(seed)
    out: list[int] = []
    for _ in range(max_new_tokens):
        logits = forward_logits(model, torch.tensor([ids[-128:]], dtype=torch.long))[0, -1]
        vals, idx = torch.topk(logits, top_k)
        filtered = torch.full_like(logits, float("-inf"))
        filtered[idx] = vals
        nxt = int(torch.multinomial(F.softmax(filtered / temperature, dim=-1), 1,
                                    generator=gen))
        ids.append(nxt)
        out.append(nxt)
    return tok.decode(out).strip()


def refine_select_likelihood(model, tok, question: str, bad_answer: str,
                             n_candidates: int = 4, max_new_tokens: int = 16,
                             include_bad: bool = False) -> str:
    """Piste 2 : N candidats avec le prompt de feedback, choisis par vraisemblance.

    Score interne = NLL conditionnelle moyenne de la reponse sous la question
    (plus bas = plus vraisemblable). Aucun acces a `expected`.
    """
    prompt = (question + PROMPT_FEEDBACK_SUFFIX.format(bad=bad_answer))
    temps = (0.8, 0.9, 1.0, 1.1, 1.2, 1.3)
    cands = [_sample_tokens(model, tok, prompt, max_new_tokens, temps[i % len(temps)],
                            seed=i + 1, top_k=40) for i in range(max(1, n_candidates))]
    if include_bad and bad_answer.strip():
        cands.append(bad_answer)
    return min(cands, key=lambda c: float(answer_nll(model, tok, question, c)))


def refine_iterative_likelihood(model, tok, question: str, bad_answer: str,
                                cycles: int = 3, max_new_tokens: int = 16) -> str:
    """Piste 3 : cycles courts du decodage contraint, meilleur candidat par vraisemblance."""
    best = bad_answer

    def score(ans: str) -> float:
        return float(answer_nll(model, tok, question, ans))

    best_score = score(best)
    for _ in range(max(1, cycles)):
        allowed = _word_set(question) | _word_set(best)
        prompt = question + " Reponse : " + best + " Correction :"
        cand = _constrained_decode(model, tok, prompt, allowed, max_new_tokens,
                                   norepeat=True)
        s = score(cand)
        if s < best_score:
            best, best_score = cand, s
    return best
