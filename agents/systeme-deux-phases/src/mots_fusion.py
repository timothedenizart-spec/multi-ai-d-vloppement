"""Candidat de levier ``mots`` : index des mots par lot, bit-exact.

``sgjepa_data.word_index_batch(x, tok)`` est appele a chaque pas (dans
``SystemeEtendu.forward``) : pour chaque ligne de ``x`` (8 x 128 jetons), il
decode les jetons en texte, calcule la longueur de chaque jeton, cherche les
mots ``[a-z]+`` par expression reguliere, puis convertit les positions de
caracteres en indices de jetons.

La version d'origine fait deux parcours des jetons (``tok.decode`` puis
``tok.char_lengths``), construit des tuples de spans et teste deux conditions
d'intersection par jeton et par mot.  Ici, le texte et les longueurs sont
obtenus en un seul parcours avec la table ``tok.tokens`` (memes chaines, memes
longueurs, meme repli ``encode_with_lengths`` si ``sum(lens) != len(text)``),
et les bornes de jetons sont des positions cumulees.  Pour chaque mot, on
retient exactement les jetons qui commencent avant la fin du mot et finissent
apres son debut, dans le meme ordre : la matrice ``word_index`` (B, L) et le
nombre maximal de mots ``max_w`` sont identiques au bit pres.

Candidat seulement : aucune mesure de temps n'est annoncee tant que la machine
n'est pas libre.  Preuve d'identite : tests/test_mots_bits.py.
"""
from __future__ import annotations

import re
import sys

import torch

_WORD_RE = re.compile(r"[a-z]+")
_TOK_CACHE: dict[int, tuple[object, list[int]]] = {}


def _tokens_et_longueurs(tok):
    tokens = getattr(tok, "tokens", None)
    if tokens is None and hasattr(tok, "bpe"):
        tokens = getattr(tok.bpe, "tokens", None)
    if not isinstance(tokens, (list, tuple)):
        return None, None
    cle = id(tokens)
    entree = _TOK_CACHE.get(cle)
    if entree is not None and entree[0] is tokens:
        return tokens, entree[1]
    longueurs = [len(t) for t in tokens]
    _TOK_CACHE[cle] = (tokens, longueurs)
    return tokens, longueurs


def word_index_batch_fast(x: torch.Tensor, tok) -> tuple[torch.Tensor, int]:
    """Reproduit exactement sgjepa_data.word_index_batch (memes valeurs)."""
    tokens, token_lens = _tokens_et_longueurs(tok)
    if tokens is None:
        from sgjepa_data import word_index_batch as original
        return original(x, tok)
    b, length = x.shape
    rows = []
    max_w = 0
    for bi in range(b):
        ids = x[bi].tolist()
        chaines = [tokens[int(v)] for v in ids]
        text = "".join(chaines)
        lens = [token_lens[int(v)] for v in ids]
        if sum(lens) != len(text):
            # Meme repli exact que decode_with_token_spans.
            _, lens2 = tok.encode_with_lengths(text)
            lens = list(lens2)
        n_spans = len(lens)
        starts = [0] * n_spans
        ends = [0] * n_spans
        pos = 0
        for i, ln in enumerate(lens):
            starts[i] = pos
            pos += ln
            ends[i] = pos
        wi = [-1] * length
        ti = 0
        wid = 0
        for m in _WORD_RE.finditer(text):
            ws = m.start()
            we = m.end()
            while ti < n_spans and ends[ti] <= ws:
                ti += 1
            j = ti
            first = -1
            last = -1
            while j < n_spans and starts[j] < we:
                if ends[j] > ws:
                    if first < 0:
                        first = j
                    last = j + 1
                j += 1
            if first >= 0:
                for q in range(first, min(last, length)):
                    wi[q] = wid
                wid += 1
        rows.append(wi)
        if wid > max_w:
            max_w = wid
    max_w = max(max_w, 1)
    out = torch.full((b, length), -1, dtype=torch.long)
    for bi, wi in enumerate(rows):
        out[bi] = torch.tensor(wi, dtype=torch.long)
    return out, max_w


def activer_mots():
    """Remplace word_index_batch dans sgjepa_data et les modules qui l'ont importe."""
    import sgjepa_data as sd

    original = sd.word_index_batch
    fast = word_index_batch_fast
    cibles = []
    for nom in ("sgjepa_data", "phase1_train", "systeme_model", "__main__"):
        mod = sys.modules.get(nom)
        if mod is None:
            continue
        if getattr(mod, "word_index_batch", None) is original:
            setattr(mod, "word_index_batch", fast)
            cibles.append((mod, original))

    def restaurer():
        for mod, fn in reversed(cibles):
            setattr(mod, "word_index_batch", fn)

    return restaurer
