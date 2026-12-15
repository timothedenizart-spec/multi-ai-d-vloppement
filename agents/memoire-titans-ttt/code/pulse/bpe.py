"""BPE minimal (niveau mot) en Python pur, sans dépendance externe.

Le corpus est découpé en mots + ponctuation. Chaque mot est une suite de caractères
terminée par ``</w>``. On applique ``n_merges`` fusions de paires sur les mots uniques
pondérés par leur fréquence, puis on encode avec la liste ordonnée des fusions.
"""
from __future__ import annotations

import collections
import json
import re
from typing import Dict, List, Tuple

PAT = re.compile(r"\w+|[^\w\s]", re.UNICODE)
END = "</w>"
UNK = "<unk>"
BOS = "<bos>"


def _words(text: str) -> List[str]:
    return PAT.findall(text.lower())


class BPE:
    def __init__(self, merges: List[Tuple[str, str]] | None = None):
        self.merges: List[Tuple[str, str]] = [tuple(m) for m in (merges or [])]
        self._rank: Dict[Tuple[str, str], int] = {p: i for i, p in enumerate(self.merges)}
        self.vocab: List[str] = []

    # ---------------------------------------------------------------- train
    def train(self, text: str, n_merges: int = 300) -> "BPE":
        counts = collections.Counter(_words(text))
        corpus: Dict[Tuple[str, ...], int] = {
            tuple(w) + (END,): c for w, c in counts.items()
        }
        chars = sorted({ch for w in corpus for ch in w} | {" "})
        merges: List[Tuple[str, str]] = []
        for _ in range(n_merges):
            pairs = collections.Counter()
            for w, c in corpus.items():
                for i in range(len(w) - 1):
                    pairs[(w[i], w[i + 1])] += c
            if not pairs:
                break
            best, freq = pairs.most_common(1)[0]
            if freq < 2:
                break
            merges.append(best)
            corpus = {self._apply(w, best): c for w, c in corpus.items()}
        self.merges = merges
        self._rank = {p: i for i, p in enumerate(merges)}
        self.vocab = [UNK, BOS] + chars + ["".join(m) for m in merges]
        return self

    @staticmethod
    def _apply(word: Tuple[str, ...], pair: Tuple[str, str]) -> Tuple[str, ...]:
        out: List[str] = []
        i = 0
        while i < len(word):
            if i < len(word) - 1 and (word[i], word[i + 1]) == pair:
                out.append(word[i] + word[i + 1])
                i += 2
            else:
                out.append(word[i])
                i += 1
        return tuple(out)

    # ---------------------------------------------------------------- encode
    def tokens_of_word(self, w: str) -> List[str]:
        word = tuple(w) + (END,)
        while len(word) > 1:
            pairs = [(self._rank[(word[i], word[i + 1])], i)
                     for i in range(len(word) - 1)
                     if (word[i], word[i + 1]) in self._rank]
            if not pairs:
                break
            _, i = min(pairs)
            a, b = word[i], word[i + 1]
            word = word[:i] + (a + b,) + word[i + 2:]
        return list(word)

    def encode(self, text: str, spaces: str = " ") -> List[int]:
        """Les espaces sont encodés comme un token ``" "`` explicite (1 par espace
        entre deux mots) : le modèle voit la frontière de mot, et le nombre de
        caractères par token reste calculable exactement (voir ``char_spans``)."""
        idx = getattr(self, "_idx", None)
        if idx is None or len(idx) != len(self.vocab):
            idx = self._idx = {t: i for i, t in enumerate(self.vocab)}
        out: List[int] = []
        for k, w in enumerate(_words(text)):
            if k:
                out.append(idx[" "])
            out.extend(idx.get(t, 0) for t in self.tokens_of_word(w))
        return out

    # ---------------------------------------------------------------- io
    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"merges": self.merges, "vocab": self.vocab}, f, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "BPE":
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        b = cls(d["merges"])
        b.vocab = d["vocab"]
        return b
