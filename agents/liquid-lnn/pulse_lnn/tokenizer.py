"""BPE minimal (byte-pair encoding) en Python pur.

Vocabulaire : octets 0..255 + `n_merges` fusions apprises sur des « mots » découpés
par regex (comme GPT-2 : espaces et ponctuation séparés). Déterministe pour une
graine et un corpus donnés.
"""

from __future__ import annotations

import json
import re
from collections import Counter

_PAT = re.compile(r"\s?[^\s]+")


class BPETokenizer:
    def __init__(self, n_merges: int = 256):
        self.n_merges = n_merges
        self.merges: list[tuple[int, int]] = []
        self.ranks: dict[tuple[int, int], int] = {}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        self._cache: dict[bytes, list[int]] = {}

    # ---------------------------------------------------------------- apprentissage
    def train(self, text: str, verbose: bool = False) -> None:
        """BPE incrémental : après une fusion, seuls les mots contenant la paire sont
        recomptés (indispensable sur un corpus naturel de plusieurs millions de
        caractères)."""
        words = Counter(_PAT.findall(text))
        word_ids = {w: list(w.encode("utf-8")) for w in words}
        freq = {w: words[w] for w in words}
        pairs: Counter = Counter()
        where: dict[tuple[int, int], set[str]] = {}
        for w, ids in word_ids.items():
            f = freq[w]
            for p in zip(ids, ids[1:]):
                pairs[p] += f
                where.setdefault(p, set()).add(w)
        for step in range(self.n_merges):
            if not pairs:
                break
            best = max(pairs.items(), key=lambda kv: (kv[1], kv[0]))[0]
            self.merges.append(best)
            self.ranks[best] = len(self.merges) - 1
            new_id = 256 + len(self.merges) - 1
            self.vocab[new_id] = self.vocab[best[0]] + self.vocab[best[1]]
            a, b = best
            touched = list(where.get(best, ()))
            for w in touched:
                ids = word_ids[w]
                # retirer les comptes de l'ancien découpage
                f = freq[w]
                for p in zip(ids, ids[1:]):
                    pairs[p] -= f
                    if pairs[p] <= 0:
                        del pairs[p]
                    s = where.get(p)
                    if s is not None:
                        s.discard(w)
                out, i = [], 0
                while i < len(ids):
                    if i < len(ids) - 1 and ids[i] == a and ids[i + 1] == b:
                        out.append(new_id)
                        i += 2
                    else:
                        out.append(ids[i])
                        i += 1
                word_ids[w] = out
                for p in zip(out, out[1:]):
                    pairs[p] += f
                    where.setdefault(p, set()).add(w)
            if verbose and (step + 1) % 64 == 0:
                print(f"  bpe merge {step + 1}/{self.n_merges}", flush=True)
        self._cache.clear()

    # ---------------------------------------------------------------- encodage
    def _encode_word(self, word: str) -> list[int]:
        ids = list(word.encode("utf-8"))
        if len(ids) == 1:
            return ids
        while True:
            best = None
            for i in range(len(ids) - 1):
                r = self.ranks.get((ids[i], ids[i + 1]))
                if r is not None and (best is None or r < best[0]):
                    best = (r, i)
            if best is None:
                return ids
            _, i = best
            a, b = ids[i], ids[i + 1]
            ids[i : i + 2] = [256 + best[0]]
            del a, b

    def _cached(self, word: str) -> list[int]:
        wb = word.encode("utf-8")
        got = self._cache.get(wb)
        if got is None:
            got = self._encode_word(word)
            self._cache[wb] = got
        return got

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        for w in _PAT.findall(text):
            out.extend(self._cached(w))
        return out

    def decode(self, ids: list[int]) -> str:
        bs = b"".join(self.vocab.get(int(i), b"?") for i in ids)
        return bs.decode("utf-8", errors="replace")

    @property
    def vocab_size(self) -> int:
        return 256 + len(self.merges)

    # ---------------------------------------------------------------- I/O
    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"n_merges": self.n_merges,
                       "merges": [list(m) for m in self.merges]}, f)

    @classmethod
    def load(cls, path: str) -> "BPETokenizer":
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        tok = cls(d["n_merges"])
        for m in d["merges"]:
            tok.merges.append((m[0], m[1]))
            tok.ranks[(m[0], m[1])] = len(tok.merges) - 1
            tok.vocab[256 + len(tok.merges) - 1] = tok.vocab[m[0]] + tok.vocab[m[1]]
        return tok
