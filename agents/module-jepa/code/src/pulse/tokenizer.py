"""Byte-level BPE tokenizer (pure Python, no external dependency).

Pre-tokenization keeps whitespace as its own token so that word boundaries are
recoverable, which the linear probe needs.
"""

import json
import re
from collections import Counter

# word | single punctuation | whitespace run
_PRETOK = re.compile(r"\w+|[^\w\s]|\s+")
_WORD = re.compile(r"\w+\Z")


def pretokenize(text):
    return _PRETOK.findall(text)


def is_word(piece):
    return bool(_WORD.match(piece))


class BPETokenizer:
    def __init__(self, merges):
        self.merges = [tuple(m) for m in merges]
        self.ranks = {m: i for i, m in enumerate(self.merges)}
        self.vocab_size = 256 + len(self.merges)
        self._cache = {}
        self._bytes = {}

    # ---------------- training ----------------
    @classmethod
    def train(cls, text, vocab_size=512, min_pair_freq=2):
        counts = Counter(pretokenize(text))
        splits = {w: list(w.encode("utf-8")) for w in counts}
        merges = []
        while 256 + len(merges) < vocab_size:
            pairs = Counter()
            for w, c in counts.items():
                s = splits[w]
                for i in range(len(s) - 1):
                    pairs[(s[i], s[i + 1])] += c
            if not pairs:
                break
            (a, b), freq = max(
                pairs.items(), key=lambda kv: (kv[1], -kv[0][0], -kv[0][1])
            )
            if freq < min_pair_freq:
                break
            new_id = 256 + len(merges)
            merges.append((a, b))
            for w in splits:
                s = splits[w]
                out, i = [], 0
                while i < len(s):
                    if i < len(s) - 1 and s[i] == a and s[i + 1] == b:
                        out.append(new_id)
                        i += 2
                    else:
                        out.append(s[i])
                        i += 1
                splits[w] = out
        return cls(merges)

    # ---------------- encoding ----------------
    def _encode_pretoken(self, piece):
        ids = list(piece.encode("utf-8"))
        while len(ids) > 1:
            best_i, best_r = None, None
            for i in range(len(ids) - 1):
                r = self.ranks.get((ids[i], ids[i + 1]))
                if r is not None and (best_r is None or r < best_r):
                    best_i, best_r = i, r
            if best_i is None:
                break
            ids[best_i : best_i + 2] = [256 + best_r]
        return ids

    def encode_pretoken(self, piece):
        out = self._cache.get(piece)
        if out is None:
            out = self._encode_pretoken(piece)
            self._cache[piece] = out
        return out

    def encode(self, text):
        out = []
        for piece in pretokenize(text):
            out.extend(self.encode_pretoken(piece))
        return out

    def encode_with_words(self, text):
        """Return (ids, word) where word is the lowercased word or None."""
        ids, words = [], []
        for piece in pretokenize(text):
            w = piece.lower() if is_word(piece) else None
            sub = self.encode_pretoken(piece)
            ids.extend(sub)
            words.extend([w] * len(sub))
        return ids, words

    # ---------------- decoding ----------------
    def _token_bytes(self, tid):
        got = self._bytes.get(tid)
        if got is not None:
            return got
        if tid < 256:
            got = bytes([tid])
        else:
            a, b = self.merges[tid - 256]
            got = self._token_bytes(a) + self._token_bytes(b)
        self._bytes[tid] = got
        return got

    def decode(self, ids):
        return b"".join(self._token_bytes(int(i)) for i in ids).decode(
            "utf-8", errors="replace"
        )

    # ---------------- io ----------------
    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"merges": self.merges, "vocab_size": self.vocab_size}, f)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            obj = json.load(f)
        return cls(obj["merges"])
