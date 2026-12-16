"""Tokenizers for the E8 language experiment.

Three views of the same cleaned text:

* bytes  — the existing 33-symbol alphabet, one symbol per character;
* BPE    — 4 000 subwords learned on the training split only;
* words  — the 8 000 most frequent words plus an unknown token and one token
  per separator.

The BPE learner is a deterministic word-level byte-pair encoder.  It does not
use an external tokenizer library, so the merge list can be inspected and the
whole experiment stays offline.  Encoding is reversible for BPE.  The word
view maps unknown words to ``<unk>``; its character lengths are still exact,
which is what the bits-per-character measure needs.
"""

from __future__ import annotations

import json
import math
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import torch

from pulse.corpus import ALPHABET

__all__ = [
    "BPETokenizer",
    "BPECharFallback",
    "WordTokenizer",
    "TokenizedCorpus",
    "token_batch",
    "token_val_windows",
    "encode_lengths",
]

# A chunk is a word with its leading space when there is one, a punctuation
# mark, a newline, or a lone space.  Keeping the leading space in the chunk is
# what makes detokenisation exact without a separate space token.
_CHUNK_RE = re.compile(r" ?[a-z]+|[.,!?']|\n| ")
_WORD_RE = re.compile(r"[a-z]+")
_PIECE_RE = re.compile(r"[a-z]+|[^a-z]")

WORD_SPECIALS = ("<unk>", "<space>", "<nl>", "<dot>", "<comma>", "<excl>", "<quest>", "<apos>")
WORD_SPECIAL_TEXT = {"<unk>": "?", "<space>": " ", "<nl>": "\n", "<dot>": ".",
                     "<comma>": ",", "<excl>": "!", "<quest>": "?", "<apos>": "'"}
WORD_CHAR_IDS = {" ": 1, "\n": 2, ".": 3, ",": 4, "!": 5, "?": 6, "'": 7}


class BPETokenizer:
    """Deterministic BPE over the 33-character cleaned alphabet."""

    def __init__(self, vocab_size: int = 4000):
        if vocab_size < len(ALPHABET) + 1:
            raise ValueError(f"vocab_size must be >= {len(ALPHABET) + 1}")
        self.vocab_size = int(vocab_size)
        self.tokens: list[str] = list(ALPHABET)
        self.merges: list[tuple[int, int, int]] = []
        self.ranks: dict[tuple[int, int], int] = {}
        self._cache: dict[str, tuple[int, ...]] = {}
        self._base = {c: i for i, c in enumerate(ALPHABET)}

    # -- training ----------------------------------------------------------
    def fit(self, text: str, *, verbose: bool = False) -> "BPETokenizer":
        if not text:
            raise ValueError("cannot fit BPE on an empty text")
        unknown = sorted(set(text) - set(ALPHABET))
        if unknown:
            raise ValueError(f"text contains symbols outside the alphabet: {unknown!r}")
        started = time.time()
        counts = Counter(_CHUNK_RE.findall(text))
        if not counts:
            raise ValueError("no chunk found")
        chunks = list(counts)
        freqs = [counts[c] for c in chunks]
        words = [[self._base[c] for c in chunk] for chunk in chunks]
        pair_counts: Counter[tuple[int, int]] = Counter()
        pair_words: dict[tuple[int, int], set[int]] = defaultdict(set)
        for idx, word in enumerate(words):
            freq = freqs[idx]
            local: Counter[tuple[int, int]] = Counter(zip(word, word[1:]))
            for pair, mult in local.items():
                pair_counts[pair] += mult * freq
                pair_words[pair].add(idx)

        n_merges = self.vocab_size - len(ALPHABET)
        for merge_i in range(n_merges):
            if not pair_counts:
                raise ValueError(
                    f"corpus exhausted after {merge_i} merges; cannot reach {self.vocab_size} tokens"
                )
            pair, count = max(
                pair_counts.items(),
                key=lambda kv: (kv[1], -kv[0][0], -kv[0][1]),
            )
            if count <= 0:
                raise ValueError("internal error: non-positive pair count")
            a, b = pair
            new_id = len(self.tokens)
            self.tokens.append(self.tokens[a] + self.tokens[b])
            self.merges.append((a, b, new_id))
            affected = list(pair_words.get(pair, ()))
            for idx in affected:
                word = words[idx]
                freq = freqs[idx]
                old_local: Counter[tuple[int, int]] = Counter(zip(word, word[1:]))
                for old_pair, mult in old_local.items():
                    pair_counts[old_pair] -= mult * freq
                    if pair_counts[old_pair] <= 0:
                        del pair_counts[old_pair]
                    owners = pair_words.get(old_pair)
                    if owners is not None:
                        owners.discard(idx)
                        if not owners:
                            pair_words.pop(old_pair, None)
                merged: list[int] = []
                i = 0
                while i < len(word):
                    if i + 1 < len(word) and word[i] == a and word[i + 1] == b:
                        merged.append(new_id)
                        i += 2
                    else:
                        merged.append(word[i])
                        i += 1
                words[idx] = merged
                new_local: Counter[tuple[int, int]] = Counter(zip(merged, merged[1:]))
                for new_pair, mult in new_local.items():
                    pair_counts[new_pair] += mult * freq
                    pair_words[new_pair].add(idx)
            pair_words.pop(pair, None)
            if verbose and (merge_i + 1) % 250 == 0:
                print(
                    f"  bpe merge {merge_i + 1}/{n_merges}: "
                    f"{self.tokens[-1]!r} count={count} words={len(affected)} "
                    f"{time.time() - started:.1f}s",
                    flush=True,
                )
        if len(self.tokens) != self.vocab_size:
            raise RuntimeError(f"BPE vocabulary is {len(self.tokens)}, expected {self.vocab_size}")
        self.ranks = {(a, b): i for i, (a, b, _) in enumerate(self.merges)}
        self._cache.clear()
        return self

    # -- encoding ----------------------------------------------------------
    def _encode_chunk(self, chunk: str) -> tuple[int, ...]:
        cached = self._cache.get(chunk)
        if cached is not None:
            return cached
        ids = [self._base[c] for c in chunk]
        while len(ids) > 1:
            best_rank = None
            best_pos = -1
            for i in range(len(ids) - 1):
                rank = self.ranks.get((ids[i], ids[i + 1]))
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pos = i
            if best_rank is None:
                break
            # Merge all occurrences of the chosen pair, left to right.
            a, b = self.merges[best_rank][0], self.merges[best_rank][1]
            out: list[int] = []
            i = 0
            while i < len(ids):
                if i + 1 < len(ids) and ids[i] == a and ids[i + 1] == b:
                    out.append(self.merges[best_rank][2])
                    i += 2
                else:
                    out.append(ids[i])
                    i += 1
            ids = out
        result = tuple(ids)
        self._cache[chunk] = result
        return result

    def encode_with_lengths(self, text: str) -> tuple[list[int], list[int]]:
        unknown = sorted(set(text) - set(ALPHABET))
        if unknown:
            raise ValueError(f"text contains symbols outside the alphabet: {unknown!r}")
        ids: list[int] = []
        lens: list[int] = []
        for chunk in _CHUNK_RE.findall(text):
            pieces = self._encode_chunk(chunk)
            ids.extend(pieces)
            lens.extend(len(self.tokens[p]) for p in pieces)
        if sum(lens) != len(text):
            raise RuntimeError(f"BPE length mismatch: {sum(lens)} != {len(text)}")
        return ids, lens

    def encode(self, text: str) -> list[int]:
        return self.encode_with_lengths(text)[0]

    def char_id(self, char: str) -> int:
        """Public base-vocabulary id, used by the explicit character fallback."""
        if char not in self._base:
            raise ValueError(f"character outside the BPE alphabet: {char!r}")
        return self._base[char]

    def encode_chars(self, text: str) -> tuple[list[int], list[int]]:
        """Encode every character as one base token, with exact lengths."""
        ids = [self.char_id(char) for char in text]
        return ids, [1] * len(ids)

    def decode(self, ids: Iterable[int] | torch.Tensor) -> str:
        if isinstance(ids, torch.Tensor):
            values = ids.reshape(-1).tolist()
        else:
            values = list(ids)
        return "".join(self.tokens[int(i)] for i in values)

    def char_lengths(self, ids: Sequence[int] | torch.Tensor) -> list[int]:
        if isinstance(ids, torch.Tensor):
            values = ids.reshape(-1).tolist()
        else:
            values = list(ids)
        return [len(self.tokens[int(i)]) for i in values]

    # -- persistence -------------------------------------------------------
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {"kind": "bpe", "vocab_size": self.vocab_size, "tokens": self.tokens,
                 "merges": self.merges},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("kind") != "bpe":
            raise ValueError(f"not a BPE file: {path}")
        tok = cls(int(data["vocab_size"]))
        tok.tokens = list(data["tokens"])
        if len(tok.tokens) != tok.vocab_size:
            raise ValueError("BPE file has the wrong number of tokens")
        tok.merges = [tuple(int(v) for v in row) for row in data.get("merges", [])]
        if len(tok.merges) != tok.vocab_size - len(ALPHABET):
            raise ValueError("BPE file has the wrong number of merges")
        tok.ranks = {(a, b): i for i, (a, b, _) in enumerate(tok.merges)}
        return tok


class BPECharFallback:
    """BPE for known words, explicit character tokens for unknown words.

    ``known_words`` is the set of words seen in the training split.  A word
    outside that set is encoded one character at a time, never with ``<unk>``.
    The BPE base vocabulary is the 33-character alphabet, so this is exact and
    reversible.  The class keeps the BPE vocabulary and model size unchanged.
    """

    def __init__(self, bpe: BPETokenizer, known_words: Iterable[str]):
        self.bpe = bpe
        self.known_words = frozenset(known_words)
        self.vocab_size = bpe.vocab_size
        self.tokens = bpe.tokens

    def encode_with_lengths(self, text: str) -> tuple[list[int], list[int]]:
        unknown = sorted(set(text) - set(ALPHABET))
        if unknown:
            raise ValueError(f"text contains symbols outside the alphabet: {unknown!r}")
        ids: list[int] = []
        lens: list[int] = []
        for chunk in _CHUNK_RE.findall(text):
            word = chunk.lstrip(" ")
            if word and _WORD_RE.fullmatch(word) and word not in self.known_words:
                prefix = " " if chunk.startswith(" ") else ""
                char_ids, char_lens = self.bpe.encode_chars(prefix + word)
                ids.extend(char_ids)
                lens.extend(char_lens)
            else:
                pieces = self.bpe._encode_chunk(chunk)
                ids.extend(pieces)
                lens.extend(len(self.bpe.tokens[p]) for p in pieces)
        if sum(lens) != len(text):
            raise RuntimeError(f"fallback length mismatch: {sum(lens)} != {len(text)}")
        return ids, lens

    def encode(self, text: str) -> list[int]:
        return self.encode_with_lengths(text)[0]

    def decode(self, ids: Iterable[int] | torch.Tensor) -> str:
        return self.bpe.decode(ids)

    def char_lengths(self, ids: Sequence[int] | torch.Tensor) -> list[int]:
        return self.bpe.char_lengths(ids)

    def oov_stats(self, text: str) -> dict:
        """Count words and characters that take the explicit character path."""
        words = 0
        oov_words = 0
        oov_chars = 0
        for chunk in _CHUNK_RE.findall(text):
            word = chunk.lstrip(" ")
            if not word or not _WORD_RE.fullmatch(word):
                continue
            words += 1
            if word not in self.known_words:
                oov_words += 1
                oov_chars += len(word)
        return {
            "words": words,
            "oov_words": oov_words,
            "oov_chars": oov_chars,
            "oov_word_rate": oov_words / words if words else 0.0,
        }

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {"kind": "bpe_oov", "vocab_size": self.vocab_size,
                 "known_words": sorted(self.known_words)},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path, bpe: BPETokenizer) -> "BPECharFallback":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("kind") != "bpe_oov":
            raise ValueError(f"not a BPE+fallback file: {path}")
        if int(data["vocab_size"]) != bpe.vocab_size:
            raise ValueError("BPE+fallback vocabulary does not match the BPE file")
        return cls(bpe, data["known_words"])


class WordTokenizer:
    """Word vocabulary with exact separators and an unknown token."""

    def __init__(self, vocab_size: int = 8000):
        if vocab_size <= len(WORD_SPECIALS):
            raise ValueError("vocab_size is too small for the special tokens")
        self.vocab_size = int(vocab_size)
        self.tokens: list[str] = list(WORD_SPECIALS)
        self.stoi: dict[str, int] = {}
        self._word_cache: dict[str, int] = {}

    def fit(self, text: str, *, verbose: bool = False) -> "WordTokenizer":
        counts = Counter(_WORD_RE.findall(text))
        slots = self.vocab_size - len(WORD_SPECIALS)
        for word, _ in counts.most_common(slots):
            self.stoi[word] = len(self.tokens)
            self.tokens.append(word)
        if len(self.tokens) != self.vocab_size:
            raise RuntimeError(f"word vocabulary is {len(self.tokens)}, expected {self.vocab_size}")
        if verbose:
            print(f"  word vocab: {len(self.stoi)} known words, {len(self.tokens)} tokens", flush=True)
        return self

    def encode_with_lengths(self, text: str) -> tuple[list[int], list[int]]:
        ids: list[int] = []
        lens: list[int] = []
        for match in _PIECE_RE.finditer(text):
            piece = match.group(0)
            if _WORD_RE.fullmatch(piece):
                idx = self.stoi.get(piece)
                ids.append(0 if idx is None else idx)
                lens.append(len(piece))
            else:
                if piece not in WORD_CHAR_IDS:
                    raise ValueError(f"word tokenizer cannot represent {piece!r}")
                ids.append(WORD_CHAR_IDS[piece])
                lens.append(1)
        return ids, lens

    def encode(self, text: str) -> list[int]:
        return self.encode_with_lengths(text)[0]

    def decode(self, ids: Iterable[int] | torch.Tensor) -> str:
        if isinstance(ids, torch.Tensor):
            values = ids.reshape(-1).tolist()
        else:
            values = list(ids)
        out: list[str] = []
        for value in values:
            idx = int(value)
            if idx < len(WORD_SPECIALS):
                out.append(WORD_SPECIAL_TEXT[self.tokens[idx]])
            else:
                out.append(self.tokens[idx])
        return "".join(out)

    def char_lengths(self, ids: Sequence[int] | torch.Tensor) -> list[int]:
        # Unknown words have variable length and are not recoverable from ids.
        # Callers that need exact lengths must use ``encode_with_lengths``.
        if isinstance(ids, torch.Tensor):
            values = ids.reshape(-1).tolist()
        else:
            values = list(ids)
        return [1 if int(i) < len(WORD_SPECIALS) else len(self.tokens[int(i)]) for i in values]

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {"kind": "word", "vocab_size": self.vocab_size, "tokens": self.tokens},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "WordTokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("kind") != "word":
            raise ValueError(f"not a word file: {path}")
        tok = cls(int(data["vocab_size"]))
        tok.tokens = list(data["tokens"])
        if len(tok.tokens) != tok.vocab_size:
            raise ValueError("word file has the wrong number of tokens")
        tok.stoi = {w: i for i, w in enumerate(tok.tokens) if i >= len(WORD_SPECIALS)}
        return tok


def encode_lengths(tokenizer: BPETokenizer | WordTokenizer, text: str) -> tuple[list[int], list[int]]:
    return tokenizer.encode_with_lengths(text)


@dataclass
class TokenizedCorpus:
    """Token ids and per-token character lengths for one tokenizer."""

    name: str
    train_ids: torch.Tensor
    val_ids: torch.Tensor
    train_lens: torch.Tensor
    val_lens: torch.Tensor
    vocab_size: int

    def __post_init__(self) -> None:
        for name in ("train_ids", "val_ids", "train_lens", "val_lens"):
            value = getattr(self, name)
            if not isinstance(value, torch.Tensor):
                setattr(self, name, torch.tensor(value, dtype=torch.long))
        if self.train_ids.numel() != self.train_lens.numel():
            raise ValueError("train ids and lengths differ")
        if self.val_ids.numel() != self.val_lens.numel():
            raise ValueError("val ids and lengths differ")

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "name": self.name,
                "train_ids": self.train_ids,
                "val_ids": self.val_ids,
                "train_lens": self.train_lens,
                "val_lens": self.val_lens,
                "vocab_size": self.vocab_size,
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path) -> "TokenizedCorpus":
        data = torch.load(Path(path), map_location="cpu", weights_only=False)
        return cls(**data)


def token_batch(
    data: TokenizedCorpus,
    batch_size: int,
    seq_len: int,
    step: int,
    *,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """One deterministic batch of token targets and their character lengths."""
    if batch_size < 1 or seq_len < 1:
        raise ValueError("batch_size and seq_len must be positive")
    values = data.train_ids
    lens = data.train_lens
    n = values.numel()
    if n < seq_len + 1:
        raise ValueError(f"data too short: {n} tokens for seq_len={seq_len}")
    generator = torch.Generator(device="cpu").manual_seed(
        (int(seed) * 1_000_003 + int(step)) % (2**63 - 1)
    )
    offsets = torch.randint(0, n - seq_len, (batch_size,), generator=generator)
    rows = [values[o : o + seq_len + 1] for o in offsets.tolist()]
    rows_l = [lens[o + 1 : o + seq_len + 1] for o in offsets.tolist()]
    stacked = torch.stack(rows, dim=0)
    return stacked[:, :-1].contiguous(), stacked[:, 1:].contiguous(), torch.stack(rows_l, dim=0)


def token_val_windows(
    data: TokenizedCorpus,
    seq_len: int,
    *,
    max_batches: int = 32,
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Fixed validation windows, with the character length of each target."""
    if seq_len < 1:
        raise ValueError("seq_len must be positive")
    ids = data.val_ids
    lens = data.val_lens
    n_windows = ids.numel() // (seq_len + 1)
    if n_windows < 1:
        raise ValueError(f"validation data too short: {ids.numel()} tokens")
    count = min(int(max_batches), n_windows)
    starts = [int(i * n_windows / count) * (seq_len + 1) for i in range(count)]
    out = []
    for start in starts:
        x = ids[start : start + seq_len]
        y = ids[start + 1 : start + seq_len + 1]
        yl = lens[start + 1 : start + seq_len + 1]
        out.append((x.unsqueeze(0).contiguous(), y.unsqueeze(0).contiguous(), yl.unsqueeze(0)))
    return out
