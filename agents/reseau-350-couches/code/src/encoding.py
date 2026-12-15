"""Character identifiers, word sequences, and dimension-350 representations.

Spec section 2: each character gets one unique numeric identifier, each word becomes an
ordered sequence of those identifiers, and every sequence becomes an internal
representation of dimension 350, constant across the 350 layers.
The encoder is fixed and deterministic: it is an information-preserving projection of the
character bag and of the position-modulated character bag into 350 dimensions. It is not
trained, so no gradient leaks between the 350 independent layer environments.
"""
import numpy as np

from . import config as C

_FOLD_PAIRS = {
    "à": "a", "â": "a", "ä": "a", "á": "a", "ã": "a", "å": "a",
    "é": "e", "è": "e", "ê": "e", "ë": "e",
    "í": "i", "ì": "i", "î": "i", "ï": "i",
    "ó": "o", "ò": "o", "ô": "o", "ö": "o", "õ": "o",
    "ú": "u", "ù": "u", "û": "u", "ü": "u",
    "ç": "c", "ñ": "n", "ÿ": "y", "œ": "oe", "æ": "ae",
}
_FOLD = str.maketrans(_FOLD_PAIRS)


def normalize(text: str) -> str:
    """Lowercase, fold accents, keep only known characters (others become <unk>)."""
    return text.lower().translate(_FOLD)


def char_ids(text: str) -> np.ndarray:
    return np.fromiter((CHAR_GET.get(ch, C.UNK_ID) for ch in text), dtype=np.int16,
                       count=len(text))


CHAR_GET = {c: i for i, c in enumerate(C.CHARS)}


def word_ids(word: str) -> np.ndarray:
    """One word -> the ordered sequence of its character identifiers."""
    return char_ids(normalize(word))


class RepEncoder:
    """Fixed projection: sequence of char ids -> vector of dimension 350."""

    def __init__(self, dim: int = C.DIM_INTERNAL, seed: int = C.SEED):
        rng = np.random.default_rng(seed)
        e = rng.standard_normal((C.N_CHARS, dim), dtype=np.float32)
        e /= np.linalg.norm(e, axis=1, keepdims=True)
        self.dim = dim
        self.e = e
        k = np.arange(dim, dtype=np.float32)
        self.freq = (2.0 ** (k / dim * 8.0 - 8.0)).astype(np.float32)
        # position-modulation table for up to 96 tokens
        self._cos = np.cos(np.outer(np.arange(1, 97, dtype=np.float32), self.freq)).astype(np.float32)

    def encode_matrix(self, ids: np.ndarray, chunk: int = 512) -> np.ndarray:
        """ids: (M, L) int -> (M, 350) float32. Unused slots hold <unk>; L is the real length."""
        ids = ids.astype(np.int64)
        m, l = ids.shape
        cos = self._cos[:l]                              # (L, 350)
        out = np.empty((m, self.dim), dtype=np.float32)
        for start in range(0, m, chunk):
            stop = min(m, start + chunk)
            e = self.e[ids[start:stop]]                  # (c, L, 350)
            base = e.sum(axis=1)                         # character bag
            pos = (e * cos[None, :, :]).sum(axis=1)      # position-modulated bag
            x = (base + 0.5 * pos) / np.sqrt(np.float32(l))
            x[:, 0] += np.log1p(np.float32(l)) / 8.0     # explicit length channel
            out[start:stop] = x
        return out

    def encode_one(self, ids: np.ndarray) -> np.ndarray:
        return self.encode_matrix(ids[None, :])[0]


def decode_ids(ids) -> str:
    inv = {i: c for i, c in enumerate(C.CHARS)}
    return "".join(inv.get(int(i), "<unk>") for i in ids)
