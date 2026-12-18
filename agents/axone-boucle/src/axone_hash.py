"""Port Python exact des fonctions déterministes d'AXONE (src/lib/model.ts).

- hashString : FNV-1a 32 bits + mélange final murmur (mêmes constantes).
- Rng : mulberry32 (état 32 bits).
- tokenEmbedding : vecteur 256-D pseudo-aléatoire par hachage du jeton, normalisé L2.
- stem / encodeSignal / encodeWeighted : utilisés pour les centroïdes et le signal.
Vérifié contre Node 24 sur des valeurs de référence (tests/test_axone_ref.py).
"""
from __future__ import annotations

import math
import re

EMBED_DIM = 256
EXPERT_MICRO_CAPACITY = 1_000_000
MAIN_MICRO_CAPACITY = 4_000_000
SPECIALS = ["<bos>", "<reponse>", "<fin>", "<inconnu>"]

STOPWORDS = set(
    "le la les un une des du de d à au aux en et ou mais donc car ni que qui quoi dont où ce cet cette ces il elle ils elles on nous vous je tu me te se lui leur y est sont suis es sommes êtes être avoir ai as a avons avez ont faire fait pour par avec sans sur sous dans vers chez entre comme plus moins très trop peu aussi alors ainsi peut veux veut voudrais peux doit faut ça cela c n s l j m t qu ne pas jamais toujours déjà encore bien mal même tout tous toute toutes autre autres chaque aucun ma mon mes ta ton tes sa son ses notre nos votre vos si quand comment pourquoi quel quelle quels quelles combien est-ce".split()
)
_MASK32 = 0xFFFFFFFF


def _u32(x: int) -> int:
    return int(x) & _MASK32


def _i32(x: int) -> int:
    x = int(x) & _MASK32
    return x - 0x100000000 if x >= 0x80000000 else x


def imul(a: int, b: int) -> int:
    return _i32(_u32(a) * _u32(b))


def hash_string(s: str, seed: int = 0x811C9DC5) -> int:
    h = _u32(seed)
    for ch in s:
        h = _u32(h ^ (ord(ch) & 0xFFFF))
        h = _u32(imul(h, 0x01000193))
    h = _u32(h ^ (h >> 16))
    h = _u32(imul(h, 0x85EBCA6B))
    h = _u32(h ^ (h >> 13))
    h = _u32(imul(h, 0xC2B2AE35))
    h = _u32(h ^ (h >> 16))
    return h


class Rng:
    """mulberry32, état 32 bits non signé."""

    def __init__(self, state: int):
        self.state = _u32(state)

    def next(self) -> float:
        nxt = _u32(self.state + 0x6D2B79F5)
        t = nxt
        t = imul(t ^ (t >> 15), t | 1)
        # JS: t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
        inner = imul(_u32(t) ^ (_u32(t) >> 7), _u32(t) | 61)
        t = _i32(_u32(t) ^ _u32(_i32(t) + inner))
        value = (_u32(_u32(t) ^ (_u32(t) >> 14))) / 4294967296.0
        self.state = nxt
        return value

    def int(self, maxv: int) -> int:
        return int(self.next() * maxv)


_TOKEN_RE = re.compile(
    r"<bos>|<reponse>|<fin>|<inconnu>|[a-zàâäéèêëîïôöùûüçœæÿ]+(?:['-][a-zàâäéèêëîïôöùûüçœæÿ]+)*|\d+(?:[.,]\d+)?|[^\s\w]",
)


def tokenize(text: str) -> list[str]:
    clean = text.lower().replace("’", "'").replace("´", "'").replace("`", "'")
    return _TOKEN_RE.findall(clean)


def is_content_token(tok: str) -> bool:
    return (
        len(tok) > 1
        and tok not in STOPWORDS
        and tok not in SPECIALS
        and re.search(r"[a-zàâäéèêëîïôöùûüç0-9]", tok) is not None
    )


def keywords_of(tokens: list[str], maxv: int = 12) -> list[str]:
    counts: dict[str, list[int]] = {}
    for i, tok in enumerate(tokens):
        if not is_content_token(tok):
            continue
        if tok in counts:
            counts[tok][0] += 1
        else:
            counts[tok] = [1, i]
    ordered = sorted(counts.items(), key=lambda kv: (-kv[1][0], kv[1][1]))
    return [tok for tok, _ in ordered[:maxv]]


_embed_cache: dict[str, list[float]] = {}


def token_embedding(token: str) -> list[float]:
    hit = _embed_cache.get(token)
    if hit is not None:
        return hit
    rng = Rng(hash_string(token))
    vec = [0.0] * EMBED_DIM
    norm = 0.0
    for i in range(EMBED_DIM):
        v = rng.next() + rng.next() - 1.0
        vec[i] = v
        norm += v * v
    norm = math.sqrt(norm) or 1.0
    vec = [v / norm for v in vec]
    if len(_embed_cache) < 60000:
        _embed_cache[token] = vec
    return vec


def stem(token: str) -> str:
    t = re.sub(r"^(?:[ldjmnstc]|qu)'", "", token)
    t = re.sub(r"-(?:moi|toi|lui|nous|vous|les|le|la|y|en)$", "", t)
    if len(t) > 4 and t.endswith("aux"):
        t = t[:-3] + "al"
    elif len(t) > 3 and re.search(r"[sx]$", t) and not t.endswith("ss"):
        t = t[:-1]
    if len(t) > 9 and t.endswith("ification"):
        t = t[:-9]
    elif len(t) > 6 and t.endswith("ifier"):
        t = t[:-5]
    elif len(t) > 8 and t.endswith("issement"):
        t = t[:-8]
    elif len(t) > 8 and t.endswith("ement"):
        t = t[:-5]
    elif len(t) > 7 and t.endswith("ation"):
        t = t[:-5]
    elif len(t) > 6 and re.search(r"(?:er|ez|ent|é|ée)$", t):
        t = re.sub(r"(?:er|ez|ent|é|ée)$", "", t)
    if len(t) > 5 and t.endswith("e"):
        t = t[:-1]
    return t


def normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if not norm:
        return vec
    return [v / norm for v in vec]


def cosine(a: list[float], b: list[float]) -> float:
    return float(sum(x * y for x, y in zip(a, b)))


def encode_signal(tokens: list[str]) -> list[float]:
    vec = [0.0] * EMBED_DIM
    recent = [t for t in tokens if t not in SPECIALS][-96:]
    n = len(recent)

    def add(key: str, weight: float) -> None:
        e = token_embedding(key)
        for i in range(EMBED_DIM):
            vec[i] += e[i] * weight

    for i, tok in enumerate(recent):
        if not re.search(r"[a-zàâäéèêëîïôöùûüç0-9]", tok):
            continue
        recency = 0.65 + 0.35 * (i / max(1, n - 1 or 1))
        add(stem(tok), (0.1 if tok in STOPWORDS else 1.0) * recency)
    for i in range(n - 1):
        if is_content_token(recent[i]) or is_content_token(recent[i + 1]):
            add(f"~{stem(recent[i])} {stem(recent[i + 1])}", 0.4)
    return normalize(vec)


def encode_weighted(parts: list[tuple[list[str], float]]) -> list[float]:
    vec = [0.0] * EMBED_DIM
    for tokens, weight in parts:
        seen: dict[str, int] = {}
        for tok in tokens:
            if not re.search(r"[a-zàâäéèêëîïôöùûüç0-9]", tok) or tok in SPECIALS:
                continue
            seen[tok] = seen.get(tok, 0) + 1
        for tok, count in seen.items():
            e = token_embedding(stem(tok))
            w = weight * (0.08 if tok in STOPWORDS else 1.0) * min(2.0, 0.7 + count * 0.3)
            for i in range(EMBED_DIM):
                vec[i] += e[i] * w
        for i in range(len(tokens) - 1):
            if is_content_token(tokens[i]) and is_content_token(tokens[i + 1]):
                e = token_embedding(f"~{stem(tokens[i])} {stem(tokens[i + 1])}")
                for j in range(EMBED_DIM):
                    vec[j] += e[j] * weight * 0.3
    return normalize(vec)
