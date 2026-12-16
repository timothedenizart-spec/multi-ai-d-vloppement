"""Corpus de français simple, construit à partir de textes du domaine public.

Sources (domaine public, Project Gutenberg) :

* Voltaire, *Candide, ou l'optimisme* (1759), eBook #4650.
* Jules Verne, *Le Tour du monde en quatre-vingts jours* (1872), eBook #800.
* Jules Verne, *Vingt mille lieues sous les mers* (1870), eBook #5097.

Les fichiers bruts sont lus dans ``data/corpus/raw/`` et ne sont **jamais**
téléchargés par ce module : l'expérience est reproductible hors ligne. Le texte
nettoyé, les découpages et les statistiques sont écrits dans ``data/corpus/``.

Nettoyage : en-tête et pied de page Gutenberg retirés, matière avant le premier
chapitre retirée, accents repliés, majuscules abaissées, guillemets et tirets
ramenés à l'alphabet, paragraphes reformés (les retours à la ligne de Gutenberg
ne sont pas des retours de phrase). L'alphabet observé est petit :

    26 lettres + espace + apostrophe + point + virgule + ! + ? + saut de ligne

Soit 33 symboles, tous des octets ASCII. Les lots rendus sont donc de vrais
octets (dtype ``int64`` pour l'embedding, valeurs 0-255), pas des identifiants
d'un tokenizer opaque.

Découpage : chaque livre est coupé à 90 % (au paragraphe le plus proche), puis
les parties entraînement sont mises bout à bout, et les parties validation aussi.
Aucun livre n'est donc absent de la validation.

Usage::

    python -m pulse.corpus --root data/corpus --stats
    python -m pulse.corpus --root data/corpus --dictionary
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import torch

__all__ = [
    "ALPHABET",
    "Corpus",
    "Source",
    "SOURCES",
    "load_manifest",
    "clean_text",
    "stats",
    "split_text",
    "build_corpus",
    "load_corpus",
    "load_dictionary",
    "batch",
    "val_batches",
    "encode",
    "decode",
    "corpus_trigrams",
    "tokenize_words",
]


@dataclass(frozen=True)
class Source:
    """One public-domain book and where it comes from."""

    key: str
    title: str
    author: str
    year: int
    url: str
    filename: str
    licence: str = "domaine public (Project Gutenberg)"


SOURCES: tuple[Source, ...] = (
    Source(
        key="candide",
        title="Candide, ou l'optimisme",
        author="Voltaire",
        year=1759,
        url="https://www.gutenberg.org/ebooks/4650",
        filename="candide.txt",
    ),
    Source(
        key="tour_du_monde",
        title="Le Tour du monde en quatre-vingts jours",
        author="Jules Verne",
        year=1872,
        url="https://www.gutenberg.org/ebooks/800",
        filename="tour_du_monde.txt",
    ),
    Source(
        key="vingt_mille_lieues",
        title="Vingt mille lieues sous les mers",
        author="Jules Verne",
        year=1870,
        url="https://www.gutenberg.org/ebooks/5097",
        filename="vingt_mille_lieues.txt",
    ),
)

# The only bytes that survive cleaning.  Kept as a string for readability.
ALPHABET = "abcdefghijklmnopqrstuvwxyz '.,!?\n"
ALPHABET_BYTES = frozenset(ord(c) for c in ALPHABET)
_NEWLINE = "\n"

_START = re.compile(r"\*\*\* ?START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.I | re.S)
_END = re.compile(r"\*\*\* ?END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.I | re.S)
_CHAPTER_1 = re.compile(r"(?im)^\s*chapitre\s+(?:premier|i(?![ivx])|1er|1)\b")
_ILLUSTRATION = re.compile(r"\[illustration[^\]]*\]", re.I)
_FOOTNOTE = re.compile(r"\[\d{1,3}\]")
_WORD = re.compile(r"[a-z]+")


def _strip_gutenberg(text: str) -> str:
    """Remove the Project Gutenberg header and footer."""
    start = _START.search(text)
    if start:
        text = text[start.end():]
    end = _END.search(text)
    if end:
        text = text[: end.start()]
    return text


def _cut_front_matter(text: str) -> str:
    """Start at the real first chapter: drops tables of contents and prefaces.

    The table of contents also says "chapitre i" (or "chapitre premier").  The
    body heading is the **last** such heading in the first half of the file: the
    table of contents comes first, then the preface, then the body.  If no
    heading is found there, the text is left as is.
    """
    matches = [m for m in _CHAPTER_1.finditer(text) if m.start() < len(text) * 0.5]
    if matches:
        return text[matches[-1].start():]
    return text


def _fold_accents(text: str) -> str:
    text = text.replace("œ", "oe").replace("Œ", "OE")
    text = text.replace("æ", "ae").replace("Æ", "AE")
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def clean_text(raw: str, *, cut_front: bool = True) -> str:
    """Turn one Gutenberg file into the cleaned alphabet.

    The result contains only lowercase ASCII letters, spaces, apostrophes,
    ``. , ! ?`` and newlines between paragraphs.  It is deterministic.
    """
    if not isinstance(raw, str):
        raise TypeError("raw text must be a str")
    text = _strip_gutenberg(raw)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _ILLUSTRATION.sub(" ", text)
    text = _FOOTNOTE.sub("", text)
    text = _fold_accents(text)
    text = text.replace("’", "'").replace("‘", "'")
    text = text.replace("“", '"').replace("”", '"').replace("«", '"').replace("»", '"')
    text = text.replace("–", "-").replace("—", "-").replace("…", "...")
    text = text.replace("_", " ").replace("*", " ")
    if cut_front:
        text = _cut_front_matter(text)
    text = text.lower()

    # Keep only the alphabet; punctuation that the alphabet does not contain
    # becomes a space or a comma, so no information is silently glued together.
    out: list[str] = []
    for char in text:
        if char in "abcdefghijklmnopqrstuvwxyz '.,!?\n":
            out.append(char)
        elif char in ";:":
            out.append(",")
        elif char in "-/|":
            out.append(" ")
        elif char.isdigit():
            out.append(" ")
        else:
            out.append(" ")
    text = "".join(out)

    # Reflow: Gutenberg wraps lines at ~70 characters.  A blank line is a real
    # paragraph break, a single newline is just a wrap.
    paragraphs: list[str] = []
    for block in re.split(r"\n\s*\n+", text):
        block = re.sub(r"\s+", " ", block).strip()
        if not block:
            continue
        block = re.sub(r"\s+([.,!?])", r"\1", block)
        block = re.sub(r"([.,!?])(?=[a-z])", r"\1 ", block)
        block = re.sub(r"\.{2,}", ".", block)
        block = re.sub(r"([!?])\1+", r"\1", block)
        block = re.sub(r"\s+", " ", block).strip()
        if block:
            paragraphs.append(block)
    return _NEWLINE.join(paragraphs)


def stats(text: str) -> dict:
    """Exact size of a text: characters, words, sentences, vocabulary."""
    if not text:
        return {
            "characters": 0,
            "bytes": 0,
            "words": 0,
            "sentences": 0,
            "paragraphs": 0,
            "char_vocab": 0,
            "word_vocab": 0,
            "top_words": [],
        }
    words = _WORD.findall(text)
    sentences = [s for s in re.split(r"[.!?]+", text) if _WORD.search(s)]
    vocab = sorted(set(words))
    counts = Counter(words)
    return {
        "characters": len(text),
        "bytes": len(text.encode("ascii")),
        "words": len(words),
        "sentences": len(sentences),
        "paragraphs": len([p for p in text.split("\n") if p.strip()]),
        "char_vocab": len(set(text)),
        "word_vocab": len(vocab),
        "top_words": counts.most_common(20),
        "characters_per_sentence": round(len(text) / max(1, len(sentences)), 2),
        "words_per_sentence": round(len(words) / max(1, len(sentences)), 2),
    }


def split_text(text: str, ratio: float = 0.9) -> tuple[str, str]:
    """Cut ``text`` at the paragraph boundary nearest ``ratio``.

    The cut never falls inside a paragraph, and both sides are non-empty.
    """
    if not 0.0 < ratio < 1.0:
        raise ValueError("ratio must be in (0, 1)")
    if len(text) < 2:
        raise ValueError("text is too short to split")
    target = int(len(text) * ratio)
    # The closest paragraph break to the target, on either side.  No window:
    # a window lets the cut drift and produced a 95/5 split in the first build.
    left = text.rfind(_NEWLINE, 0, target)
    right = text.find(_NEWLINE, target)
    candidates = [c for c in (left, right) if c > 0]
    cut = min(candidates, key=lambda c: abs(c - target)) if candidates else target
    if cut <= 0 or cut >= len(text):
        cut = target
    train, val = text[:cut].strip(), text[cut:].strip()
    if not train or not val:
        raise ValueError("split produced an empty side")
    return train, val


@dataclass
class Corpus:
    """Cleaned corpus plus its exact measurements."""

    text: str
    train: str
    val: str
    stats: dict = field(default_factory=dict)
    train_stats: dict = field(default_factory=dict)
    val_stats: dict = field(default_factory=dict)
    sources: tuple[Source, ...] = SOURCES
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.stats:
            self.stats = stats(self.text)
        if not self.train_stats:
            self.train_stats = stats(self.train)
        if not self.val_stats:
            self.val_stats = stats(self.val)

    @property
    def chars(self) -> int:
        return len(self.text)

    @property
    def train_bytes(self) -> bytes:
        return self.train.encode("ascii")

    @property
    def val_bytes(self) -> bytes:
        return self.val.encode("ascii")

    def summary(self) -> dict:
        """Small JSON-able view, used by the docs and by the experiment."""
        return {
            "characters": self.stats["characters"],
            "words": self.stats["words"],
            "sentences": self.stats["sentences"],
            "paragraphs": self.stats["paragraphs"],
            "char_vocab": self.stats["char_vocab"],
            "word_vocab": self.stats["word_vocab"],
            "train_characters": self.train_stats["characters"],
            "val_characters": self.val_stats["characters"],
            "train_words": self.train_stats["words"],
            "val_words": self.val_stats["words"],
            "train_sentences": self.train_stats["sentences"],
            "val_sentences": self.val_stats["sentences"],
            "sources": [
                {
                    "key": s.key,
                    "title": s.title,
                    "author": s.author,
                    "year": s.year,
                    "url": s.url,
                    "licence": s.licence,
                }
                for s in self.sources
            ],
        }


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_manifest(path: str | Path) -> tuple[Source, ...]:
    """Read a source manifest (CSV) written by the download step.

    Required columns: ``key,title,author,year,url,filename``.  ``licence`` is
    optional.  The manifest is the reproducible list of books used by a corpus;
    it is not a downloader, so a missing file still raises a clear error.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"missing source manifest: {path}")
    sources: list[Source] = []
    seen: set[str] = set()
    with path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            key = (row.get("key") or "").strip()
            filename = (row.get("filename") or "").strip()
            if not key or not filename:
                raise ValueError(f"manifest row needs key and filename: {row}")
            if key in seen:
                raise ValueError(f"duplicate source key in manifest: {key}")
            seen.add(key)
            sources.append(
                Source(
                    key=key,
                    title=(row.get("title") or key).strip(),
                    author=(row.get("author") or "inconnu").strip(),
                    year=int(row.get("year") or 0),
                    url=(row.get("url") or "").strip(),
                    filename=filename,
                    licence=(row.get("licence") or "domaine public").strip(),
                )
            )
    if not sources:
        raise ValueError(f"empty source manifest: {path}")
    return tuple(sources)


def build_corpus(
    root: str | Path = "data/corpus",
    *,
    ratio: float = 0.9,
    sources: tuple[Source, ...] | None = None,
    write: bool = True,
    dedupe: bool = True,
    min_chars: int = 1000,
) -> Corpus:
    """Read every raw book, clean it, split it, and (optionally) write the files."""
    root = Path(root)
    sources = sources or SOURCES
    train_parts: list[str] = []
    val_parts: list[str] = []
    details: list[dict] = []
    seen_raw: dict[str, str] = {}
    seen_clean: dict[str, str] = {}
    skipped: list[dict] = []

    for source in sources:
        path = root / "raw" / source.filename
        if not path.exists():
            raise FileNotFoundError(
                f"missing corpus file: {path}\n"
                f"download {source.url} (public domain) and save it there"
            )
        raw_bytes = path.read_bytes()
        raw = raw_bytes.decode("utf-8", errors="replace")
        cleaned = clean_text(raw)
        raw_sha = _sha256_bytes(raw_bytes)
        clean_sha = _sha256_bytes(cleaned.encode("ascii"))
        included = True
        duplicate_of: str | None = None
        reason = ""
        if dedupe and raw_sha in seen_raw:
            included = False
            duplicate_of = seen_raw[raw_sha]
            reason = "raw_sha256"
        elif dedupe and clean_sha in seen_clean:
            included = False
            duplicate_of = seen_clean[clean_sha]
            reason = "clean_sha256"
        elif len(cleaned) < int(min_chars):
            included = False
            reason = "too_short"
        if included:
            seen_raw[raw_sha] = source.key
            seen_clean[clean_sha] = source.key
            train, val = split_text(cleaned, ratio)
            train_parts.append(train)
            val_parts.append(val)
        else:
            train, val = "", ""
            skipped.append({"key": source.key, "reason": reason, "duplicate_of": duplicate_of})
        details.append(
            {
                "key": source.key,
                "title": source.title,
                "author": source.author,
                "year": source.year,
                "url": source.url,
                "licence": source.licence,
                "filename": source.filename,
                "raw_sha256": raw_sha,
                "clean_sha256": clean_sha,
                "raw_bytes": len(raw_bytes),
                "clean_characters": len(cleaned),
                "clean_words": len(_WORD.findall(cleaned)),
                "train_characters": len(train),
                "val_characters": len(val),
                "included": included,
                "duplicate_of": duplicate_of,
            }
        )

    if not train_parts:
        raise ValueError("no source survived deduplication and the minimum size")
    train_text = _NEWLINE.join(train_parts)
    val_text = _NEWLINE.join(val_parts)
    text = train_text + _NEWLINE + val_text
    corpus = Corpus(
        text=text,
        train=train_text,
        val=val_text,
        sources=tuple(sources),
        meta={
            "ratio": ratio,
            "books": details,
            "duplicates": skipped,
            "dedupe": bool(dedupe),
            "min_chars": int(min_chars),
        },
    )
    corpus.meta["clean_sha256"] = _sha256_bytes(text.encode("ascii"))
    corpus.meta["train_sha256"] = _sha256_bytes(train_text.encode("ascii"))
    corpus.meta["val_sha256"] = _sha256_bytes(val_text.encode("ascii"))
    corpus.meta.update(corpus.summary())

    if write:
        root.mkdir(parents=True, exist_ok=True)
        (root / "corpus.txt").write_text(text, encoding="ascii")
        (root / "train.txt").write_text(train_text, encoding="ascii")
        (root / "val.txt").write_text(val_text, encoding="ascii")
        (root / "meta.json").write_text(
            json.dumps(corpus.meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        for detail in details:
            (root / "raw" / f"{detail['key']}.sha256").write_text(
                f"{detail['raw_sha256']}  raw\n{detail['clean_sha256']}  clean\n",
                encoding="ascii",
            )
        with (root / "checksums.sha256").open("w", encoding="ascii") as fh:
            for detail in details:
                fh.write(f"{detail['raw_sha256']}  raw/{detail['filename']}\n")
                fh.write(f"{detail['clean_sha256']}  clean/{detail['key']}.txt\n")
    return corpus


def load_corpus(root: str | Path = "data/corpus", *, rebuild: bool = False) -> Corpus:
    """Load the cleaned corpus, or build it if it is absent."""
    root = Path(root)
    meta_path = root / "meta.json"
    if rebuild or not (root / "train.txt").exists() or not meta_path.exists():
        return build_corpus(root)
    train = (root / "train.txt").read_text(encoding="ascii")
    val = (root / "val.txt").read_text(encoding="ascii")
    text = (root / "corpus.txt").read_text(encoding="ascii")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    corpus = Corpus(text=text, train=train, val=val, meta=meta)
    return corpus


def load_dictionary(path: str | Path = "data/corpus/dictionnaire.txt") -> frozenset[str]:
    """Load the French word list (one word per line, lowercase ASCII)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"missing dictionary: {path}")
    words = {
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and _WORD.fullmatch(line.strip())
    }
    if not words:
        raise ValueError(f"empty dictionary: {path}")
    return frozenset(words)


def build_dictionary(
    raw_path: str | Path = "data/corpus/raw/fr_50k.txt",
    out_path: str | Path = "data/corpus/dictionnaire.txt",
    *,
    max_words: int = 50_000,
) -> frozenset[str]:
    """Keep the alphabetic French words of the frequency list, in frequency order."""
    raw_path, out_path = Path(raw_path), Path(out_path)
    if not raw_path.exists():
        raise FileNotFoundError(
            f"missing word list: {raw_path}\n"
            "source: https://github.com/hermitdave/FrequencyWords (fr_50k.txt, CC BY-SA 4.0)"
        )
    words: list[str] = []
    seen: set[str] = set()
    for line in raw_path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split()
        if not parts:
            continue
        word = _fold_accents(parts[0]).lower().strip()
        if not word or word in seen or len(word) > 30:
            continue
        if not _WORD.fullmatch(word):
            continue
        seen.add(word)
        words.append(word)
        if len(words) >= max_words:
            break
    if not words:
        raise ValueError(f"no usable word in {raw_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(words) + "\n", encoding="utf-8")
    return frozenset(words)


def encode(text: str) -> torch.Tensor:
    """ASCII bytes of a cleaned text, as an int64 tensor."""
    data = text.encode("ascii")
    return torch.tensor(list(data), dtype=torch.long)


def decode(ids: torch.Tensor | list[int] | bytes) -> str:
    """Inverse of :func:`encode`; invalid bytes become spaces, never an error."""
    if isinstance(ids, torch.Tensor):
        values = ids.reshape(-1).tolist()
    elif isinstance(ids, bytes):
        values = list(ids)
    else:
        values = list(ids)
    data = bytes(int(v) & 0xFF for v in values)
    text = data.decode("ascii", errors="replace")
    return "".join(c if c in ALPHABET else " " for c in text)


def _as_long(data: bytes | str | torch.Tensor) -> torch.Tensor:
    if isinstance(data, torch.Tensor):
        return data.to(torch.long).reshape(-1)
    if isinstance(data, str):
        data = data.encode("ascii")
    return torch.tensor(list(data), dtype=torch.long)


def batch(
    data: bytes | str | torch.Tensor,
    batch_size: int,
    seq_len: int,
    step: int,
    *,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One deterministic batch of next-byte pairs.

    ``x`` and ``y`` have shape ``(batch_size, seq_len)``; ``y`` is ``x`` shifted
    by one byte.  The offsets depend only on ``(seed, step)``, so a resumed run
    sees exactly the batches it would have seen without the interruption.
    """
    if batch_size < 1 or seq_len < 1:
        raise ValueError("batch_size and seq_len must be positive")
    values = _as_long(data)
    n = values.numel()
    if n < seq_len + 1:
        raise ValueError(f"data too short: {n} bytes for seq_len={seq_len}")
    generator = torch.Generator(device="cpu").manual_seed(
        (int(seed) * 1_000_003 + int(step)) % (2**63 - 1)
    )
    # High bound is exclusive: the last valid start is n - seq_len - 1.
    offsets = torch.randint(0, n - seq_len, (batch_size,), generator=generator)
    rows = [values[o : o + seq_len + 1] for o in offsets.tolist()]
    stacked = torch.stack(rows, dim=0)
    return stacked[:, :-1].contiguous(), stacked[:, 1:].contiguous()


def val_batches(
    data: bytes | str | torch.Tensor,
    seq_len: int,
    *,
    max_batches: int = 32,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Fixed, non-overlapping validation windows, spread over the val text.

    ``max_batches`` caps the cost.  Windows are chosen with a regular stride so
    the estimate covers the whole validation set, not just its first part.
    """
    if seq_len < 1:
        raise ValueError("seq_len must be positive")
    values = _as_long(data)
    n_windows = values.numel() // (seq_len + 1)
    if n_windows < 1:
        raise ValueError(f"validation data too short: {values.numel()} bytes")
    count = min(int(max_batches), n_windows)
    starts = [int(i * n_windows / count) * (seq_len + 1) for i in range(count)]
    out = []
    for start in starts:
        chunk = values[start : start + seq_len + 1]
        out.append((chunk[:-1].unsqueeze(0).contiguous(), chunk[1:].unsqueeze(0).contiguous()))
    return out


def tokenize_words(text: str) -> list[str]:
    """Words of a text: runs of ``a-z``.  ``l'homme`` gives ``l`` and ``homme``."""
    return _WORD.findall(text.lower())


def corpus_trigrams(text: str) -> set[tuple[str, str, str]]:
    """Every word trigram of a text (punctuation ignored)."""
    words = tokenize_words(text)
    return set(zip(words, words[1:], words[2:]))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="build and describe the French corpus")
    parser.add_argument("--root", default="data/corpus")
    parser.add_argument("--ratio", type=float, default=0.9)
    parser.add_argument("--stats", action="store_true", help="print the exact sizes")
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--dictionary", action="store_true", help="build the word list")
    parser.add_argument("--manifest", default="", help="CSV source manifest for this corpus")
    args = parser.parse_args(argv)

    root = Path(args.root)
    if args.dictionary:
        words = build_dictionary(root / "raw" / "fr_50k.txt", root / "dictionnaire.txt")
        print(f"dictionnaire: {len(words)} mots -> {root / 'dictionnaire.txt'}")
    sources = load_manifest(args.manifest) if args.manifest else None
    corpus = (
        build_corpus(root, ratio=args.ratio, sources=sources)
        if args.rebuild or sources is not None
        else load_corpus(root)
    )
    if args.stats:
        print(json.dumps(corpus.summary(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
