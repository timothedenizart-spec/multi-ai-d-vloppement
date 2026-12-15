"""Construction du corpus français (Project Gutenberg, domaine public) + découpage.

Aucun accès réseau au moment de l'entraînement : le texte est mis en cache dans
``data/raw`` puis nettoyé dans ``data/corpus.txt``.
"""
from __future__ import annotations

import os
import re
import urllib.request

BOOKS = [
    ("candide", "https://www.gutenberg.org/cache/epub/4650/pg4650.txt"),
    ("miserables1", "https://www.gutenberg.org/cache/epub/17489/pg17489.txt"),
    ("bovary", "https://www.gutenberg.org/cache/epub/14155/pg14155.txt"),
    ("notredame", "https://www.gutenberg.org/cache/epub/19657/pg19657.txt"),
    ("montecristo1", "https://www.gutenberg.org/cache/epub/17989/pg17989.txt"),
]

START = re.compile(r"\*\*\*\s*START OF (THE|THIS) PROJECT GUTENBERG.*?\*\*\*", re.S)
END = re.compile(r"\*\*\*\s*END OF (THE|THIS) PROJECT GUTENBERG.*?\*\*\*", re.S)


def _clean(txt: str) -> str:
    m = START.search(txt)
    if m:
        txt = txt[m.end():]
    m = END.search(txt)
    if m:
        txt = txt[: m.start()]
    txt = txt.replace("\r\n", "\n").replace("\ufeff", "")
    txt = re.sub(r"[ \t]+", " ", txt)
    txt = re.sub(r"\n{3,}", "\n\n", txt)
    return txt.strip()


def fetch(root: str = ".") -> str:
    raw = os.path.join(root, "data", "raw")
    os.makedirs(raw, exist_ok=True)
    parts = []
    for name, url in BOOKS:
        path = os.path.join(raw, f"{name}.txt")
        if not os.path.exists(path):
            try:
                with urllib.request.urlopen(url, timeout=60) as r:
                    body = r.read().decode("utf-8", errors="replace")
                with open(path, "w", encoding="utf-8") as f:
                    f.write(body)
                print(f"downloaded {name}: {len(body)} chars")
            except Exception as exc:  # réseau indisponible -> on garde ce qu'on a
                print(f"WARN {name}: {exc}")
                continue
        with open(path, encoding="utf-8", errors="replace") as f:
            parts.append(_clean(f.read()))
    if not parts:
        raise RuntimeError("aucun texte disponible ; lancer scripts/get_corpus.py avec réseau")
    corpus = "\n\n".join(parts)
    out = os.path.join(root, "data", "corpus.txt")
    with open(out, "w", encoding="utf-8") as f:
        f.write(corpus)
    print(f"corpus: {len(corpus)} caractères, {len(parts)} livres -> {out}")
    return out


def split(corpus: str, frac=(0.92, 0.04, 0.04)):
    a = int(len(corpus) * frac[0])
    b = int(len(corpus) * (frac[0] + frac[1]))
    return corpus[:a], corpus[a:b], corpus[b:]


if __name__ == "__main__":
    fetch(".")
