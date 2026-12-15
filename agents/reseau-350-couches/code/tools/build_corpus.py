"""Download the real French corpus from Project Gutenberg and write the manifest.

Manifest holds URL, SHA-256, byte size, title, genre and split (train/val/test) per book.
The split is made by BOOK, never by sentence.
"""
import hashlib
import json
import os
import re
import subprocess

BOOKS = [
    # gid, author, title, genre, split
    (17489, "Victor Hugo", "Les miserables, Tome I: Fantine", "roman", "train"),
    (5711, "Emile Zola", "Germinal", "roman", "train"),
    (4650, "Voltaire", "Candide, ou l'optimisme", "conte", "train"),
    (6099, "Charles Baudelaire", "Les Fleurs du mal", "poesie", "train"),
    (5097, "Jules Verne", "Vingt mille lieues sous les mers", "aventure", "train"),
    (2413, "Gustave Flaubert", "Madame Bovary", "roman", "val"),
    (14287, "Jules Verne", "L'ile mysterieuse", "aventure", "val"),
    (13951, "Alexandre Dumas", "Les trois mousquetaires", "roman", "test"),
    (800, "Jules Verne", "Le tour du monde en quatre-vingts jours", "aventure", "test"),
    (18537, "Jules Sandeau", "Scenes de la vie de jeunesse", "conte", "test"),
]

URL = "https://www.gutenberg.org/cache/epub/{gid}/pg{gid}.txt"
DEST = "corpus/books"
MANIFEST = "corpus/manifest.json"

START_RE = re.compile(r"\*\*\*\s*START OF (THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.I | re.S)
END_RE = re.compile(r"\*\*\*\s*END OF (THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.I | re.S)


def strip_gutenberg(text: str) -> str:
    m = START_RE.search(text)
    if m:
        text = text[m.end():]
    m = END_RE.search(text)
    if m:
        text = text[:m.start()]
    return text.strip()


def main() -> None:
    os.makedirs(DEST, exist_ok=True)
    entries = []
    for gid, author, title, genre, split in BOOKS:
        path = os.path.join(DEST, f"pg{gid}.txt")
        if not os.path.exists(path) or os.path.getsize(path) < 10000:
            url = URL.format(gid=gid)
            subprocess.run(["curl", "-sS", "-m", "60", "-o", path, url], check=True)
        raw = open(path, "rb").read()
        text = strip_gutenberg(raw.decode("utf-8", errors="replace"))
        body = os.path.join(DEST, f"pg{gid}.body.txt")
        with open(body, "w", encoding="utf-8") as fh:
            fh.write(text)
        entries.append({
            "gid": gid,
            "author": author,
            "title": title,
            "genre": genre,
            "split": split,
            "url": URL.format(gid=gid),
            "raw_file": path,
            "raw_bytes": len(raw),
            "raw_sha256": hashlib.sha256(raw).hexdigest(),
            "body_file": body,
            "body_bytes": len(text.encode("utf-8")),
            "body_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        })
        print(f"{gid:6d} {split:5s} {genre:8s} {len(text):8d} chars  sha256={entries[-1]['raw_sha256'][:16]}")
    manifest = {
        "source": "Project Gutenberg (public domain)",
        "download_rule": "https://www.gutenberg.org/cache/epub/{gid}/pg{gid}.txt",
        "split_rule": "by book, never by sentence",
        "genres": sorted({e["genre"] for e in entries}),
        "splits": {s: [e["gid"] for e in entries if e["split"] == s] for s in ("train", "val", "test")},
        "books": entries,
    }
    with open(MANIFEST, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, ensure_ascii=False)
    print("books:", len(entries), "chars total:", sum(e["body_bytes"] for e in entries))
    print("written", MANIFEST)


if __name__ == "__main__":
    main()
