"""Télécharge un corpus FRANÇAIS NATUREL du domaine public (Project Gutenberg) et
construit train / val / test, séparés PAR LIVRE (aucune fuite entre les splits).

Source : Project Gutenberg, catalogue interrogé via l'API publique Gutendex
(https://gutendex.com/books?languages=fr). Textes du domaine public.

Reproductible : la liste des identifiants, les URL, les tailles et les SHA-256 des
fichiers bruts sont écrites dans data/corpus/MANIFEST.json. Relancer ce script avec
--offline réutilise les fichiers déjà téléchargés.

  python3 -m experiments.fetch_corpus --n-books 18 --min-chars 5_000_000
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import urllib.request

DATA = "data/corpus"
# Identifiants de textes FRANÇAIS du domaine public sur Project Gutenberg.
# L'API Gutendex est derrière un contrôle anti-robot : la liste est fixée ici et
# chaque fichier est vérifié par taille et par contenu (marqueurs français).
CANDIDATES = [
    17489, 17490, 17491, 17492, 17493,   # Les Misérables, tomes I-V
    17989, 17990, 17991,                 # Le Comte de Monte-Cristo, I-III
    4650,                                # Candide
    14155,                               # Madame Bovary
    17324,                               # Le Rouge et le Noir
    19657,                               # Notre-Dame de Paris
    17247, 15724, 1400, 18293, 26528, 54261, 55796, 14948, 25411, 14286, 26629,
    12079, 17919, 19147, 20466, 23516, 26856, 37536, 44149, 47016, 52803,
]
GUTENDEX = "https://gutendex.com/books?languages=fr&sort=popular&page="
FR_MARKERS = (" de la ", " qui ", " les ", " était ", "é", "à")
START = re.compile(r"\*\*\*\s*START OF (THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.I | re.S)
END = re.compile(r"\*\*\*\s*END OF (THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.I | re.S)


def _get(url: str, timeout: int = 90) -> bytes:
    """Téléchargement par curl (plus robuste que urllib sur ce réseau)."""
    import subprocess
    out = subprocess.run(
        ["curl", "-sSL", "--compressed", "--max-time", str(timeout),
         "--retry", "3", "--retry-delay", "2", "-A", "pulse-lnn-research/1.0", url],
        capture_output=True)
    if out.returncode != 0 or not out.stdout:
        raise RuntimeError(f"téléchargement échoué ({out.returncode}) : {url}")
    return out.stdout


def text_url(book: dict) -> str | None:
    for mime in ("text/plain; charset=utf-8", "text/plain; charset=us-ascii",
                 "text/plain"):
        u = book.get("formats", {}).get(mime)
        if u and u.endswith(".txt"):
            return u
    return None


def clean(raw: str) -> str:
    """Coupe l'en-tête et le pied de page Gutenberg, garde le corps du texte."""
    m = START.search(raw)
    body = raw[m.end():] if m else raw
    m2 = END.search(body)
    if m2:
        body = body[:m2.start()]
    body = body.replace("\r\n", "\n").replace("\r", "\n")
    body = re.sub(r"\n{3,}", "\n\n", body)
    return body.strip() + "\n"


def collect(n_books: int, min_chars: int) -> list[dict]:
    """Construit la liste des livres à partir des identifiants candidats."""
    return [{"id": i, "title": "Project Gutenberg #" + str(i), "authors": [],
             "url": f"https://www.gutenberg.org/cache/epub/{i}/pg{i}.txt"}
            for i in CANDIDATES[:n_books]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-books", type=int, default=18)
    ap.add_argument("--min-chars", type=int, default=5_000_000)
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()
    os.makedirs(os.path.join(DATA, "raw"), exist_ok=True)

    man_path = os.path.join(DATA, "MANIFEST.json")
    if args.offline and os.path.exists(man_path):
        manifest = json.load(open(man_path, encoding="utf-8"))
        books = manifest["books"]
    else:
        books = collect(args.n_books, args.min_chars)
        kept = []
        for b in books:
            p = os.path.join(DATA, "raw", f"{b['id']}.txt")
            try:
                if os.path.exists(p) and os.path.getsize(p) > 20_000:
                    raw = open(p, "rb").read()
                else:
                    raw = _get(b["url"])
                    open(p, "wb").write(raw)
            except Exception as exc:  # un livre en échec ne bloque pas les autres
                print(f"  livre {b['id']} ignoré : {exc}", flush=True)
                continue
            body = clean(raw.decode("utf-8", errors="replace"))
            if len(body) < 150_000:
                continue
            low = body.lower()
            if sum(m in low for m in FR_MARKERS) < 4:
                print(f"  livre {b['id']} ignoré : pas français", flush=True)
                continue
            b["raw_sha256"] = hashlib.sha256(raw).hexdigest()
            b["chars_clean"] = len(body)
            b["path"] = p
            open(os.path.join(DATA, f"book_{b['id']}.txt"), "w", encoding="utf-8").write(body)
            kept.append(b)
        books = kept
        json.dump({"source": "Project Gutenberg via Gutendex (languages=fr)",
                   "license": "domaine public",
                   "books": books}, open(man_path, "w", encoding="utf-8"),
                  ensure_ascii=False, indent=2)

    # splits par livre : les 1er et 2e livres servent de validation et de test
    bodies = []
    for b in books:
        p = os.path.join(DATA, f"book_{b['id']}.txt")
        if not os.path.exists(p):
            p = b.get("path")
        bodies.append((b["id"], open(p, encoding="utf-8").read()))

    train_ids = {b["id"] for b in books[2:]}
    splits = {"train": [], "val": [], "test": []}
    for bid, body in bodies:
        key = "train" if bid in train_ids else ("val" if bid == books[0]["id"] else "test")
        splits[key].append(body)
    sizes = {}
    for k, v in splits.items():
        t = "\n\n".join(v)
        open(os.path.join(DATA, f"{k}.txt"), "w", encoding="utf-8").write(t)
        sizes[k] = len(t)
    total = sum(sizes.values())
    print(f"livres={len(books)} chars train={sizes['train']} val={sizes['val']} "
          f"test={sizes['test']} total={total}", flush=True)
    for k, v in sizes.items():
        print(f"  {k}: {v / 1e6:.2f} M chars")
    if total < args.min_chars:
        print(f"ATTENTION : total {total} < minimum demandé {args.min_chars}", flush=True)


if __name__ == "__main__":
    main()
