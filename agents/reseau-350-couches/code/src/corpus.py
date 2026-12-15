"""Real French corpus from Project Gutenberg, split by book, and the three tasks.

Task 1 langue   : given the previous 8 characters, predict the next character (34 classes).
Task 2 compte   : given one word, predict its vowel count bucket (6 classes).
Task 3 assoc    : given a 12-word window, predict the genre class of its book (4 classes).
Labels are computed from the corpus text, never by the model.
"""
import json
import os
import random
import re

import numpy as np

from . import config as C
from .encoding import RepEncoder, char_ids, normalize, word_ids

MANIFEST = os.path.join(C.ROOT, "corpus", "manifest.json")
WORD_RE = re.compile(r"[0-9a-zàâäéèêëîïôöùûüçœæ]+", re.I)


class Book:
    def __init__(self, entry: dict, text: str):
        self.gid = entry["gid"]
        self.title = entry["title"]
        self.author = entry["author"]
        self.genre = entry["genre"]
        self.split = entry["split"]
        self.text = text
        self.norm = normalize(text)
        self.ids = char_ids(self.norm)
        self.words = [(m.group(0), m.start()) for m in WORD_RE.finditer(self.norm)]
        self.genre_id = C.GENRES.index(self.genre)

    @property
    def label_assoc(self) -> int:
        return C.LABEL_OFFSET[C.TASK_ASSOC] + self.genre_id


def load_books() -> list:
    with open(MANIFEST, encoding="utf-8") as fh:
        manifest = json.load(fh)
    books = []
    for entry in manifest["books"]:
        with open(os.path.join(C.ROOT, entry["body_file"]), encoding="utf-8") as fh:
            books.append(Book(entry, fh.read()))
    return books


def vowel_bucket(word: str) -> int:
    n = sum(1 for ch in word if ch in "aeiou")
    return C.LABEL_OFFSET[C.TASK_COMPTE] + min(n, C.N_VOWEL_BUCKETS - 1)


def _ctx_chars(book: Book, pos: int, width: int = 8) -> np.ndarray:
    start = max(0, pos - width)
    seg = book.ids[start:pos]
    pad = width - len(seg)
    if pad:
        seg = np.concatenate([np.full(pad, C.SPACE_ID, dtype=np.int16), seg])
    return seg


def build_task_examples(books: list, task: int, rng: random.Random, max_n: int):
    """Return (ids_list, labels) for one task over the given books."""
    ids_rows, labels = [], []
    if task == C.TASK_LANGUE:
        for book in books:
            n = book.ids.shape[0]
            if n < 20:
                continue
            per_book = max_n // max(1, len(books))
            positions = rng.choices(range(8, n), k=per_book)
            for pos in positions:
                ids_rows.append(_ctx_chars(book, pos, 8))
                labels.append(int(book.ids[pos]))
    elif task == C.TASK_COMPTE:
        for book in books:
            per_book = max_n // max(1, len(books))
            pool = [(w, p) for w, p in book.words if 2 <= len(w) <= 14]
            for w, _ in rng.choices(pool, k=per_book):
                ids_rows.append(word_ids(w))
                labels.append(vowel_bucket(w))
    elif task == C.TASK_ASSOC:
        for book in books:
            per_book = max_n // max(1, len(books))
            words = book.words
            for _ in range(per_book):
                i = rng.randrange(0, max(1, len(words) - 12))
                seg = words[i:i + 12]
                text = " ".join(w for w, _ in seg)
                ids_rows.append(char_ids(text[:96]))
                labels.append(book.label_assoc)
    else:
        raise ValueError(task)
    return ids_rows, np.asarray(labels, dtype=np.int32)


def _pad_matrix(rows: list) -> np.ndarray:
    lmax = max(len(r) for r in rows)
    out = np.full((len(rows), lmax), C.UNK_ID, dtype=np.int16)
    for i, r in enumerate(rows):
        out[i, :len(r)] = r
    return out


def taille_class(word: str) -> int:
    n = len(word)
    lo, hi = C.TAILLE_BOUNDS
    idx = 0 if n <= lo else (1 if n <= hi else 2)
    return C.LABEL_OFFSET[C.TASK_TAILLE] + idx


def build_taille_examples(books: list, rng: random.Random, max_n: int):
    """Fifth task: three length classes, straight from the characters of one word."""
    ids_rows, labels = [], []
    for book in books:
        per_book = max_n // max(1, len(books))
        pool = [w for w, _ in book.words if 2 <= len(w) <= 14]
        if not pool:
            continue
        for w in rng.choices(pool, k=per_book):
            ids_rows.append(word_ids(w))
            labels.append(taille_class(w))
    return ids_rows, np.asarray(labels, dtype=np.int32)


def build_paire_examples(books: list, rng: random.Random, max_n: int):
    """Fourth task: two words, which one is longer. Labels 40/41, a format the three
    other tasks never use (the encoding covers two words)."""
    ids_rows, labels = [], []
    for book in books:
        per_book = max_n // max(1, len(books))
        pool = [w for w, _ in book.words if 2 <= len(w) <= 14]
        if len(pool) < 2:
            continue
        made = 0
        tries = 0
        while made < per_book and tries < per_book * 20:
            tries += 1
            a, b = rng.choice(pool), rng.choice(pool)
            if len(a) == len(b):
                continue
            ids_rows.append(char_ids(f"{a} {b}"[:96]))
            labels.append(C.LABEL_OFFSET[C.TASK_PAIRE] + (0 if len(a) > len(b) else 1))
            made += 1
    return ids_rows, np.asarray(labels, dtype=np.int32)


def build_datasets(per_task: int = 40000) -> dict:
    """Encode every task for train / val / test, split by book."""
    encoder = RepEncoder()
    books = load_books()
    splits = {s: [b for b in books if b.split == s] for s in ("train", "val", "test")}
    data = {"meta": {"splits": {s: [b.gid for b in bs] for s, bs in splits.items()},
                     "books": {b.gid: {"title": b.title, "author": b.author,
                                       "genre": b.genre, "split": b.split} for b in books}}}
    for task in C.TASKS:
        name = C.TASK_NAMES[task]
        for split, max_n in (("train", per_task), ("val", per_task // 5), ("test", per_task // 5)):
            rng = random.Random(hash((task, split, C.SEED)) & 0xFFFFFFFF)
            rows, labels = build_task_examples(splits[split], task, rng, max_n)
            order = np.argsort(np.array([len(r) for r in rows]), kind="stable")
            rows = [rows[i] for i in order]
            labels = labels[order]
            mat = _pad_matrix(rows)
            x = encoder.encode_matrix(mat)
            data[f"{name}_{split}_x"] = x
            data[f"{name}_{split}_y"] = labels
            data[f"{name}_{split}_t"] = np.full(len(labels), task, dtype=np.int8)
    return data


def save_datasets(path: str, data: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, **{k: v for k, v in data.items() if k != "meta"},
                        meta_json=np.asarray(json.dumps(data["meta"], ensure_ascii=False)))
    sizes = {k: int(v.nbytes) for k, v in data.items() if hasattr(v, "nbytes")}
    with open(path.replace(".npz", "_sizes.json"), "w") as fh:
        json.dump(sizes, fh, indent=2)


def load_datasets(path: str) -> dict:
    if not os.path.exists(path):
        data = build_datasets()
        save_datasets(path, data)
        return data
    with np.load(path, allow_pickle=False) as z:
        out = {k: z[k] for k in z.files if k != "meta_json"}
        out["meta"] = json.loads(str(z["meta_json"]))
    return out


def dataset_arrays(data: dict, task: int, split: str):
    name = C.TASK_NAMES[task]
    return data[f"{name}_{split}_x"], data[f"{name}_{split}_y"]
