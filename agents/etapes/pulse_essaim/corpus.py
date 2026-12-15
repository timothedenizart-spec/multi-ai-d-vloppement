"""Preparation du corpus : 5 livres francais du domaine public (Project Gutenberg).

Decoupe reelle : chaque livre est coupe en train (85 %), val (7,5 %), test (7,5 %).
Les fichiers produits sont data/train.txt, data/val.txt, data/test.txt.
"""
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
FILES = ["pg13846.txt", "pg17489.txt", "pg17494.txt", "pg17518.txt", "pg17519.txt"]


def clean_book(text):
    m = re.search(r"\*\*\* START OF THE PROJECT GUTENBERG EBOOK.*?\*\*\*", text, re.S)
    if m:
        text = text[m.end():]
    m = re.search(r"\*\*\* END OF THE PROJECT GUTENBERG EBOOK", text)
    if m:
        text = text[:m.start()]
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip() + "\n"


def build():
    os.makedirs(DATA, exist_ok=True)
    parts = {"train": [], "val": [], "test": []}
    stats = []
    for fn in FILES:
        raw = open(os.path.join(DATA, fn), "r", encoding="utf-8", errors="replace").read()
        txt = clean_book(raw)
        n = len(txt)
        a = int(n * 0.85)
        b = int(n * 0.925)
        parts["train"].append(txt[:a])
        parts["val"].append(txt[a:b])
        parts["test"].append(txt[b:])
        stats.append({"file": fn, "chars": n, "train": a, "val": b - a, "test": n - b})
    out = {}
    for k in ("train", "val", "test"):
        joined = "\n".join(parts[k])
        p = os.path.join(DATA, f"{k}.txt")
        with open(p, "w", encoding="utf-8") as f:
            f.write(joined)
        out[k] = len(joined)
    return {"books": stats, "chars": out}


if __name__ == "__main__":
    import json
    print(json.dumps(build(), ensure_ascii=False, indent=1))
