#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""S1 (donnees longues) : construction du corpus, sans dependance a torch.

Copie a l'identique de agents/essaim-s1/code/build_corpus_long_fr.py, avec
les chemins d'entree/sortie parametres pour etre appelee par etapes ou en
execution directe.
"""

from __future__ import annotations

import csv
import json
import os
import random
import re
import unicodedata

# --------------------------------------------------------------------------- #
# Corpus long francais (extrait de build_corpus_long_fr.py)
# --------------------------------------------------------------------------- #
BOOKS = [
    (17489, "Victor Hugo", "Les Miserables I - Fantine", "train"),
    (17493, "Victor Hugo", "Les Miserables II - Cosette", "train"),
    (17494, "Victor Hugo", "Les Miserables III - Marius", "train"),
    (17518, "Victor Hugo", "Les Miserables IV - L'idylle rue Plumet", "train"),
    (17519, "Victor Hugo", "Les Miserables V - Jean Valjean", "train"),
    (19657, "Victor Hugo", "Notre-Dame de Paris", "train"),
    (5097, "Jules Verne", "Vingt mille lieues sous les mers", "train"),
    (17989, "Alexandre Dumas", "Le comte de Monte-Cristo I", "train"),
    (13951, "Alexandre Dumas", "Les trois mousquetaires", "train"),
    (798, "Stendhal", "Le rouge et le noir", "train"),
    (14155, "Gustave Flaubert", "Madame Bovary", "train"),
    (800, "Jules Verne", "Le tour du monde en quatre-vingts jours", "train"),
    (2650, "Marcel Proust", "Du cote de chez Swann", "train"),
    (4791, "Jules Verne", "Voyage au centre de la Terre", "train"),
    (5711, "Emile Zola", "Germinal", "train"),
    (8558, "Emile Zola", "L'Assommoir", "train"),
    (18801, "Emile Zola", "Nana", "train"),
    (16852, "Emile Zola", "Au bonheur des dames", "train"),
    (45119, "Guy de Maupassant", "Oeuvres completes vol. 01", "train"),
    (45312, "Guy de Maupassant", "Oeuvres completes vol. 02", "train"),
    (7442, "Jules Verne", "Michel Strogoff", "train"),
    (799, "Jules Verne", "De la terre a la lune", "train"),
    (10746, "Guy de Maupassant", "Boule de Suif", "train"),
    (10775, "Guy de Maupassant", "Le Horla", "train"),
    (4650, "Voltaire", "Candide", "val"),
    (32854, "Maurice Leblanc", "Arsene Lupin, gentleman-cambrioleur", "test"),
]

ABBREV = [
    "M", "MM", "Mme", "Mmes", "Mlle", "Mlles", "Mgr", "Dr", "St", "Ste",
    "etc", "cf", "p", "pp", "vol", "t", "chap", "liv", "art", "n", "no",
    "av", "bd", "MM", "S", "A", "C", "J", "Cie", "min", "max",
]
ABBREV_RE = re.compile(
    r"\b(" + "|".join(sorted(set(ABBREV), key=len, reverse=True)) + r")\."
)
ROMAN_TAIL_RE = re.compile(r"\b([IVXLC]{1,6})\.")
DOT = "\uE000"

JUNK_LINE_RE = re.compile(
    r"(projet gutenberg|project gutenberg|transcriber|transcription|"
    r"^\s*\[?\s*(illustration|figure|gravure|image)\b|"
    r"^\s*[\.\*\-_=~]{3,}\s*$)"
)
SENT_START = re.compile(r"^[«\"'(\[]?\s*[A-ZÀÂÄÇÉÈÊËÎÏÔÖÙÛÜŒÆ]")
SENT_END = re.compile(r"[\.\!\?…]\s*[»\"')\]]?$")
BAD_CHARS = re.compile(r"[|<>{}\[\]\\/@#$%^&*_=~`\uFFFD]")


def decode(path: str) -> str:
    raw = open(path, "rb").read()
    for enc in ("utf-8", "cp1252", "latin-1"):
        try:
            txt = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    txt = txt.replace("\r\n", "\n").replace("\r", "\n")
    txt = txt.replace("\ufeff", "")
    return txt


def body(txt: str) -> str:
    m = re.search(r"\*\*\*\s*START OF (THE|THIS) PROJECT GUTENBERG.*?\*\*\*", txt, re.I | re.S)
    if m:
        txt = txt[m.end():]
    m = re.search(r"\*\*\*\s*END OF (THE|THIS) PROJECT GUTENBERG.*?\*\*\*", txt, re.I | re.S)
    if m:
        txt = txt[: m.start()]
    return txt


def header_title(txt: str) -> str:
    m = re.search(r"Title:\s*(.+)", txt)
    return m.group(1).strip()[:90] if m else ""


def clean_lines(txt: str) -> list[str]:
    lines = txt.split("\n")
    blocks, cur = [], []
    for ln in lines:
        s = ln.strip()
        if not s:
            if cur:
                blocks.append(" ".join(cur))
                cur = []
            continue
        if JUNK_LINE_RE.search(s.lower()):
            continue
        s = re.sub(r"\[\s*\d+\s*\]", "", s)
        s = re.sub(r"\{\s*\d+\s*\}", "", s)
        s = s.replace("_", "").replace("*", "")
        if re.fullmatch(r"[\d\s\.\-]{1,8}", s):
            continue
        letters = [c for c in s if c.isalpha()]
        if letters and sum(c.isupper() for c in letters) / len(letters) > 0.85 and len(s) < 80:
            continue
        cur.append(s)
    if cur:
        blocks.append(" ".join(cur))

    out = []
    for b in blocks:
        b = re.sub(r"-\s+(?=[a-zà-ÿ])", "", b)
        b = re.sub(r"\s+", " ", b).strip()
        if len(b) >= 60:
            out.append(b)
    return out


def split_sentences(text: str) -> list[str]:
    t = ABBREV_RE.sub(lambda m: m.group(1) + DOT, text)
    t = ROMAN_TAIL_RE.sub(lambda m: m.group(1) + DOT, t)
    parts = re.split(r"(?<=[\.\!\?…])\s+(?=[«\"'(\[]?[A-ZÀÂÄÇÉÈÊËÎÏÔÖÙÛÜŒÆ])", t)
    out = []
    for p in parts:
        p = p.replace(DOT, ".").strip()
        p = re.sub(r"\s+", " ", p)
        out.append(p)
    return out


def keep_sentence(s: str) -> bool:
    if not s or len(s) > 400 or len(s) < 15:
        return False
    if BAD_CHARS.search(s):
        return False
    if not SENT_START.match(s) or not SENT_END.search(s):
        return False
    words = s.split()
    if not (4 <= len(words) <= 60):
        return False
    if not any(len(w) >= 3 and w.isalpha() for w in words):
        return False
    if sum(c.isdigit() for c in s) > 0.2 * len(s):
        return False
    return True


def norm_key(s: str) -> str:
    s = unicodedata.normalize("NFC", s.lower())
    s = re.sub(r"[«»\"'’\s]+", " ", s)
    return s.strip()


def word_count(s: str) -> int:
    return len(re.findall(r"[A-Za-zÀ-ÿ]+", s))


def process_book(raw_path: str) -> dict:
    """Une oeuvre : nettoyage + decoupage en phrases gardees (avant dedup)."""
    txt = decode(raw_path)
    title = header_title(txt)
    blocks = clean_lines(body(txt))
    raw_chars = sum(len(b) for b in blocks)
    sents = []
    for b in blocks:
        for s in split_sentences(b):
            if keep_sentence(s):
                sents.append(s)
    return {
        "titre_gutenberg": title,
        "blocs": len(blocks),
        "characters_bruts": raw_chars,
        "phrases": sents,
    }


def dedup_and_split(book_results: list[dict]) -> tuple[dict, dict, list]:
    """Dedoublonnage global dans l'ordre exact des livres, puis buckets."""
    seen = set()
    bucket = {"train": [], "val": [], "test": []}
    per_book = []
    for (bid, author, work, part), res in zip(BOOKS, book_results):
        sents, dup = [], 0
        for s in res["phrases"]:
            k = norm_key(s)
            if k in seen:
                dup += 1
                continue
            seen.add(k)
            sents.append(s)
        chars = sum(len(s) for s in sents)
        per_book.append({
            "gutenberg_id": bid, "auteur": author, "oeuvre": work,
            "titre_gutenberg": res["titre_gutenberg"], "partie": part,
            "characters_bruts": res["characters_bruts"], "phrases": len(sents),
            "caracteres": chars, "doublons_retires": dup,
        })
        bucket[part].extend(sents)
    return bucket, {}, per_book


def make_short_bucket(bucket: dict) -> dict:
    """Corpus temoin : fenetres de 5 a 12 mots, graine 20240614."""
    random.seed(20240614)
    short_bucket = {}
    for part in ("train", "val", "test"):
        text = " ".join(bucket[part])
        words = text.split()
        wins, i = [], 0
        while i < len(words):
            n = random.randint(5, 12)
            chunk = words[i: i + n]
            if len(chunk) >= 5:
                wins.append(" ".join(chunk))
            i += n
        short_bucket[part] = wins
    return short_bucket


def corpus_stats(lines: list[str]) -> dict:
    chars = sum(len(x) for x in lines)
    toks = [w.lower() for x in lines for w in re.findall(r"[A-Za-zÀ-ÿ]+", x)]
    lens = [word_count(x) for x in lines]
    complete = sum(1 for x in lines if SENT_START.match(x) and SENT_END.search(x))
    mean = sum(lens) / max(1, len(lens))
    var = sum((l - mean) ** 2 for l in lens) / max(1, len(lens))
    return {
        "lignes": len(lines),
        "caracteres": chars,
        "mots": len(toks),
        "types": len(set(toks)),
        "type_token_ratio": round(len(set(toks)) / max(1, len(toks)), 5),
        "longueur_moyenne_mots": round(mean, 3),
        "longueur_ecart_type_mots": round(var ** 0.5, 3),
        "longueur_min_mots": min(lens) if lens else 0,
        "longueur_max_mots": max(lens) if lens else 0,
        "part_phrases_completes": round(complete / max(1, len(lines)), 4),
        "part_caracteres_dans_phrases_completes": round(
            sum(len(x) for x, l in zip(lines, lens)
                if SENT_START.match(x) and SENT_END.search(x)) / max(1, chars), 4),
        "part_lignes_terminees_ponctuation": round(
            sum(1 for x in lines if SENT_END.search(x)) / max(1, len(lines)), 4),
    }


def write_corpus_outputs(bucket: dict, short_bucket: dict, per_book: list,
                         out_dir: str) -> None:
    """Ecrit les corpus long/court et les statistiques, octet pour octet comme
    le script d'origine."""
    os.makedirs(out_dir, exist_ok=True)
    for part in ("train", "val", "test"):
        path = os.path.join(out_dir, "s1_long", f"{part}.txt")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(bucket[part]) + "\n")
    for part in ("train", "val", "test"):
        path = os.path.join(out_dir, "s1_short", f"{part}.txt")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(short_bucket[part]) + "\n")

    report = {"livres": per_book, "corpus": {}}
    rows = []
    for name, data in (("s1_long", bucket), ("s1_short", short_bucket)):
        st = {}
        for part in ("train", "val", "test"):
            st[part] = corpus_stats(data[part])
            rows.append({"corpus": name, "partie": part, **st[part]})
        st["total"] = corpus_stats(data["train"] + data["val"] + data["test"])
        rows.append({"corpus": name, "partie": "total", **st["total"]})
        report["corpus"][name] = st

    for b in per_book:
        rows.append({
            "corpus": "livre", "partie": b["partie"],
            "lignes": b["phrases"], "caracteres": b["caracteres"],
            "mots": "", "types": "", "type_token_ratio": "",
            "longueur_moyenne_mots": "", "longueur_ecart_type_mots": "",
            "longueur_min_mots": "", "longueur_max_mots": "",
            "part_phrases_completes": "", "part_caracteres_dans_phrases_completes": "",
            "part_lignes_terminees_ponctuation": "",
            "oeuvre": b["oeuvre"], "auteur": b["auteur"], "gutenberg_id": b["gutenberg_id"],
        })

    csv_path = os.path.join(out_dir, "s1_corpus_stats.csv")
    fields = ["corpus", "partie", "lignes", "caracteres", "mots", "types",
              "type_token_ratio", "longueur_moyenne_mots", "longueur_ecart_type_mots",
              "longueur_min_mots", "longueur_max_mots", "part_phrases_completes",
              "part_caracteres_dans_phrases_completes",
              "part_lignes_terminees_ponctuation", "oeuvre", "auteur", "gutenberg_id"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, restval="", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(out_dir, "s1_corpus_stats.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)


def build_corpus_direct(raw_dir: str, out_dir: str) -> dict:
    """Execution normale du traitement des donnees longues (un seul processus)."""
    book_results = []
    for bid, _author, _work, _part in BOOKS:
        raw_path = os.path.join(raw_dir, f"pg{bid}.txt")
        book_results.append(process_book(raw_path))
    bucket, _, per_book = dedup_and_split(book_results)
    short_bucket = make_short_bucket(bucket)
    write_corpus_outputs(bucket, short_bucket, per_book, out_dir)
    return {
        "livres": len(per_book),
        "phrases": {p: len(bucket[p]) for p in ("train", "val", "test")},
        "caracteres": {p: sum(len(s) for s in bucket[p]) for p in ("train", "val", "test")},
        "short_phrases": {p: len(short_bucket[p]) for p in ("train", "val", "test")},
    }
