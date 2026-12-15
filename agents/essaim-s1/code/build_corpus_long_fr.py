#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""S1 - construction du corpus "phrases entieres" (francais, libre de droits).

Sources : fichiers texte du Projet Gutenberg (domaine public), telecharges une
fois puis gardes hors ligne dans data/raw/ (URL + identifiant Gutenberg notes).

Sorties :
  data/corpus/s1_long/{train,val,test}.txt    une phrase complete par ligne
  data/corpus/s1_short/{train,val,test}.txt   fenetres de 5 a 12 mots, coupure
                                              au milieu des phrases (corpus
                                              temoin reconstruit)
  results/s1_corpus_stats.csv                 statistiques par partie
  results/s1_corpus_stats.json                statistiques detaillees

Regles de nettoyage (documentees dans docs/ESSAIM_S1_DONNEES.md) :
  - en-tete / pied de page Gutenberg retires
  - lignes de sommaire, titres de chapitre en capitales, numeros de page,
    appels de note [1], marques d'italique _..._ retires
  - mots coupes par un tiret en fin de ligne recolles
  - decoupage en phrases sur . ! ? ... suivi d'une majuscule, abbreviations
    courantes (M., Mme., etc.) protegees
  - phrases gardees si : 4 a 60 mots, commencent par une majuscule, finissent
    par . ! ? ..., sans caractere de balisage
  - dedoublonnage exact et sur la forme normalisee (minuscules, espaces)
  - separation par livre : aucun livre n'apparait dans deux parties

Usage : python3 scripts/build_corpus_long_fr.py
"""

from __future__ import annotations

import csv
import json
import os
import random
import re
import sys
import unicodedata
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
OUT = os.path.join(ROOT, "data", "corpus")
RES = os.path.join(ROOT, "results")

# (id gutenberg, auteur, oeuvre, partie visee)
# Le titre reel est verifie dans l'en-tete du fichier telecharge.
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

UA = {"User-Agent": "Mozilla/5.0 (corpus-builder; public-domain text)"}

ABBREV = [
    "M", "MM", "Mme", "Mmes", "Mlle", "Mlles", "Mgr", "Dr", "St", "Ste",
    "etc", "cf", "p", "pp", "vol", "t", "chap", "liv", "art", "n", "no",
    "av", "bd", "MM", "S", "A", "C", "J", "Cie", "min", "max",
]
ABBREV_RE = re.compile(
    r"\b(" + "|".join(sorted(set(ABBREV), key=len, reverse=True)) + r")\."
)
ROMAN_TAIL_RE = re.compile(r"\b([IVXLC]{1,6})\.")
DOT = "\uE000"  # marqueur prive : point protege


def fetch(bid: int) -> str:
    os.makedirs(RAW, exist_ok=True)
    path = os.path.join(RAW, f"pg{bid}.txt")
    if os.path.exists(path) and os.path.getsize(path) > 20000:
        return path
    url = f"https://www.gutenberg.org/cache/epub/{bid}/pg{bid}.txt"
    print(f"  telechargement {bid} <- {url}", flush=True)
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=90) as r:
        data = r.read()
    with open(path, "wb") as f:
        f.write(data)
    return path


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
    """Retire l'en-tete et le pied de page Gutenberg."""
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


JUNK_LINE_RE = re.compile(
    r"(projet gutenberg|project gutenberg|transcriber|transcription|"
    r"^\s*\[?\s*(illustration|figure|gravure|image)\b|"
    r"^\s*[\.\*\-_=~]{3,}\s*$)"
)


def clean_lines(txt: str) -> list[str]:
    """Recolle les paragraphes, retire le bruit editoral."""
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
        # appels de note [1], [12], notes {1}
        s = re.sub(r"\[\s*\d+\s*\]", "", s)
        s = re.sub(r"\{\s*\d+\s*\}", "", s)
        # italique / gras
        s = s.replace("_", "").replace("*", "")
        # numeros de page seuls, chiffres romains seuls, titres en capitales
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
        b = re.sub(r"-\s+(?=[a-zà-ÿ])", "", b)  # mot coupe : "quel-\nque"
        b = re.sub(r"\s+", " ", b).strip()
        if len(b) >= 60:  # ignore les lignes isolees courtes (titres, credits)
            out.append(b)
    return out


def split_sentences(text: str) -> list[str]:
    t = ABBREV_RE.sub(lambda m: m.group(1) + DOT, text)
    t = ROMAN_TAIL_RE.sub(lambda m: m.group(1) + DOT, t)
    # un point final de phrase suivi d'une majuscule / d'un guillemet
    parts = re.split(r"(?<=[\.\!\?…])\s+(?=[«\"'(\[]?[A-ZÀÂÄÇÉÈÊËÎÏÔÖÙÛÜŒÆ])", t)
    out = []
    for p in parts:
        p = p.replace(DOT, ".").strip()
        p = re.sub(r"\s+", " ", p)
        out.append(p)
    return out


SENT_START = re.compile(r"^[«\"'(\[]?\s*[A-ZÀÂÄÇÉÈÊËÎÏÔÖÙÛÜŒÆ]")
SENT_END = re.compile(r"[\.\!\?…]\s*[»\"')\]]?$")
BAD_CHARS = re.compile(r"[|<>{}\[\]\\/@#$%^&*_=~`\uFFFD]")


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


def main() -> None:
    random.seed(20240614)
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(RES, exist_ok=True)

    per_book = []
    bucket = {"train": [], "val": [], "test": []}
    seen = set()

    for bid, author, work, part in BOOKS:
        path = fetch(bid)
        txt = decode(path)
        title = header_title(txt)
        blocks = clean_lines(body(txt))
        raw_chars = sum(len(b) for b in blocks)
        sents, dup = [], 0
        for b in blocks:
            for s in split_sentences(b):
                if not keep_sentence(s):
                    continue
                k = norm_key(s)
                if k in seen:
                    dup += 1
                    continue
                seen.add(k)
                sents.append(s)
        chars = sum(len(s) for s in sents)
        print(f"{bid:6d} {work[:42]:42s} blocs={len(blocks):5d} phrases={len(sents):6d} "
              f"chars={chars:9d} doublons={dup:4d}", flush=True)
        per_book.append({
            "gutenberg_id": bid, "auteur": author, "oeuvre": work,
            "titre_gutenberg": title, "partie": part,
            "characters_bruts": raw_chars, "phrases": len(sents),
            "caracteres": chars, "doublons_retires": dup,
        })
        bucket[part].extend(sents)

    # ---- corpus long : une phrase complete par ligne
    long_paths = {}
    for part in ("train", "val", "test"):
        sents = bucket[part]
        path = os.path.join(OUT, "s1_long", f"{part}.txt")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(sents) + "\n")
        long_paths[part] = path

    # ---- corpus court temoin : fenetres de 5 a 12 mots prises dans le meme
    # texte, sans respecter les frontieres de phrase (coupe au milieu).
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
        path = os.path.join(OUT, "s1_short", f"{part}.txt")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(wins) + "\n")
        short_bucket[part] = wins

    # ---- statistiques comparees
    def stats(lines: list[str], raw_text_chars: int | None = None) -> dict:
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
                sum(len(x) for x, l in zip(lines, lens) if SENT_START.match(x) and SENT_END.search(x)) / max(1, chars), 4),
            "part_lignes_terminees_ponctuation": round(
                sum(1 for x in lines if SENT_END.search(x)) / max(1, len(lines)), 4),
        }

    report = {"livres": per_book, "corpus": {}}
    rows = []
    for name, data in (("s1_long", bucket), ("s1_short", short_bucket)):
        st = {}
        for part in ("train", "val", "test"):
            st[part] = stats(data[part])
            rows.append({"corpus": name, "partie": part, **st[part]})
        st["total"] = stats(data["train"] + data["val"] + data["test"])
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

    csv_path = os.path.join(RES, "s1_corpus_stats.csv")
    fields = ["corpus", "partie", "lignes", "caracteres", "mots", "types",
              "type_token_ratio", "longueur_moyenne_mots", "longueur_ecart_type_mots",
              "longueur_min_mots", "longueur_max_mots", "part_phrases_completes",
              "part_caracteres_dans_phrases_completes",
              "part_lignes_terminees_ponctuation", "oeuvre", "auteur", "gutenberg_id"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, restval="", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    with open(os.path.join(RES, "s1_corpus_stats.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    L, S = report["corpus"]["s1_long"], report["corpus"]["s1_short"]
    print()
    print(f"{'':10s} {'lignes':>8s} {'caract.':>10s} {'mots/ligne':>11s} {'types':>7s} "
          f"{'TTT':>7s} {'compl.':>7s} {'ponct.':>7s}")
    for name, st in (("long", L), ("court", S)):
        for part in ("train", "val", "test", "total"):
            r = st[part]
            print(f"{name+'/'+part:10s} {r['lignes']:8d} {r['caracteres']:10d} "
                  f"{r['longueur_moyenne_mots']:11.2f} {r['types']:7d} "
                  f"{r['type_token_ratio']:7.4f} {r['part_phrases_completes']:7.3f} "
                  f"{r['part_lignes_terminees_ponctuation']:7.3f}")
    print(f"\nCSV   -> {os.path.relpath(csv_path, ROOT)}")
    print(f"JSON  -> results/s1_corpus_stats.json")
    print(f"corpus long train = {L['train']['caracteres']} caracteres, "
          f"val = {L['val']['caracteres']}, test = {L['test']['caracteres']}")


if __name__ == "__main__":
    main()
