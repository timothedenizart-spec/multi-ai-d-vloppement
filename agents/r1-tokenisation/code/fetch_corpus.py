"""Telecharge un corpus francais Project Gutenberg et ecrit le manifeste SHA-256.

Usage: python3 fetch_corpus.py
Sortie: corpus/<id>.txt, corpus/manifest.csv
"""
import csv
import hashlib
import os
import re
import sys
import unicodedata
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "corpus")

# train pool (romans francais, auteurs differents)
TRAIN_IDS = [
    5154, 5250, 5711, 6470, 6497,          # Zola
    796, 798, 797,                          # Stendhal
    14155, 14157, 12065,                    # Flaubert
    11049, 24217,                           # Balzac
    799, 800, 4791, 4717,                   # Verne
    10746, 11131, 11450, 10775,             # Maupassant
    10687, 11770,                           # Daudet
    5423, 6994, 6838,                       # Hugo
    4785, 11035,                            # Loti
    4650,                                   # Voltaire
    12338, 12367,                           # G. Sand
    1910,
    7770,
    12666,
    3456,
    4548,
    6558,
    14288,
    10053,
    12726,
    5105,
    41211,
    7263,
    11199,
    12949,
    10385,
    10678,
    10953,
    10289,
    10346,
    10384,
    10682,
    10685,
    10689,
    10697,
    10061,
    11132,
    8186,
    8453,
    8454,
    2419,
    5104,
    6319,
    11766,
]
# livres de validation : jamais dans l'entrainement
VALID_IDS = [17489, 17490, 17089, 10982]

START = re.compile(r"\*\*\*\s*START OF[^\n]*\*\*\*", re.I)
END = re.compile(r"\*\*\*\s*END OF[^\n]*\*\*\*", re.I)


def clean(raw: str) -> str:
    s = raw.replace("\r\n", "\n").replace("\r", "\n")
    s = unicodedata.normalize("NFC", s)
    m = START.search(s)
    if m:
        s = s[m.end():]
    m = END.search(s)
    if m:
        s = s[:m.start()]
    s = s.replace("\ufeff", "").replace("\xa0", " ")
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip() + "\n"


def get(i):
    url = f"https://www.gutenberg.org/cache/epub/{i}/pg{i}.txt"
    req = urllib.request.Request(url, headers={"User-Agent": "pulse-tokexp/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read().decode("utf-8", errors="replace")


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for split, ids in (("train", TRAIN_IDS), ("valid", VALID_IDS)):
        for i in ids:
            p = os.path.join(OUT, f"{i}.txt")
            if os.path.exists(p):
                txt = open(p, encoding="utf-8").read()
            else:
                try:
                    txt = clean(get(i))
                except Exception as e:  # noqa: BLE001
                    print(f"{i} FAIL {e}", file=sys.stderr)
                    continue
                open(p, "w", encoding="utf-8").write(txt)
            h = hashlib.sha256(txt.encode()).hexdigest()
            rows.append((i, split, len(txt), h))
            print(f"{i:6d} {split:5s} {len(txt):9d} chars  {h[:16]}")
    with open(os.path.join(OUT, "manifest.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["text_id", "split", "chars", "sha256"])
        w.writerows(rows)
    print("train chars", sum(r[2] for r in rows if r[1] == "train"))
    print("valid chars", sum(r[2] for r in rows if r[1] == "valid"))


if __name__ == "__main__":
    main()
