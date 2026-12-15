#!/usr/bin/env python3
"""3 M-char French corpus for the tokenisation cross-check (round 2).

train: 3 000 000 chars, val: 100 000 chars (same val book as round 1), split by book.
Writes plain text files + SHA-256.
"""
import hashlib, os, re, sys, unicodedata

SRC = [
    ("/tmp/g4650.txt", "Candide"),
    ("/tmp/g17489.txt", "Les miserables T1"),
    ("/tmp/g14287.txt", "L'ile mysterieuse"),
    ("/tmp/f5097.txt", "Vingt mille lieues sous les mers"),
    ("/tmp/f14155.txt", "Madame Bovary"),
]
VAL = ("/tmp/h800.txt", "Le tour du monde en quatre-vingts jours")


def clean(path):
    raw = open(path, "rb").read().decode("utf-8", errors="replace")
    m = re.search(r"\*\*\*\s*START OF (THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", raw, re.I)
    if m:
        raw = raw[m.end():]
    m = re.search(r"\*\*\*\s*END OF (THE|THIS) PROJECT GUTENBERG EBOOK", raw, re.I)
    if m:
        raw = raw[:m.start()]
    raw = raw.replace("\r\n", "\n").replace("\r", "\n")
    raw = unicodedata.normalize("NFC", raw)
    raw = re.sub(r"[ \t]+\n", "\n", raw)
    raw = re.sub(r"\n{3,}", "\n\n", raw)
    return raw


def main(outdir="data3"):
    os.makedirs(outdir, exist_ok=True)
    parts, total = [], 0
    for path, name in SRC:
        t = clean(path)
        take = min(len(t), 3_000_000 - total)
        if take <= 0:
            break
        parts.append(t[:take])
        total += take
        print(f"train <- {name}: {take} chars")
        if total >= 3_000_000:
            break
    tr = "".join(parts)
    va = clean(VAL[0])[:100_000]
    assert len(tr) == 3_000_000 and len(va) == 100_000, (len(tr), len(va))
    for name, txt in (("train.txt", tr), ("val.txt", va)):
        b = txt.encode("utf-8")
        p = os.path.join(outdir, name)
        open(p, "wb").write(b)
        print(f"{p} {len(b)} bytes sha256={hashlib.sha256(b).hexdigest()}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data3")
