#!/usr/bin/env python3
"""10 M-char French corpus (round 3). Val = the same 100 000 chars as rounds 1-2
(Tour du monde), and that book is excluded from train.
"""
import hashlib, os, re, sys, unicodedata

SRC = [
    ("/tmp/g4650.txt", "Candide"),
    ("/tmp/g17489.txt", "Les miserables T1"),
    ("/tmp/g14287.txt", "L'ile mysterieuse"),
    ("/tmp/f5097.txt", "Vingt mille lieues"),
    ("/tmp/f14155.txt", "Madame Bovary"),
    ("/tmp/f13951.txt", "Les trois mousquetaires"),
    ("/tmp/f17989.txt", "Monte-Cristo T1"),
    ("/tmp/f17990.txt", "Monte-Cristo T2"),
    ("/tmp/f17991.txt", "Monte-Cristo T3"),
    ("/tmp/f17992.txt", "Monte-Cristo T4"),
    ("/tmp/f17493.txt", "Les miserables T2"),
    ("/tmp/f17494.txt", "Les miserables T3"),
    ("/tmp/f19657.txt", "Notre-Dame de Paris"),
    ("/tmp/f18245.txt", "Contes merveilleux T2"),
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


def main(outdir="data10"):
    os.makedirs(outdir, exist_ok=True)
    parts, total = [], 0
    for path, name in SRC:
        t = clean(path)
        take = min(len(t), 10_000_000 - total)
        if take <= 0:
            break
        parts.append(t[:take])
        total += take
        print(f"train <- {name}: {take} chars")
        if total >= 10_000_000:
            break
    tr = "".join(parts)
    va = clean(VAL[0])[:100_000]
    assert len(tr) == 10_000_000, len(tr)
    assert len(va) == 100_000
    for name, txt in (("train.txt", tr), ("val.txt", va)):
        b = txt.encode("utf-8")
        p = os.path.join(outdir, name)
        open(p, "wb").write(b)
        print(f"{p} {len(b)} bytes sha256={hashlib.sha256(b).hexdigest()}")
    # raw byte copies for the byte model
    os.replace(os.path.join(outdir, "train.txt"), os.path.join(outdir, "train_bytes.bin"))
    os.replace(os.path.join(outdir, "val.txt"), os.path.join(outdir, "val_bytes.bin"))
    for f in ("train_bytes.bin", "val_bytes.bin"):
        p = os.path.join(outdir, f)
        print(f, os.path.getsize(p))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data10")
