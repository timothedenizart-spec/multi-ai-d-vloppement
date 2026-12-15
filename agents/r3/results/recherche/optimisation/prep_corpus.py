#!/usr/bin/env python3
"""Build the fixed corpus for the 'apprendre vite' campaign runs.

train: 1 000 000 chars, val: 100 000 chars, split by book (no leak).
Writes data/train.bin, data/val.bin (raw bytes) + SHA-256 of each.
"""
import hashlib, os, re, sys, unicodedata

SRC = {
    "candide": ("/tmp/g4650.txt", "Candide"),
    "tour_du_monde": ("/tmp/h800.txt", "Le tour du monde en quatre-vingts jours"),
    "ile_mysterieuse": ("/tmp/g14287.txt", "L'ile mysterieuse"),
    "miserables": ("/tmp/g17489.txt", "Les miserables T1"),
}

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

def main(outdir):
    os.makedirs(outdir, exist_ok=True)
    order = ["candide", "miserables", "ile_mysterieuse"]
    tr_parts, tr_bytes = [], 0
    for k in order:
        t = clean(SRC[k][0])
        b = t.encode("utf-8")
        take = min(len(b), 1_000_000 - tr_bytes)
        if take <= 0:
            break
        tr_parts.append(b[:take])
        tr_bytes += take
        print(f"train <- {SRC[k][1]}: {take} bytes (book has {len(b)})")
        if tr_bytes >= 1_000_000:
            break
    tr = b"".join(tr_parts)
    va = clean(SRC["tour_du_monde"][0]).encode("utf-8")[:100_000]
    assert len(tr) == 1_000_000, len(tr)
    assert len(va) == 100_000, len(va)
    for name, blob in (("train.bin", tr), ("val.bin", va)):
        p = os.path.join(outdir, name)
        open(p, "wb").write(blob)
        print(f"{p} {len(blob)} bytes sha256={hashlib.sha256(blob).hexdigest()}")
    print("literal octets non-ascii train:", sum(1 for c in tr if c >= 128))

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data")
