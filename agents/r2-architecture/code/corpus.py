"""Build the French byte corpus: 1,000,000 chars train (book-split), 100,000 val.

Train books : 5097 (Vingt mille lieues sous les mers) + 800 (Le tour du monde...)
Val  book   : 4650 (Candide)  -- different book, no leak.
"""
import hashlib
import io
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
OUT = os.path.join(HERE, "..", "build")

TRAIN_IDS = [("5097", "Vingt mille lieues sous les mers"), ("800", "Le tour du monde en quatre-vingts jours")]
VAL_ID = ("4650", "Candide")


def strip_gutenberg(raw: bytes) -> str:
    txt = raw.decode("utf-8", errors="replace").replace("\r\n", "\n")
    start = txt.find("*** START OF THE PROJECT GUTENBERG EBOOK")
    if start != -1:
        txt = txt[txt.find("\n", start) + 1:]
    end = txt.find("*** END OF THE PROJECT GUTENBERG EBOOK")
    if end != -1:
        txt = txt[:end]
    return txt


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    lines = []
    train_parts = []
    for bid, title in TRAIN_IDS:
        p = os.path.join(DATA, f"g{bid}.txt")
        raw = open(p, "rb").read()
        txt = strip_gutenberg(raw)
        lines.append(f"train {bid} {sha(raw)} {len(txt)} {title}")
        train_parts.append(txt)
    vp = os.path.join(DATA, f"g{VAL_ID[0]}.txt")
    vraw = open(vp, "rb").read()
    vtxt = strip_gutenberg(vraw)
    lines.append(f"val {VAL_ID[0]} {sha(vraw)} {len(vtxt)} {VAL_ID[1]}")

    train = "".join(train_parts)[:1_000_000]
    val = vtxt[:100_000]
    tb, vb = train.encode("utf-8"), val.encode("utf-8")
    lines.append(f"train.bin {sha(tb)} {len(tb)} bytes")
    lines.append(f"val.bin {sha(vb)} {len(vb)} bytes")
    open(os.path.join(OUT, "train.bin"), "wb").write(tb)
    open(os.path.join(OUT, "val.bin"), "wb").write(vb)
    open(os.path.join(OUT, "SHA256SUMS.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"{len(tb)} train bytes, {len(vb)} val bytes, unique bytes seen: {len(set(tb))}")


if __name__ == "__main__":
    main()
