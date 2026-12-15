"""Cross-test corpus: 3,000,000 chars of French + BPE 1024 (reproduction of the R1 recipe).

Train books: 5097, 800, 17489, 17989, 12005, 4651.  Val: 4650 (Candide) -- same held-out
book as round 1, so bpc stays comparable across the data change.
"""
import hashlib
import os

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
BUILD = os.path.join(HERE, "..", "build")

TRAIN = [("5097", "Vingt mille lieues sous les mers"), ("800", "Le tour du monde en quatre-vingts jours"),
         ("17489", "Les miserables I"), ("17989", "Le comte de Monte-Cristo I"),
         ("12005", "Les chants de Maldoror"), ("4651", "L'Ingenu")]
VAL = ("4650", "Candide")
N_TRAIN = 3_000_000


def strip(raw: bytes) -> str:
    t = raw.decode("utf-8", errors="replace").replace("\r\n", "\n")
    a = t.find("*** START OF THE PROJECT GUTENBERG EBOOK")
    if a != -1:
        t = t[t.find("\n", a) + 1:]
    b = t.find("*** END OF THE PROJECT GUTENBERG EBOOK")
    if b != -1:
        t = t[:b]
    return t


def main():
    os.makedirs(BUILD, exist_ok=True)
    lines, chunks = [], []
    for bid, title in TRAIN:
        raw = open(os.path.join(DATA, f"g{bid}.txt"), "rb").read() if os.path.exists(os.path.join(DATA, f"g{bid}.txt")) else open(os.path.join(DATA, f"b{bid}.txt"), "rb").read()
        chunks.append(strip(raw))
        lines.append(f"train {bid} {hashlib.sha256(raw).hexdigest()} {title}")
    vraw = open(os.path.join(DATA, f"g{VAL[0]}.txt"), "rb").read()
    lines.append(f"val {VAL[0]} {hashlib.sha256(vraw).hexdigest()} {VAL[1]}")
    train = "".join(chunks)
    train = train[:N_TRAIN]
    val = strip(vraw)[:100_000]
    tb, vb = train.encode(), val.encode()
    open(os.path.join(BUILD, "train3m.txt"), "w").write(train)
    open(os.path.join(BUILD, "val3m.txt"), "w").write(val)
    lines.append(f"train3m.txt chars={len(train)} bytes={len(tb)} sha256={hashlib.sha256(tb).hexdigest()}")
    lines.append(f"val3m.txt chars={len(val)} bytes={len(vb)} sha256={hashlib.sha256(vb).hexdigest()}")
    with open(os.path.join(BUILD, "SHA256SUMS_3m.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
