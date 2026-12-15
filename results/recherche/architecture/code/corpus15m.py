"""Corpus for tour 3: one 15 M char French stream, and its 10 M / 3 M prefixes.

Val is always Candide (held out, never in the stream). BPE 1024 is trained once on the 15 M
stream and used for all three sizes, so the only change between 3/10/15 M is the volume.
"""
import csv
import hashlib
import json
import os
import urllib.request

import numpy as np
from tokenizers import Tokenizer, models, pre_tokenizers, trainers, decoders

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
DATA = os.path.join(ROOT, "data")
BUILD = os.path.join(ROOT, "build")
CATALOG = "/tmp/pg.csv"
TARGET = 15_000_000
VAL_ID = "4650"          # Candide, held out
SKIP = {"4650"}


def strip(raw: bytes) -> str:
    t = raw.decode("utf-8", errors="replace").replace("\r\n", "\n")
    a = t.find("*** START OF THE PROJECT GUTENBERG EBOOK")
    if a != -1:
        t = t[t.find("\n", a) + 1:]
    b = t.find("*** END OF THE PROJECT GUTENBERG EBOOK")
    if b != -1:
        t = t[:b]
    return t


def french_ids(limit=400):
    ids = []
    with open(CATALOG, newline="", encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            if row.get("Language", "").strip() != "fr":
                continue
            if row.get("Type", "Text") != "Text":
                continue
            ids.append(row["Text#"])
            if len(ids) >= limit:
                break
    return ids


def main():
    os.makedirs(BUILD, exist_ok=True)
    os.makedirs(DATA, exist_ok=True)
    have = {}
    for name in os.listdir(DATA):
        if name.startswith(("g", "b")) and name.endswith(".txt"):
            have[name[1:-4]] = os.path.join(DATA, name)

    parts, lines = [], []
    total = 0
    for bid in french_ids():
        if bid in SKIP:
            continue
        path = have.get(bid, os.path.join(DATA, f"g{bid}.txt"))
        if not os.path.exists(path):
            url = f"https://www.gutenberg.org/cache/epub/{bid}/pg{bid}.txt"
            try:
                with urllib.request.urlopen(url, timeout=25) as r:
                    raw = r.read()
            except Exception as e:
                print("skip", bid, type(e).__name__)
                continue
            open(path, "wb").write(raw)
        else:
            raw = open(path, "rb").read()
        txt = strip(raw)
        if len(txt) < 50_000:
            continue
        parts.append(txt)
        lines.append(f"{bid} {hashlib.sha256(raw).hexdigest()} {len(txt)}")
        total += len(txt)
        print(f"{bid} +{len(txt):>8d} total={total:>9d}", flush=True)
        if total >= TARGET + 1_000_000:
            break

    stream = "".join(parts)[:TARGET]
    val = strip(open(os.path.join(DATA, f"g{VAL_ID}.txt"), "rb").read())[:100_000]
    for name, text in (("stream15m", stream), ("stream10m", stream[:10_000_000]),
                       ("stream3m", stream[:3_000_000]), ("val", val)):
        open(os.path.join(BUILD, f"{name}.txt"), "w").write(text)

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator([stream[i:i + 200_000] for i in range(0, len(stream), 200_000)],
                            trainer=trainers.BpeTrainer(vocab_size=1024, show_progress=False,
                                                        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                                        special_tokens=[]))
    tok.save(os.path.join(BUILD, "bpe1024_15m.json"))

    info = {}
    for name in ("stream15m", "stream10m", "stream3m", "val"):
        text = open(os.path.join(BUILD, f"{name}.txt")).read()
        ids = []
        for i in range(0, len(text), 200_000):
            ids.extend(tok.encode(text[i:i + 200_000]).ids)
        arr = np.array(ids, dtype=np.uint16)
        arr.tofile(os.path.join(BUILD, f"{name}_bpe.bin"))
        info[name] = dict(tokens=int(arr.size), chars=len(text), chars_per_token=len(text) / arr.size,
                          sha256=hashlib.sha256(text.encode()).hexdigest())
        print(name, info[name])

    with open(os.path.join(BUILD, "SHA256SUMS_15m.txt"), "w") as f:
        f.write("source books (id sha256 chars)\n" + "\n".join(lines) + "\n\nsplits\n" +
                json.dumps(info, indent=1) + "\n")
    json.dump(info, open(os.path.join(BUILD, "splits_15m.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
