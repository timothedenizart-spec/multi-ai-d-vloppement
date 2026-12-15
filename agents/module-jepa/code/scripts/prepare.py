"""Build tokenizer + token arrays once, so every arm sees exactly the same data."""

import glob
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np

from pulse.data import clean_gutenberg, encode_split, split_text
from pulse.tokenizer import BPETokenizer

ROOT = os.path.join(os.path.dirname(__file__), "..")
CORPUS = os.path.join(ROOT, "data", "corpus")
OUT = os.path.join(ROOT, "data", "prepared")


def main(vocab_size=512, tokenizer_sample=400_000):
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    files = sorted(glob.glob(os.path.join(CORPUS, "*.txt")))
    if not files:
        raise SystemExit("no corpus: run scripts/fetch_corpus.py first")
    parts, used = [], []
    for path in files:
        with open(path, encoding="utf-8", errors="replace") as f:
            text = clean_gutenberg(f.read())
        if len(text) < 40_000:
            continue
        parts.append(text)
        used.append(os.path.basename(path))
    full = "\n\n".join(parts)
    train_text, val_text, test_text = split_text(full)
    print(f"corpus {len(full)/1e6:.2f} M chars, {len(used)} books -> "
          f"train {len(train_text)/1e6:.2f} / val {len(val_text)/1e6:.2f} / test {len(test_text)/1e6:.2f}")

    tok = BPETokenizer.train(train_text[:tokenizer_sample], vocab_size=vocab_size)
    tok.save(os.path.join(OUT, "tokenizer.json"))
    print(f"tokenizer vocab {tok.vocab_size} ({len(tok.merges)} merges)")

    meta = {"vocab_size": tok.vocab_size, "books": used,
            "chars_per_token": {}, "n_chars": {}, "n_tokens": {}}
    for name, text in (("train", train_text), ("val", val_text), ("test", test_text)):
        ids = encode_split(tok, text)
        np.save(os.path.join(OUT, f"{name}_tokens.npy"), ids)
        with open(os.path.join(OUT, f"{name}_text.txt"), "w", encoding="utf-8") as f:
            f.write(text)
        meta["n_chars"][name] = len(text)
        meta["n_tokens"][name] = int(len(ids))
        meta["chars_per_token"][name] = len(text) / len(ids)
        print(f"{name}: {len(ids)} tokens, {len(text)/len(ids):.3f} chars/token")
    meta["val_text_path"] = os.path.join(OUT, "val_text.txt")
    meta["test_text_path"] = os.path.join(OUT, "test_text.txt")
    with open(os.path.join(OUT, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    # round-trip check on a slice
    rt = tok.decode(list(encode_split(tok, val_text[:2000])))
    print("roundtrip ok:", rt == val_text[:2000], f"({time.time()-t0:.1f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main(*[int(a) for a in sys.argv[1:]]))
