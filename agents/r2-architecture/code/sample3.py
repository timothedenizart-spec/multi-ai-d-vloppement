"""Tour 3: sample the fixed 30-prompt grid (grid30.md) from one checkpoint.

Usage: sample3.py <ckpt.pt> <tag> [raw|ema]
Writes samples/grid30_<tag>.txt, .json and a CSV with the automatic columns and an empty
"correct_french" column that is filled by hand, one sample at a time.
Generation: 160 chars, T=0.7, the prompt is the context.
"""
import collections
import csv
import json
import os
import re
import sys

import torch
import torch.nn.functional as F

import architecture as A

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
BUILD = os.path.join(ROOT, "build")
CKPT = os.path.join(ROOT, "ckpt_t3")
OUT = os.path.join(ROOT, "samples")
N_CHARS = 160
TEMP = 0.7

from tokenizers import Tokenizer  # noqa: E402

WORD = re.compile(r"[A-Za-zÀ-ÿœŒ'’-]+")
TRIS = 3


def grid():
    rows = []
    for line in open(os.path.join(ROOT, "grid30.md")):
        m = re.match(r"\|\s*(\d\d)\s*\|\s*(.+?)\s*\|\s*$", line)
        if m:
            n, prompt = int(m.group(1)), m.group(2).replace("\\|", "|")
            if prompt != "amorce":
                rows.append((n, prompt))
    assert len(rows) == 30, len(rows)
    return rows


def main():
    ckpt, tag = sys.argv[1], sys.argv[2]
    which = sys.argv[3] if len(sys.argv) > 3 else "raw"
    torch.manual_seed(1234)
    sd = torch.load(os.path.join(CKPT, ckpt), map_location="cpu")
    name = sd.get("model_name") or ("gru" if ckpt.startswith("gru") else "conv")
    st = sd["model"]
    d = int(st["norm_f.weight"].shape[0])
    n = int(st["head.weight"].shape[0])
    model = A.build(name, d=d, n=n)
    model.load_state_dict(sd[which] if which == "ema" else sd["model"])
    model.eval()
    tok = Tokenizer.from_file(os.path.join(BUILD, "bpe1024_15m.json"))

    os.makedirs(OUT, exist_ok=True)
    recs = []
    for n, prompt in grid():
        seq = tok.encode(prompt).ids
        start = len(seq)
        out = []
        text = ""
        with torch.no_grad():
            while len(text) < N_CHARS:
                x = torch.tensor(seq[-256:], dtype=torch.long)[None]
                logits, _ = model(x)
                probs = F.softmax(logits[0, -1, :] / TEMP, dim=-1)
                nxt = int(torch.multinomial(probs, 1))
                seq.append(nxt)
                out.append(nxt)
                text = tok.decode(out, skip_special_tokens=False)
        text = text.replace("\n", " ").strip()
        words = WORD.findall(text)
        tri = [" ".join(words[j:j + 3]) for j in range(len(words) - 2)]
        rep = any(v > 1 for v in collections.Counter(tri).values()) if tri else False
        recs.append(dict(idx=n, prompt=prompt, gen=text, n_words=len(words),
                         repeat3=rep, len_chars=len(text)))

    # a real word = seen in the 15 M training text
    train_txt = open(os.path.join(BUILD, "stream15m.txt")).read().lower()
    known = set(WORD.findall(train_txt))
    for r in recs:
        w = [x.lower() for x in WORD.findall(r["gen"])]
        r["unknown_words"] = sorted({x for x in w if x not in known and len(x) > 1})

    with open(os.path.join(OUT, f"grid30_{tag}.txt"), "w") as f:
        for r in recs:
            f.write(f"#{r['idx']:02d} words={r['n_words']} repeat3={r['repeat3']} "
                    f"unknown={r['unknown_words']}\n  amorce: {r['prompt']}\n  gen   : {r['gen']}\n\n")
    json.dump(recs, open(os.path.join(OUT, f"grid30_{tag}.json"), "w"), indent=1, ensure_ascii=False)
    with open(os.path.join(OUT, f"grid30_{tag}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["idx", "prompt", "gen", "n_words", "repeat3", "unknown_words", "correct_french"])
        for r in recs:
            w.writerow([r["idx"], r["prompt"], r["gen"], r["n_words"], r["repeat3"],
                        "|".join(r["unknown_words"]), ""])
    print(f"{tag}: 30 samples, >=4 words {sum(r['n_words'] >= 4 for r in recs)}/30, "
          f"repeat3 {sum(r['repeat3'] for r in recs)}/30, "
          f"no unknown {sum(not r['unknown_words'] for r in recs)}/30")


if __name__ == "__main__":
    main()
