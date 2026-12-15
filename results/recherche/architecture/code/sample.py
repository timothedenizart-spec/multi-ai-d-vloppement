"""Sample the trained conv model at T=0.7 and score the samples.

Rule used for the table: a sample is OK if (a) it is French that a reader accepts, (b) it has
at least 4 words, (c) no phrase repeats 3 times. Unknown words are flagged against the
training vocabulary (words seen at least 3 times in the 1 M char corpus).
"""
import collections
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
CKPT = os.path.join(ROOT, "ckpt")
OUT = os.path.join(ROOT, "samples")
N_SAMPLES = 30
N_CHARS = 160
TEMP = 0.7


def vocab_words():
    txt = open(os.path.join(BUILD, "train.bin"), "rb").read().decode("utf-8", errors="replace").lower()
    c = collections.Counter(re.findall(r"[a-zàâäéèêëîïôöùûüÿçœæ']+", txt))
    return {w for w, n in c.items() if n >= 3}


def main():
    ckpt = sys.argv[1] if len(sys.argv) > 1 else "conv_s0_A10.pt"
    tag = sys.argv[2] if len(sys.argv) > 2 else "conv_1m"
    torch.manual_seed(1234)
    model = A.build("conv")
    state = torch.load(os.path.join(CKPT, ckpt), map_location="cpu")["model"]
    model.load_state_dict(state)
    model.eval()

    val = open(os.path.join(BUILD, "val.bin"), "rb").read()
    known = vocab_words()
    os.makedirs(OUT, exist_ok=True)
    lines = []
    n_ok = 0
    for i in range(N_SAMPLES):
        start = 200 + i * 311
        seed = val[start:start + 64]
        seq = list(seed)
        out = []
        with torch.no_grad():
            for _ in range(N_CHARS):
                x = torch.tensor(seq[-256:], dtype=torch.long)[None]
                logits, _ = model(x)
                probs = F.softmax(logits[0, -1, :] / TEMP, dim=-1)
                nxt = int(torch.multinomial(probs, 1))
                out.append(nxt)
                seq.append(nxt)
        text = bytes(out).decode("utf-8", errors="replace")
        words = re.findall(r"[A-Za-zÀ-ÿœŒ'’-]+", text)
        # repetition: same 3-word sequence twice
        tri = [" ".join(words[j:j + 3]) for j in range(len(words) - 2)]
        rep = any(v > 1 for v in collections.Counter(tri).values()) if tri else False
        unknown = [w for w in words if w.lower() not in known and len(w) > 1]
        rules = (len(words) >= 4, not rep, len(unknown) <= max(2, len(words) // 6))
        lines.append(dict(i=i, seed=seed.decode("utf-8", errors="replace").replace("\n", " "),
                          gen=text.replace("\n", " "), words=len(words), repeat=rep,
                          unknown=unknown[:8], auto_ok=all(rules)))
    with open(os.path.join(OUT, f"samples_{tag}.txt"), "w") as f:
        for r in lines:
            f.write(f"#{r['i']:02d} auto_ok={r['auto_ok']} words={r['words']} repeat={r['repeat']} "
                    f"unknown={r['unknown']}\n  seed: {r['seed']}\n  gen : {r['gen']}\n\n")
    json.dump(lines, open(os.path.join(OUT, f"samples_{tag}.json"), "w"), indent=1, ensure_ascii=False)
    print(f"auto_ok {sum(r['auto_ok'] for r in lines)}/{N_SAMPLES}, "
          f"repeat {sum(r['repeat'] for r in lines)}, "
          f"median words {sorted(r['words'] for r in lines)[N_SAMPLES//2]}")
    for r in lines:
        print(f"#{r['i']:02d} | {r['gen'][:150]}")


if __name__ == "__main__":
    main()
