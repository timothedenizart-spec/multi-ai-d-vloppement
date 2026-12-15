"""E14 — prefix vs cold-start decoding on the best long checkpoint.

No training.  The checkpoint is E13 current_120 (BPE 1 024, d_model=16).
Four modes: prefix-greedy, prefix-sample (T=0.7, top-k=40), cold-greedy,
cold-sample.  The prefix is 4 real words; B is counted on the continuation
only, never on the given prefix.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import torch
import torch.nn.functional as F

from pulse.corpus import corpus_trigrams, load_corpus, load_dictionary, tokenize_words
from pulse.langue import LangueConfig, build_model, sample_metrics
from pulse.tokenizer import BPETokenizer, BPECharFallback

ROOT = Path("data/corpus2")
RESULTS = Path("results")
SAMPLES = RESULTS / "e14_decode"
CKPT = RESULTS / "e13_runs/s0/current_120.pt"
TEST = ROOT / "e10_test_phrases.csv"
SHA = "1153f2ff98ed8f64e2b2c0ebefd2359f1995375073cc822156272049315b5c30"


def load_model():
    data = torch.load(CKPT, map_location="cpu", weights_only=False)
    cfg = LangueConfig.from_dict(data["cfg"])
    model = build_model(cfg)
    model.load_state_dict(data["model"])
    model.eval()
    bpe = BPETokenizer.load(ROOT / "e10_bpe1024.json")
    tok = BPECharFallback.load(ROOT / "e10_bpe1024_oov.json", bpe)
    return model, tok, cfg


def prefixes() -> list[str]:
    corpus = load_corpus(ROOT)
    out, seen = [], set()
    for sentence in re.split(r"(?<=[.!?])\s+", corpus.train):
        words = tokenize_words(sentence)
        if len(words) < 4:
            continue
        p = " ".join(words[:4])
        if p not in seen:
            seen.add(p)
            out.append(p)
        if len(out) == 30:
            break
    if len(out) != 30:
        raise SystemExit(f"need 30 prefixes, got {len(out)}")
    return out


@torch.no_grad()
def generate(model, tok, prompt: str, mode: str, seed: int,
             n_chars: int = 120, max_new_tokens: int = 600) -> str:
    ids = list(tok.encode(prompt))
    if not ids:
        raise ValueError("empty prompt")
    seq = torch.tensor([ids], dtype=torch.long)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    for _ in range(max_new_tokens):
        logits = model(seq[:, -128:])["logits"][:, -1].float()
        if mode == "greedy":
            nxt = logits.argmax(dim=-1, keepdim=True)
        elif mode == "sample":
            values, indices = torch.topk(logits, 40, dim=-1)
            probs = torch.softmax(values / 0.7, dim=-1)
            pick = torch.multinomial(probs, num_samples=1, generator=gen)
            nxt = indices.gather(-1, pick)
        else:
            raise ValueError(mode)
        seq = torch.cat([seq, nxt], dim=1)
        if len(tok.decode(seq[0].tolist())) >= len(prompt) + n_chars:
            break
    full = tok.decode(seq[0].tolist())
    if not full.startswith(prompt):
        raise ValueError("decoded text does not keep the prompt")
    return full[len(prompt):]


def main() -> int:
    SAMPLES.mkdir(parents=True, exist_ok=True)
    model, tok, cfg = load_model()
    corpus = load_corpus(ROOT)
    dictionary = load_dictionary("data/corpus/dictionnaire.txt")
    trigrams = corpus_trigrams(corpus.train)
    prefix_prompts = prefixes()
    rows = []
    for kind, prompts in (("prefix", prefix_prompts), ("cold", ["il"] * 30)):
        for mode in ("greedy", "sample"):
            texts = []
            for i, prompt in enumerate(prompts):
                continuation = generate(model, tok, prompt, mode, seed=100 + i)
                texts.append(continuation)
                m = sample_metrics([continuation], dictionary, trigrams, unknown_marker="?")
                rows.append({
                    "kind": kind, "mode": mode, "sample": i + 1,
                    "prompt": prompt, "continuation": continuation,
                    "word_validity": round(m["word_validity"], 6),
                    "trigram_hit_rate": round(m["trigram_hit_rate"], 6),
                    "sentence_rate": round(m["sentence_rate"], 6),
                })
            path = SAMPLES / f"{kind}_{mode}.txt"
            path.write_text("\n".join(f"{i:02d}. {t}" for i, t in enumerate(texts, 1)),
                            encoding="utf-8")
            print(f"{kind}_{mode}: {len(texts)} continuations", flush=True)
    with (RESULTS / "e14_decode_samples.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (RESULTS / "e14_decode_meta.json").write_text(json.dumps({
        "checkpoint": str(CKPT), "cfg": cfg.to_dict(), "test_sha": SHA,
        "n_chars": 120, "top_k": 40, "temperature": 0.7,
        "prefix_words": 4, "b_counts_continuation_only": True,
    }, indent=2), encoding="utf-8")
    print(f"wrote {len(rows)} rows", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
