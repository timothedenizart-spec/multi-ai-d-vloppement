"""Build the E10 tokenizer (BPE 1 024) and token arrays.

The 4 000-token BPE learned in E9 is truncated to its first 1 024 entries.  This
is the same merge ranking, just stopped earlier; no new corpus is seen.  Words
absent from the E10 training text still use the explicit character fallback.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

import torch

from pulse.corpus import corpus_trigrams, load_corpus, tokenize_words
from pulse.tokenizer import BPETokenizer, BPECharFallback, TokenizedCorpus

ROOT = Path("data/corpus2")
RESULTS = Path("results")
VOCAB = 1024


def truncated_bpe() -> BPETokenizer:
    source = BPETokenizer.load(ROOT / "bpe.json")
    bpe = BPETokenizer(VOCAB)
    bpe.tokens = source.tokens[:VOCAB]
    bpe.merges = source.merges[: VOCAB - 33]
    assert len(bpe.merges) == VOCAB - 33
    assert all(row[2] < VOCAB for row in bpe.merges)
    bpe.ranks = {(a, b): i for i, (a, b, _) in enumerate(bpe.merges)}
    bpe._cache.clear()
    return bpe


def main() -> int:
    corpus = load_corpus(ROOT)
    bpe = truncated_bpe()
    bpe.save(ROOT / "e10_bpe1024.json")
    known = sorted(set(re.findall(r"[a-z]+", corpus.train)))
    fallback = BPECharFallback(bpe, known)
    fallback.save(ROOT / "e10_bpe1024_oov.json")
    print(f"BPE {bpe.vocab_size} | known words {len(known)}", flush=True)

    arrays = {}
    for split, text in (("train", corpus.train), ("val", corpus.val)):
        ids, lens = fallback.encode_with_lengths(text)
        stats = fallback.oov_stats(text)
        arrays[split] = (ids, lens)
        print(f"{split}: {len(ids)} tokens / {len(text)} chars | "
              f"OOV {stats['oov_words']}/{stats['words']} "
              f"({stats['oov_word_rate']:.4%}) | chars {stats['oov_chars']}", flush=True)
    TokenizedCorpus(
        name="bpe1024_oov",
        train_ids=arrays["train"][0], val_ids=arrays["val"][0],
        train_lens=arrays["train"][1], val_lens=arrays["val"][1],
        vocab_size=bpe.vocab_size,
    ).save(ROOT / "e10_tok.pt")

    rows = list(csv.DictReader((ROOT / "e10_test_phrases.csv").open(encoding="utf-8")))
    test_text = "\n".join(row["text"] for row in rows)
    test_ids, test_lens = fallback.encode_with_lengths(test_text)
    test_stats = fallback.oov_stats(test_text)
    train_trigrams = corpus_trigrams(corpus.train)
    hits = total = 0
    for row in rows:
        words = tokenize_words(row["text"])
        for gram in zip(words, words[1:], words[2:]):
            total += 1
            hits += int(gram in train_trigrams)
    test_sha = hashlib.sha256((ROOT / "e10_test_phrases.csv").read_bytes()).hexdigest()
    payload = {
        "vocab": VOCAB,
        "known_words": len(known),
        "train_chars": len(corpus.train),
        "val_chars": len(corpus.val),
        "train_tokens": len(arrays["train"][0]),
        "val_tokens": len(arrays["val"][0]),
        "train_token_per_char": len(arrays["train"][0]) / len(corpus.train),
        "val_token_per_char": len(arrays["val"][0]) / len(corpus.val),
        "val_oov_words": fallback.oov_stats(corpus.val)["oov_words"],
        "val_oov_chars": fallback.oov_stats(corpus.val)["oov_chars"],
        "val_oov_rate": fallback.oov_stats(corpus.val)["oov_word_rate"],
        "test_chars": len(test_text),
        "test_tokens": len(test_ids),
        "test_oov_words": test_stats["oov_words"],
        "test_oov_chars": test_stats["oov_chars"],
        "test_oov_rate": test_stats["oov_word_rate"],
        "test_trigram_hits": hits,
        "test_trigrams": total,
        "test_trigram_rate": hits / total if total else 0.0,
        "test_sha256": test_sha,
    }
    (RESULTS / "e10_data.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
