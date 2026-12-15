"""E20 — build the long full-sentence training corpus and its BPE stream.

The existing short corpus (``e14_filtered_train.txt``) has 9 402 sentences of
5--12 words.  This script rebuilds a long corpus from the *training* side of
corpus2: every sentence is kept whole, punctuation is kept, no word is cut,
and exact duplicate sentences are removed once.

Units: complete sentences with 10--60 words.  The 10-word floor removes short
fragments; a few Gutenberg metadata lines still pass.  The 60-word ceiling
avoids runaway paragraphs.  The validation split and the frozen test are not
touched.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch

from experiments.e11_ablation import load_inputs
from pulse.corpus import load_corpus, tokenize_words
from pulse.tokenizer import TokenizedCorpus

ROOT = Path("data/corpus2")
OUT_TEXT = ROOT / "e20_long_train.txt"
OUT_TOK = ROOT / "e20_long_tok.pt"
OUT_JSON = Path("results/e20_corpus.json")
MIN_WORDS = 10
MAX_WORDS = 60


def build_long_sentences(corpus) -> tuple[str, dict]:
    sentences: list[str] = []
    seen: set[str] = set()
    total = duplicates = 0
    for raw in re.split(r"(?<=[.!?])\s+", corpus.train):
        sentence = " ".join(raw.split())
        if not sentence:
            continue
        total += 1
        words = tokenize_words(sentence)
        if not (MIN_WORDS <= len(words) <= MAX_WORDS):
            continue
        if sentence in seen:
            duplicates += 1
            continue
        seen.add(sentence)
        sentences.append(sentence)
    text = "\n".join(sentences)
    return text, {
        "sentences_seen": total,
        "sentences_kept": len(sentences),
        "duplicates_removed": duplicates,
        "min_words": MIN_WORDS,
        "max_words": MAX_WORDS,
        "characters": len(text),
        "words": sum(len(tokenize_words(s)) for s in sentences),
        "source": "data/corpus2/train.txt",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-only", action="store_true")
    args = parser.parse_args()
    corpus = load_corpus(ROOT)
    text, stats = build_long_sentences(corpus)
    OUT_TEXT.write_text(text, encoding="ascii")
    if args.build_only:
        print(json.dumps(stats, indent=2))
        return 0
    tok, original = load_inputs("bpe1024")
    ids, lens = tok.encode_with_lengths(text)
    data = TokenizedCorpus(
        name="e20_long",
        train_ids=torch.tensor(ids, dtype=torch.long),
        val_ids=original.val_ids,
        train_lens=torch.tensor(lens, dtype=torch.long),
        val_lens=original.val_lens,
        vocab_size=1024,
    )
    data.save(OUT_TOK)
    current_tokens = int(original.train_ids.numel())
    stats.update({"tokens": len(ids), "current_tokens": current_tokens,
                  "token_fraction": len(ids) / current_tokens,
                  "epochs_at_2800": 2_867_200 / len(ids),
                  "control_epochs_at_2800": 2_867_200 / current_tokens,
                  "tokenizer": "bpe1024",
                  "text_path": str(OUT_TEXT), "tokenized_path": str(OUT_TOK),
                  "first": text.splitlines()[:3]})
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
