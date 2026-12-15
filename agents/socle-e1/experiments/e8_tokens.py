"""Build the E8 tokenizers and token-id arrays from the cleaned large corpus.

Run once; the training experiment reloads the arrays.  The BPE merge list is
learned on ``train.txt`` only, never on validation text.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from pulse.corpus import load_corpus
from pulse.tokenizer import BPETokenizer, TokenizedCorpus, WordTokenizer


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="data/corpus2")
    parser.add_argument("--bpe", type=int, default=4000)
    parser.add_argument("--words", type=int, default=8000)
    args = parser.parse_args()
    root = Path(args.root)
    started = time.time()
    corpus = load_corpus(root)
    print(
        f"corpus: {corpus.stats['characters']} chars | "
        f"train {corpus.train_stats['characters']} | val {corpus.val_stats['characters']}",
        flush=True,
    )

    bpe_path = root / "bpe.json"
    if bpe_path.exists():
        bpe = BPETokenizer.load(bpe_path)
        print(f"loaded BPE: {len(bpe.tokens)} tokens", flush=True)
    else:
        bpe = BPETokenizer(args.bpe).fit(corpus.train, verbose=True)
        bpe.save(bpe_path)
        print(f"BPE: {len(bpe.tokens)} tokens -> {bpe_path}", flush=True)

    word_path = root / "words.json"
    if word_path.exists():
        word = WordTokenizer.load(word_path)
        print(f"loaded words: {len(word.tokens)} tokens", flush=True)
    else:
        word = WordTokenizer(args.words).fit(corpus.train, verbose=True)
        word.save(word_path)
        print(f"words: {len(word.tokens)} tokens -> {word_path}", flush=True)

    for name, tok in (("bpe", bpe), ("word", word)):
        out = root / f"tok_{name}.pt"
        if out.exists():
            data = TokenizedCorpus.load(out)
            print(f"loaded {name}: {data.train_ids.numel()} train tokens / "
                  f"{data.val_ids.numel()} val tokens", flush=True)
            continue
        t0 = time.time()
        train_ids, train_lens = tok.encode_with_lengths(corpus.train)
        print(f"{name}: train encoded {len(train_ids)} tokens in {time.time()-t0:.1f}s", flush=True)
        t0 = time.time()
        val_ids, val_lens = tok.encode_with_lengths(corpus.val)
        print(f"{name}: val encoded {len(val_ids)} tokens in {time.time()-t0:.1f}s", flush=True)
        data = TokenizedCorpus(
            name=name,
            train_ids=train_ids,
            val_ids=val_ids,
            train_lens=train_lens,
            val_lens=val_lens,
            vocab_size=len(tok.tokens),
        )
        data.save(out)
        print(f"{name}: saved {out} | train/char {len(train_ids)/len(corpus.train):.3f} | "
              f"val/char {len(val_ids)/len(corpus.val):.3f}", flush=True)
    print(f"done in {time.time()-started:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
