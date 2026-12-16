"""Construit work/e10_tok.pt depuis work/train.txt et work/val.txt avec le BPE socle-e1."""
from __future__ import annotations

from pathlib import Path

from common import ROOT
from pulse.tokenizer import TokenizedCorpus


def main() -> int:
    from pulse.tokenizer import BPETokenizer, BPECharFallback
    bpe = BPETokenizer.load(ROOT / "assets" / "e10_bpe1024.json")
    tok = BPECharFallback.load(ROOT / "assets" / "e10_bpe1024_oov.json", bpe)
    train_text = (ROOT / "work" / "train.txt").read_text(encoding="utf-8")
    val_text = (ROOT / "work" / "val.txt").read_text(encoding="utf-8")
    train_ids, train_lens = tok.encode_with_lengths(train_text)
    val_ids, val_lens = tok.encode_with_lengths(val_text)
    data = TokenizedCorpus(
        name="bpe1024_oov", train_ids=train_ids, val_ids=val_ids,
        train_lens=train_lens, val_lens=val_lens, vocab_size=bpe.vocab_size,
    )
    out = ROOT / "work" / "e10_tok.pt"
    data.save(out)
    print(f"écrit {out}: train {len(train_ids)} tokens, val {len(val_ids)} tokens")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
