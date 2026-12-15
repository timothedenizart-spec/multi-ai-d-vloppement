"""E23 — derive sentence-boundary flags for the E10 token streams.

The 4 603 786 train tokens and 527 089 validation tokens are unchanged.  A flag
is set on the first token after sentence-final punctuation or a newline.  The
flags are only used to mask boundary targets and to add the learned boundary
vector; they are not extra vocabulary.
"""

from __future__ import annotations

import bisect
import json
import re
from pathlib import Path

import torch

from experiments.e11_ablation import load_inputs
from pulse.corpus import load_corpus

ROOT = Path("data/corpus2")
OUT = ROOT / "e23_boundaries.pt"


def flags(text: str, lens: torch.Tensor) -> torch.Tensor:
    if int(lens.sum()) != len(text):
        raise RuntimeError(f"length mismatch: {int(lens.sum())} != {len(text)}")
    ends = torch.cumsum(lens, 0).tolist()
    starts = [0]
    for match in re.finditer(r"(?<=[.!?])\s+|\n+", text):
        if match.end() < len(text):
            starts.append(match.end())
    index = sorted({bisect.bisect_right(ends, start) for start in starts})
    index = [i for i in index if i < len(ends)]
    result = torch.zeros(len(ends), dtype=torch.bool)
    result[torch.tensor(index, dtype=torch.long)] = True
    return result


def main() -> int:
    tok, data = load_inputs("bpe1024")
    corpus = load_corpus(ROOT)
    train = flags(corpus.train, data.train_lens)
    val = flags(corpus.val, data.val_lens)
    torch.save({"train": train, "val": val,
                "train_count": int(train.sum()), "val_count": int(val.sum())}, OUT)
    info = {"path": str(OUT), "train_tokens": int(train.numel()),
            "train_boundaries": int(train.sum()),
            "val_tokens": int(val.numel()), "val_boundaries": int(val.sum())}
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
