"""Build the E9 held-out sentence test set from validation books only.

The corpus split is by book, so every sentence in ``val.txt`` is from a book
whose training part is disjoint.  We still check that no selected sentence is a
substring of the training text.  The initial set was fixed before the first
E9 evaluation; two fragments were removed after audit and the final set was
re-evaluated.  It is never used for training or early stopping.
"""

from __future__ import annotations

import csv
import hashlib
import re
from pathlib import Path

from pulse.corpus import load_corpus, tokenize_words

ROOT = Path("data/corpus2")
OUT = ROOT / "test_phrases.csv"


def main() -> int:
    corpus = load_corpus(ROOT)
    candidates: list[str] = []
    seen: set[str] = set()
    for raw in re.split(r"(?<=[.!?])\s+|\n+", corpus.val):
        text = raw.strip()
        if not text or text in seen:
            continue
        if "?" in text or "!" in text or '"' in text:
            continue
        if text.count(",") > 1 or text.endswith(","):
            continue
        if text.startswith("fit "):
            continue
        if text.startswith(("dissertation", "chapitre", "point de", "dire que", "c'est plus")):
            continue
        if "chapitre" in text or text.endswith(" mr."):
            continue
        words = tokenize_words(text)
        if not 6 <= len(words) <= 12:
            continue
        if not 30 <= len(text) <= 100:
            continue
        if text in corpus.train:
            continue
        seen.add(text)
        candidates.append(text)
    if len(candidates) < 24:
        raise SystemExit(f"only {len(candidates)} candidates")
    step = max(1, len(candidates) // 24)
    selected = candidates[::step][:24]
    if len(selected) < 24:
        selected = candidates[:24]
    with OUT.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["id", "text", "words", "chars", "held_out"])
        writer.writeheader()
        for i, text in enumerate(selected, 1):
            writer.writerow({
                "id": i,
                "text": text,
                "words": len(tokenize_words(text)),
                "chars": len(text),
                "held_out": "validation books",
            })
    digest = hashlib.sha256(OUT.read_bytes()).hexdigest()
    (ROOT / "test_phrases.sha256").write_text(f"{digest}  test_phrases.csv\n", encoding="utf-8")
    print(f"{len(selected)} phrases -> {OUT} | sha256 {digest}")
    for row in selected[:5]:
        print("-", row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
