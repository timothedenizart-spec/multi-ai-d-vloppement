"""Reconstruit le test externe v6 et vérifie son sha256, depuis work/data et les assets locaux.

Adapté de agents/assemblage-v6/src/build_test_ext.py (même sélection déterministe,
mêmes exclusions) pour tourner dans le dossier local pulse-essaim-axone-couche/.
"""
from __future__ import annotations

import bisect
import csv
import hashlib
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "vendor" / "socle_e1"
if str(VENDOR) not in sys.path:
    sys.path.insert(0, str(VENDOR))
from pulse.tokenizer import BPETokenizer, BPECharFallback, TokenizedCorpus  # noqa: E402

WORK = Path(__file__).resolve().parents[4] / "work"  # pulse-essaim-axone-couche/work


def main() -> int:
    torch.set_num_threads(1)
    bpe = BPETokenizer.load(WORK / "assets" / "e10_bpe1024.json")
    tok = BPECharFallback.load(WORK / "assets" / "e10_bpe1024_oov.json", bpe)
    data = TokenizedCorpus.load(WORK / "e10_tok.pt")
    assets = ROOT / "assets"
    val_text = (WORK / "data" / "val.txt").read_text(encoding="utf-8")
    train_text = (WORK / "data" / "train.txt").read_text(encoding="utf-8")
    rows_large = list(csv.DictReader((assets / "test_large_v3.csv").open(encoding="utf-8")))
    rows_e10 = list(csv.DictReader((assets / "e10_test_phrases.csv").open(encoding="utf-8")))
    large_set = {r["text"] for r in rows_large}
    e10_set = {r["text"] for r in rows_e10}

    lines = []
    pos = 0
    for ln in val_text.splitlines(keepends=True):
        txt = ln.rstrip("\r\n")
        lines.append((pos, pos + len(txt), txt))
        pos += len(ln)
    cand = [(s, e, t) for s, e, t in lines if len(t) >= 20]

    ids, lens = data.val_ids, data.val_lens
    nw = ids.numel() // 129
    starts = [int(i * nw / 256) * 129 for i in range(256)]
    intervals = [(s, s + 129) for s in starts]
    cum = torch.cumsum(lens, dim=0).tolist()

    def char_to_tok(c: int) -> int:
        return bisect.bisect_right(cum, c)

    selected = [i for i, (_, _, _) in enumerate(cand) if i % 20 in (13, 17)]
    excluded = {"in_train_substring": 0, "in_test_large_or_e10": 0, "overlap_val_sub256": 0}
    kept = []
    for i in selected:
        s, e, t = cand[i]
        if t in train_text:
            excluded["in_train_substring"] += 1
            continue
        if t in large_set or t in e10_set:
            excluded["in_test_large_or_e10"] += 1
            continue
        t0 = char_to_tok(s)
        t1 = char_to_tok(e - 1) + 1
        if any(not (t1 <= a or t0 >= b) for a, b in intervals):
            excluded["overlap_val_sub256"] += 1
            continue
        kept.append(t)

    rows = [{"id": i + 1, "text": tx} for i, tx in enumerate(kept)]
    out_csv = WORK / "test_ext_v6.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=["id", "text"])
        wr.writeheader()
        wr.writerows(rows)
    n_tokens = n_chars = 0
    for r in rows:
        ii, ll = tok.encode_with_lengths(r["text"])
        n_tokens += len(ii) - 1
        n_chars += int(sum(ll[1:]))
    assert all(r["text"] not in train_text for r in rows)
    assert all(r["text"] not in large_set and r["text"] not in e10_set for r in rows)
    assert len({r["text"] for r in rows}) == len(rows)
    sha = hashlib.sha256(out_csv.read_bytes()).hexdigest()
    expected = "1ee1481996335e327ba8a84088218603fc75c02f763a1427f05c20d96c6fe4c8"
    stats = {
        "candidates": len(selected), "excluded": excluded, "phrases": len(rows),
        "tokens": n_tokens, "chars": n_chars,
        "avg_chars": round(n_chars / max(len(rows), 1), 1),
        "sha256_csv": sha, "sha256_expected": expected, "sha256_match": sha == expected,
        "test_large_reference": {"phrases": len(rows_large), "tokens": 24827},
    }
    (ROOT / "mesures").mkdir(exist_ok=True)
    (ROOT / "mesures" / "test_ext_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)
    return 0 if sha == expected else 1


if __name__ == "__main__":
    raise SystemExit(main())
