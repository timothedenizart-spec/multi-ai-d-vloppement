"""Leakage and test-set reconstruction checks for assemblage-v6."""
import bisect
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[3]
V6 = REPO / "agents" / "assemblage-v6"
OUT = Path(__file__).resolve().parents[1] / "mesures" / "leak_checks.json"
sys.path.insert(0, str(V6 / "src"))
sys.path.insert(0, str(V6 / "vendor" / "socle_e1"))
os.chdir(V6)

from pulse.tokenizer import BPETokenizer, BPECharFallback, TokenizedCorpus  # noqa: E402

bpe = BPETokenizer.load(V6 / "assets" / "e10_bpe1024.json")
tok = BPECharFallback.load(V6 / "assets" / "e10_bpe1024_oov.json", bpe)
data = TokenizedCorpus.load(V6 / "work" / "e10_tok.pt")
train = (V6 / "work" / "train.txt").read_text(encoding="utf-8")
val = (V6 / "work" / "val.txt").read_text(encoding="utf-8")
large = list(csv.DictReader((V6 / "assets" / "test_large_v3.csv").open(encoding="utf-8")))
ext = list(csv.DictReader((V6 / "work" / "test_ext_v6.csv").open(encoding="utf-8")))
e10 = list(csv.DictReader((V6 / "assets" / "e10_test_phrases.csv").open(encoding="utf-8")))
stats_pub = json.load(open(V6 / "mesures" / "test_ext_stats.json", encoding="utf-8"))
sha = hashlib.sha256((V6 / "work" / "test_ext_v6.csv").read_bytes()).hexdigest()

out = {"rebuilt_test_ext_sha_matches_published": sha == stats_pub["sha256_csv"],
       "rebuilt_test_ext_sha256": sha, "datasets": {}}

v3_cand = [ln.strip() for ln in val.splitlines()]
v3_cand = [ln for ln in v3_cand if len(ln) >= 20]
v3_picked = [ln for i, ln in enumerate(v3_cand) if i % 20 == 7]
out["test_large_matches_prepare_v3_selection"] = (
    len(v3_picked) == len(large) and all(p == r["text"] for p, r in zip(v3_picked, large)))

ids, lens = data.val_ids, data.val_lens
nw = ids.numel() // 129
starts = [int(i * nw / 256) * 129 for i in range(256)]
intervals = [(s, s + 129) for s in starts]
cum = torch.cumsum(lens, dim=0).tolist()
line_pos = {}
pos = 0
for ln in val.splitlines(keepends=True):
    txt = ln.rstrip("\r\n")
    line_pos.setdefault(txt, (pos, pos + len(txt)))
    pos += len(ln)


def interval(txt):
    s, e = line_pos[txt]
    return bisect.bisect_right(cum, s), bisect.bisect_right(cum, e - 1) + 1


large_set = {x["text"] for x in large}
ext_set = {x["text"] for x in ext}
for name, rows in (("test_large_v3", large), ("test_ext_v6", ext), ("e10_test", e10)):
    tot_tok = tot_chars = 0
    in_train = []
    for r in rows:
        i, l = tok.encode_with_lengths(r["text"])
        t = len(i) - 1
        c = int(sum(l[1:]))
        tot_tok += t
        tot_chars += c
        if r["text"] in train:
            in_train.append((t, c))
    in_val = sum(1 for r in rows if r["text"] in val)
    in_large = sum(1 for r in rows if r["text"] in large_set)
    in_ext = sum(1 for r in rows if r["text"] in ext_set)
    overlap256 = 0
    for r in rows:
        if r["text"] in line_pos:
            t0, t1 = interval(r["text"])
            if any(not (t1 <= a or t0 >= b) for a, b in intervals):
                overlap256 += 1
    out["datasets"][name] = {
        "phrases": len(rows), "tokens": tot_tok, "chars": tot_chars,
        "unique_lines": len({r["text"] for r in rows}),
        "lines_in_val_txt": in_val,
        "lines_in_train_txt_substring": len(in_train),
        "tokens_in_train_txt_substring": sum(t for t, _ in in_train),
        "pct_tokens_leaked_from_train": round(100 * sum(t for t, _ in in_train) / max(tot_tok, 1), 3),
        "lines_in_test_large": in_large,
        "lines_in_test_ext": in_ext,
        "lines_overlapping_val_sub256_windows": overlap256,
    }

train_lines = set(ln.strip() for ln in train.splitlines() if len(ln.strip()) >= 20)
val_lines = [ln.strip() for ln in val.splitlines() if len(ln.strip()) >= 20]
out["val_lines_len20"] = len(val_lines)
out["val_lines_unique_len20"] = len(set(val_lines))
out["val_lines_len20_present_in_train_txt"] = sum(1 for t in val_lines if t in train)
out["train_tokens"] = int(data.train_ids.numel())
out["val_tokens"] = int(data.val_ids.numel())
out["token_batch_uses_only_train_ids"] = "values = data.train_ids" in (
    V6 / "vendor" / "socle_e1" / "pulse" / "tokenizer.py").read_text(encoding="utf-8")
out["test_ext_included_in_val_full"] = all(r["text"] in val for r in ext)
out["test_large_included_in_val_full"] = all(r["text"] in val for r in large)

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(out, ensure_ascii=False, indent=2))
