"""Manual recomputation of E11 validation/test bpc from one checkpoint.

This intentionally does not call ``evaluate_tokens`` or ``test_metrics``.
It prints NLL in nats, target tokens, source characters, bits per token,
characters per token, and bits per source character.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from pulse.langue import LangueConfig, build_model
from pulse.tokenizer import (BPETokenizer, BPECharFallback, TokenizedCorpus,
                             token_val_windows)

ROOT = Path("data/corpus2")
RESULTS = Path("results")
TEST = ROOT / "e10_test_phrases.csv"


def load(run: str):
    ck = torch.load(RESULTS / "e11_runs" / run / "checkpoint.pt",
                    map_location="cpu", weights_only=False)
    cfg = LangueConfig.from_dict(ck["cfg"])
    model = build_model(cfg)
    model.load_state_dict(ck["model"])
    model.eval()
    row = ck["row"]
    if row["tokenizer"] == "bpe4000":
        tok = BPECharFallback.load(ROOT / "bpe_oov.json", BPETokenizer.load(ROOT / "bpe.json"))
        data = TokenizedCorpus.load(ROOT / "tok_bpe_oov.pt")
    else:
        tok = BPECharFallback.load(ROOT / "e10_bpe1024_oov.json",
                                   BPETokenizer.load(ROOT / "e10_bpe1024.json"))
        data = TokenizedCorpus.load(ROOT / "e10_tok.pt")
    return model, cfg, tok, data, row


@torch.no_grad()
def manual(model, tok, data, cfg) -> dict:
    total_nll = tokens = chars = 0
    windows = token_val_windows(data, cfg.val_seq_len, max_batches=10**9)
    for start in range(0, len(windows), 8):
        chunk = windows[start:start + 8]
        x = torch.cat([w[0] for w in chunk], dim=0)
        y = torch.cat([w[1] for w in chunk], dim=0)
        yl = torch.cat([w[2] for w in chunk], dim=0)
        logits = model(x)["logits"]
        total_nll += float(F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="sum"))
        tokens += int(y.numel())
        chars += int(yl.sum())
    bpc = total_nll / (chars * math.log(2.0))
    return {"nll_nats": total_nll, "tokens": tokens, "chars": chars,
            "bits_per_token": total_nll / (tokens * math.log(2.0)),
            "chars_per_token": chars / tokens, "bpc": bpc}


@torch.no_grad()
def manual_test(model, tok) -> dict:
    rows = list(csv.DictReader(TEST.open(encoding="utf-8")))
    total_nll = tokens = chars = 0
    per = []
    for row in rows:
        ids, lens = tok.encode_with_lengths(row["text"])
        x = torch.tensor([ids[:-1]], dtype=torch.long)
        y = torch.tensor([ids[1:]], dtype=torch.long)
        yl = torch.tensor([lens[1:]], dtype=torch.long)
        logits = model(x)["logits"]
        nll = float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                    y.reshape(-1), reduction="sum"))
        total_nll += nll
        tokens += len(ids) - 1
        chars += int(yl.sum())
        per.append({"id": row["id"], "nll_nats": round(nll, 6),
                    "tokens": len(ids) - 1, "chars": int(yl.sum()),
                    "bpc": round(nll / (int(yl.sum()) * math.log(2.0)), 6)})
    return {"nll_nats": total_nll, "tokens": tokens, "chars": chars,
            "bpc": total_nll / (chars * math.log(2.0))}, per


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="")
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    runs = ([f"e11_{tok}_{opt}_s0" for tok in ("bpe4000", "bpe1024")
             for opt in ("adamw", "sgd")] if args.all else [args.run])
    if not runs or not runs[0]:
        parser.error("give --run or --all")
    for run in runs:
        model, cfg, tok, data, row = load(run)
        val = manual(model, tok, data, cfg)
        test, per = manual_test(model, tok)
        out = {
            "run": run,
            "formula": "bpc = sum NLL nats / (source_chars * ln 2); bpc = bits_per_token / chars_per_token",
            "validation": val,
            "test": test,
            "stored": {"val_bpc": row["val_bpc"], "val_nll_nats": row["val_nll_nats"],
                       "val_tokens": row["val_tokens"], "val_chars": row["val_chars"],
                       "test_bpc": row["test_bpc"]},
            "check": {"val_bpc_match": abs(val["bpc"] - float(row["val_bpc"])) < 1e-5,
                      "test_bpc_match": abs(test["bpc"] - float(row["test_bpc"])) < 1e-5},
        }
        with (RESULTS / f"e11_measure_{run}.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(per[0])); w.writeheader(); w.writerows(per)
        (RESULTS / f"e11_measure_{run}.json").write_text(
            json.dumps(out, indent=2), encoding="utf-8")
        print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
