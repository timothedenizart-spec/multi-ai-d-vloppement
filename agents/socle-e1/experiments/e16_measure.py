"""E16 — continuous metrics for a checkpoint: top-1/top-5, forced 4-token
exactness, dictionary rate, and 30 B samples with the corrected prompt.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch

from pulse.corpus import load_corpus, load_dictionary
from pulse.langue import LangueConfig, build_model, sample_token_texts
from pulse.tokenizer import BPETokenizer, BPECharFallback, TokenizedCorpus
from experiments.e15_autopsy import forced, top_metrics

ROOT = Path("data/corpus2")
RESULTS = Path("results")
OUT = RESULTS / "e16_samples"
FIELDS = ["run", "bpe", "d_model", "params", "step", "chars_seen", "elapsed_s",
          "val_bpc", "top1", "top5", "exact4", "forced_token_hits",
          "dictionary_tokens", "proposed_tokens", "samples_txt"]


def tok_data(kind: str):
    if kind == "bpe4000":
        bpe = BPETokenizer.load(ROOT / "bpe.json")
        tok = BPECharFallback.load(ROOT / "bpe_oov.json", bpe)
        data = TokenizedCorpus.load(ROOT / "tok_bpe_oov.pt")
    else:
        bpe = BPETokenizer.load(ROOT / "e10_bpe1024.json")
        tok = BPECharFallback.load(ROOT / "e10_bpe1024_oov.json", bpe)
        data = TokenizedCorpus.load(ROOT / "e10_tok.pt")
    return tok, data


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--bpe", choices=["bpe4000", "bpe1024"], required=True)
    parser.add_argument("--summary", default="")
    args = parser.parse_args()
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = LangueConfig.from_dict(saved["cfg"])
    model = build_model(cfg)
    model.load_state_dict(saved["model"])
    model.eval()
    tok, data = tok_data(args.bpe)
    corpus = load_corpus(ROOT)
    dictionary = load_dictionary("data/corpus/dictionnaire.txt")
    m = top_metrics(model, data, cfg)
    frows = forced(model, tok, corpus, dictionary)
    texts = sample_token_texts(model, tok, ["il"] * 30, n_chars=120,
                               temperature=0.7, seed=100, max_new_tokens=600)
    OUT.mkdir(parents=True, exist_ok=True)
    samples = OUT / f"{args.name}.txt"
    samples.write_text("\n".join(f"{i:02d}. {t}" for i, t in enumerate(texts, 1)),
                       encoding="utf-8")
    meta = {}
    if args.summary:
        p = Path(args.summary)
        if p.suffix == ".json":
            meta = json.loads(p.read_text(encoding="utf-8"))
        elif p.name == "e13_milestones.csv":
            rows = list(csv.DictReader(p.open(encoding="utf-8")))
            meta = next(r for r in rows if r["minutes"] == "120" and r["weights"] == "current")
    row = {"run": args.name, "bpe": args.bpe, "d_model": cfg.d_model,
           "params": int(sum(p.numel() for p in model.parameters())),
           "step": meta.get("step", ""), "chars_seen": meta.get("chars_seen", ""),
           "elapsed_s": meta.get("elapsed_s", ""),
           "val_bpc": round(m["bpc"], 6), "top1": round(m["top1"], 6),
           "top5": round(m["top5"], 6),
           "exact4": sum(r["exact4"] for r in frows),
           "forced_token_hits": sum(r["token_hits"] for r in frows),
           "dictionary_tokens": sum(r["dictionary_tokens"] for r in frows),
           "proposed_tokens": sum(r["proposed_tokens"] for r in frows),
           "samples_txt": str(samples)}
    path = RESULTS / "e16_continuous.csv"
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if not exists:
            w.writeheader()
        w.writerow(row)
    print(json.dumps(row, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
