"""E18 — mesures d'un checkpoint de budget."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch

from experiments.e11_ablation import load_inputs, test_metrics
from experiments.e15_autopsy import forced, top_metrics
from experiments.e17_measure import forced_word_exact
from pulse.corpus import load_corpus, load_dictionary
from pulse.langue import LangueConfig, build_model, evaluate_tokens, sample_token_texts

ROOT = Path("data/corpus2")
RESULTS = Path("results")
OUT = RESULTS / "e18_samples"
FIELDS = ["run", "seed", "minutes", "step", "chars_seen", "params", "val_bpc",
          "test_bpc", "top1", "top5", "exact4", "exact4_words",
          "exact4_words_total", "forced_token_hits", "dictionary_tokens",
          "proposed_tokens", "samples_txt"]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--milestones", required=True)
    parser.add_argument("--minutes", type=int, required=True)
    parser.add_argument("--samples", action="store_true")
    parser.add_argument("--reset", action="store_true")
    args = parser.parse_args()
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = LangueConfig.from_dict(saved["cfg"])
    model = build_model(cfg)
    model.load_state_dict(saved["model"], strict=True)
    model.eval()
    tok, data = load_inputs("bpe1024")
    corpus = load_corpus(ROOT)
    dictionary = load_dictionary("data/corpus/dictionnaire.txt")
    m = top_metrics(model, data, cfg)
    frows = forced(model, tok, corpus, dictionary)
    exact_words, word_total = forced_word_exact(model, tok, corpus)
    seed = int(cfg.seed)
    test, _ = test_metrics(model, tok, 0, seed)
    meta = next(r for r in csv.DictReader(Path(args.milestones).open(encoding="utf-8"))
                if int(r["minutes"]) == args.minutes)
    if int(saved.get("step", -1)) != int(meta["step"]):
        raise ValueError("checkpoint step does not match the milestone row")
    if int(saved.get("chars_seen", -1)) != int(meta["chars_seen"]):
        raise ValueError("checkpoint characters do not match the milestone row")
    recheck = evaluate_tokens(model, data, cfg, max_batches=10**9)
    if abs(recheck["val_bpc"] - float(meta["val_bpc"])) > 5e-6:
        raise ValueError("validation bpc does not reproduce from the checkpoint")
    sample_path = ""
    if args.samples:
        texts = sample_token_texts(model, tok, ["il"] * 30, n_chars=120,
                                   temperature=0.7, seed=100, max_new_tokens=600)
        OUT.mkdir(parents=True, exist_ok=True)
        p = OUT / f"{args.name}.txt"
        p.write_text("\n".join(f"{i:02d}. {t}" for i, t in enumerate(texts, 1)),
                     encoding="utf-8")
        sample_path = str(p)
    row = {
        "run": args.name, "seed": seed,
        "minutes": args.minutes, "step": int(meta["step"]),
        "chars_seen": int(meta["chars_seen"]), "params": int(sum(p.numel() for p in model.parameters())),
        "val_bpc": round(float(recheck["val_bpc"]), 6), "test_bpc": round(test["bpc"], 6),
        "top1": round(m["top1"], 6), "top5": round(m["top5"], 6),
        "exact4": sum(r["exact4"] for r in frows),
        "exact4_words": exact_words, "exact4_words_total": word_total,
        "forced_token_hits": sum(r["token_hits"] for r in frows),
        "dictionary_tokens": sum(r["dictionary_tokens"] for r in frows),
        "proposed_tokens": sum(r["proposed_tokens"] for r in frows),
        "samples_txt": sample_path,
    }
    path = RESULTS / "e18_continuous.csv"
    exists = path.exists() and not args.reset
    with path.open("w" if args.reset else "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if not exists:
            w.writeheader()
        w.writerow(row)
    print(json.dumps(row, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
