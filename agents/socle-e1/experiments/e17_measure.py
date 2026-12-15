"""E17 — mesures continues du prochain jeton et des 4 jetons futurs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch

from pulse.corpus import load_corpus, load_dictionary
from pulse.langue import LangueConfig, build_model, sample_token_texts
from pulse.segment import SegmentPULSE
from experiments.e15_autopsy import forced, prefixes, top_metrics
from experiments.e11_ablation import load_inputs

ROOT = Path("data/corpus2")
RESULTS = Path("results")
OUT = RESULTS / "e17_samples"
FIELDS = ["run", "objective", "seed", "d_model", "params", "step", "chars_seen",
          "target_chars_seen", "elapsed_s", "val_bpc", "test_bpc", "top1", "top5",
          "exact4", "forced_token_hits", "exact4_words", "exact4_words_total", "dictionary_tokens",
          "proposed_tokens", "samples_txt"]


def load_model(path: str):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    cfg = LangueConfig.from_dict(saved["cfg"])
    base = build_model(cfg)
    objective = saved.get("objective", "next")
    model = SegmentPULSE(base, horizons=int(saved.get("horizons", 4))) if objective == "segment" else base
    model.load_state_dict(saved["model"], strict=True)
    model.eval()
    return model, cfg, saved


def forced_word_exact(model, tok, corpus) -> tuple[int, int]:
    """Force the full four-word continuation and count exact sequences.

    Four BPE tokens are not four words: 24 of the 30 prefixes need more than
    four tokens.  This measure advances until the whole four-word continuation
    is produced, so the denominator is always 30.
    """
    exact = 0
    for item in prefixes(corpus):
        prompt_ids = list(tok.encode(item["prompt"]))
        all_ids = list(tok.encode(item["prompt"] + " " + " ".join(item["next_words"])))
        target = all_ids[len(prompt_ids):]
        if not target:
            continue
        seq = list(prompt_ids)
        hits = 0
        for true in target:
            logits = model(torch.tensor([seq], dtype=torch.long))["logits"][0, -1]
            pred = int(logits.argmax())
            hits += int(pred == true)
            seq.append(pred)
        exact += int(hits == len(target))
    return exact, 30


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--summary", required=True)
    parser.add_argument("--reset", action="store_true")
    args = parser.parse_args()
    model, cfg, saved = load_model(args.checkpoint)
    tok, data = load_inputs("bpe1024")
    corpus = load_corpus(ROOT)
    dictionary = load_dictionary("data/corpus/dictionnaire.txt")
    m = top_metrics(model, data, cfg)
    frows = forced(model, tok, corpus, dictionary)
    exact_words, word_total = forced_word_exact(model, tok, corpus)
    texts = sample_token_texts(model, tok, ["il"] * 30, n_chars=120,
                               temperature=0.7, seed=100, max_new_tokens=600)
    OUT.mkdir(parents=True, exist_ok=True)
    samples = OUT / f"{args.name}.txt"
    samples.write_text("\n".join(f"{i:02d}. {t}" for i, t in enumerate(texts, 1)),
                       encoding="utf-8")
    meta = json.loads(Path(args.summary).read_text(encoding="utf-8"))
    row = {
        "run": args.name, "objective": meta["objective"], "seed": meta["seed"],
        "d_model": meta["d_model"], "params": int(sum(p.numel() for p in model.parameters())),
        "step": meta["step"], "chars_seen": meta["chars_seen"],
        "target_chars_seen": meta["target_chars_seen"],
        "elapsed_s": meta["elapsed_s"], "val_bpc": round(m["bpc"], 6),
        "test_bpc": meta["test_bpc"], "top1": round(m["top1"], 6),
        "top5": round(m["top5"], 6),         "exact4": sum(r["exact4"] for r in frows),
        "forced_token_hits": sum(r["token_hits"] for r in frows),
        "exact4_words": exact_words,
        "exact4_words_total": word_total,
        "dictionary_tokens": sum(r["dictionary_tokens"] for r in frows),
        "proposed_tokens": sum(r["proposed_tokens"] for r in frows),
        "samples_txt": str(samples),
    }
    path = RESULTS / "e17_continuous.csv"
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
