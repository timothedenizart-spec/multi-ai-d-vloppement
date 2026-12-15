"""E15 — autopsy: prediction accuracy, tokenizer round-trip, forced generation.

No training.  Two checkpoints:
  * d24 seed 0 (BPE 4 000, 1.949530 val bpc)
  * E13 current_120 (BPE 1 024, d_model=10, 2.170150 val bpc)

The script measures top-1/top-5 next-token accuracy and bpc on the real
validation text, checks exact text -> ids -> text round-trips, checks that the
loaded weights reproduce the stored bpc, then forces 4 real words and takes the
argmax for 4 tokens with the full growing context.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from pathlib import Path

import torch
import torch.nn.functional as F

from pulse.corpus import load_corpus, load_dictionary, tokenize_words
from pulse.langue import LangueConfig, build_model, evaluate_tokens
from pulse.tokenizer import (BPETokenizer, BPECharFallback, TokenizedCorpus,
                             token_val_windows)

ROOT = Path("data/corpus2")
RESULTS = Path("results")
TEST = ROOT / "e10_test_phrases.csv"
SHA = "1153f2ff98ed8f64e2b2c0ebefd2359f1995375073cc822156272049315b5c30"
RUNS = [
    {
        "name": "d24_s0",
        "checkpoint": RESULTS / "e11_runs/e12_arch_d24_s0/checkpoint.pt",
        "summary": RESULTS / "e11_runs/e12_arch_d24_s0/summary.json",
        "expected_bpc": 1.949530,
        "bpe": "bpe4000",
    },
    {
        "name": "e13_s0_120",
        "checkpoint": RESULTS / "e13_runs/s0/current_120.pt",
        "summary": RESULTS / "e13_milestones.csv",
        "expected_bpc": 2.170150,
        "bpe": "bpe1024",
    },
]


def tokenizer_for(kind: str):
    if kind == "bpe4000":
        bpe = BPETokenizer.load(ROOT / "bpe.json")
        tok = BPECharFallback.load(ROOT / "bpe_oov.json", bpe)
        data = TokenizedCorpus.load(ROOT / "tok_bpe_oov.pt")
    elif kind == "bpe1024":
        bpe = BPETokenizer.load(ROOT / "e10_bpe1024.json")
        tok = BPECharFallback.load(ROOT / "e10_bpe1024_oov.json", bpe)
        data = TokenizedCorpus.load(ROOT / "e10_tok.pt")
    else:
        raise ValueError(kind)
    return tok, data


def load_model(row: dict):
    saved = torch.load(row["checkpoint"], map_location="cpu", weights_only=False)
    cfg = LangueConfig.from_dict(saved["cfg"])
    model = build_model(cfg)
    missing, unexpected = model.load_state_dict(saved["model"], strict=True)
    if missing or unexpected:
        raise RuntimeError((missing, unexpected))
    model.eval()
    return model, cfg, saved


def top_metrics(model, data, cfg) -> dict:
    total = correct1 = correct5 = chars = 0
    nll_total = 0.0
    for x, y, yl in token_val_windows(data, cfg.val_seq_len, max_batches=10**9):
        logits = model(x)["logits"]
        nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                              y.reshape(-1), reduction="sum")
        pred = logits.argmax(dim=-1)
        k = min(5, logits.shape[-1])
        top5 = logits.topk(k, dim=-1).indices
        correct1 += int((pred == y).sum())
        correct5 += int((top5 == y.unsqueeze(-1)).any(dim=-1).sum())
        total += int(y.numel())
        chars += int(yl.sum())
        nll_total += float(nll)
    bpc = nll_total / (chars * math.log(2.0))
    return {"tokens": total, "chars": chars, "top1": correct1 / total,
            "top5": correct5 / total, "bpc": bpc,
            "nll_nats": nll_total}


def roundtrip(tok, corpus, n: int = 100) -> dict:
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", corpus.val)
                 if len(s.strip()) >= 20][:n]
    exact = 0
    char_total = char_exact = 0
    failures = []
    for s in sentences:
        ids = tok.encode(s)
        back = tok.decode(ids)
        char_total += len(s)
        if back == s:
            exact += 1
            char_exact += len(s)
        else:
            if len(failures) < 3:
                failures.append({"text": s, "back": back})
    return {"sentences": len(sentences), "exact_sentences": exact,
            "characters": char_total, "exact_characters": char_exact,
            "failures": failures}


def prefixes(corpus, n: int = 30) -> list[dict]:
    out = []
    for sentence in re.split(r"(?<=[.!?])\s+", corpus.val):
        sentence = sentence.strip()
        words = tokenize_words(sentence)
        if len(words) < 8:
            continue
        prompt = " ".join(words[:4])
        true4 = words[4:8]
        out.append({"prompt": prompt, "next_words": true4, "sentence": sentence})
        if len(out) == n:
            break
    if len(out) != n:
        raise SystemExit(f"need {n} prefixes, got {len(out)}")
    return out


@torch.no_grad()
def forced(model, tok, corpus, dictionary) -> list[dict]:
    rows = []
    for item in prefixes(corpus):
        prompt = item["prompt"]
        prompt_ids = list(tok.encode(prompt))
        # Build the target from the exact string that follows the prompt.
        # Tokenizing the whole sentence can change the final prompt token and
        # silently misalign the target.
        all_ids = list(tok.encode(prompt + " " + " ".join(item["next_words"])))
        if all_ids[:len(prompt_ids)] != prompt_ids:
            raise RuntimeError(f"prompt is not a token prefix: {prompt!r}")
        target = all_ids[len(prompt_ids):len(prompt_ids) + 4]
        if len(target) < 4:
            continue
        seq = list(prompt_ids)
        lens = []
        hits = 0
        in_dict = 0
        proposals = 0
        steps = []
        for step in range(4):
            lens.append(len(seq))
            logits = model(torch.tensor([seq], dtype=torch.long))["logits"][0, -1]
            pred = int(logits.argmax())
            true = target[step]
            hits += int(pred == true)
            piece = tok.decode([pred]).strip()
            proposals += 1
            in_dict += int(bool(piece) and piece in dictionary)
            steps.append({"step": step + 1, "context_tokens": len(seq),
                          "pred_id": pred, "true_id": true,
                          "pred_text": piece, "match": pred == true})
            seq.append(pred)
        rows.append({"prompt": prompt, "next_words": " ".join(item["next_words"]),
                     "prompt_ids": len(prompt_ids), "target_ids": target,
                     "pred_ids": [s["pred_id"] for s in steps],
                     "exact4": hits == 4, "token_hits": hits,
                     "dictionary_tokens": in_dict, "proposed_tokens": proposals,
                     "context_lengths": lens, "steps": steps})
    return rows


def main() -> int:
    if hashlib.sha256(TEST.read_bytes()).hexdigest() != SHA:
        raise SystemExit("frozen test changed")
    corpus = load_corpus(ROOT)
    dictionary = load_dictionary("data/corpus/dictionnaire.txt")
    rows = []
    all_forced = []
    for run in RUNS:
        tok, data = tokenizer_for(run["bpe"])
        model, cfg, saved = load_model(run)
        m = top_metrics(model, data, cfg)
        rt = roundtrip(tok, corpus)
        forced_rows = forced(model, tok, corpus, dictionary)
        rows.append({
            "run": run["name"], "tokenizer": run["bpe"], "d_model": cfg.d_model,
            "params": int(sum(p.numel() for p in model.parameters())),
            "expected_bpc": run["expected_bpc"], "measured_bpc": round(m["bpc"], 6),
            "bpc_delta": round(m["bpc"] - run["expected_bpc"], 6),
            "val_tokens": m["tokens"], "val_chars": m["chars"],
            "top1": round(m["top1"], 6), "top5": round(m["top5"], 6),
            "roundtrip_sentences": rt["sentences"],
            "roundtrip_exact": rt["exact_sentences"],
            "roundtrip_characters": rt["characters"],
            "roundtrip_exact_characters": rt["exact_characters"],
            "forced_prefixes": len(forced_rows),
            "forced_exact4": sum(r["exact4"] for r in forced_rows),
            "forced_token_hits": sum(r["token_hits"] for r in forced_rows),
            "forced_dictionary_tokens": sum(r["dictionary_tokens"] for r in forced_rows),
            "forced_proposed_tokens": sum(r["proposed_tokens"] for r in forced_rows),
        })
        for fr in forced_rows:
            fr["run"] = run["name"]
            all_forced.append(fr)
        print(json.dumps(rows[-1], indent=2), flush=True)
    with (RESULTS / "e15_metrics.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with (RESULTS / "e15_forced_prefixes.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["run", "prompt", "next_words", "prompt_ids",
                                          "target_ids", "pred_ids", "exact4",
                                          "token_hits", "dictionary_tokens",
                                          "proposed_tokens", "context_lengths"])
        w.writeheader()
        for r in all_forced:
            out = {k: r[k] for k in w.fieldnames}
            for key in ("target_ids", "pred_ids", "context_lengths"):
                out[key] = " ".join(str(v) for v in out[key])
            w.writerow(out)
    (RESULTS / "e15_roundtrip.json").write_text(json.dumps({
        "runs": [{"run": r["run"], "sentences": r["roundtrip_sentences"],
                  "exact": r["roundtrip_exact"],
                  "characters": r["roundtrip_characters"],
                  "exact_characters": r["roundtrip_exact_characters"]} for r in rows]
    }, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
