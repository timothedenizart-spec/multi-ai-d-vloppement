"""E19 — autopsie par position du couple top-1 / suites de 4.

Aucun entraînement.  On évalue des checkpoints existants avec teacher forcing,
génération libre, calibration et une référence de n-grammes de tokens.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

from experiments.e11_ablation import load_inputs
from pulse.corpus import load_corpus, tokenize_words
from pulse.langue import LangueConfig, build_model

ROOT = Path("data/corpus2")
RESULTS = Path("results")
OUT = RESULTS / "e19"
N_PREFIXES = 200
ALPHA = 0.1
FUNCTION_WORDS = {
    "le", "la", "les", "de", "des", "du", "un", "une", "et", "il", "elle",
    "ils", "elles", "je", "tu", "nous", "vous", "que", "qui", "dans", "pour",
    "sur", "pas", "ne", "se", "son", "sa", "ses", "ce", "cette", "ces",
    "au", "aux", "avec", "par", "plus", "mais", "ou", "comme", "l", "d",
}
VERBS = {
    "est", "sont", "etait", "etaient", "fut", "furent", "a", "ont", "avait",
    "avaient", "ai", "as", "avez", "avons", "avais", "peut", "peuvent",
    "pouvait", "pouvaient", "veut", "veulent", "voulait", "voulaient", "doit",
    "doivent", "devait", "sait", "savait", "voit", "voyait", "voyez", "fit",
    "font", "ferait", "dit", "dirent", "repondit", "reprit", "songea", "songe",
    "regarda", "regardait", "prend", "prit", "donne", "donna", "allait", "alla",
    "vint", "venir", "faut", "fallait", "serait", "seront", "etait", "avaient",
}


def bits(prob: torch.Tensor) -> float:
    return float(-(prob * torch.log2(prob.clamp_min(1e-12))).sum())


def rank_of(prob: torch.Tensor, truth: int) -> int:
    p = float(prob[truth])
    return 1 + int((prob > p).sum()) + int((prob == p).sum()) // 2


def model_stats(logits: torch.Tensor, truth: int) -> dict:
    prob = torch.softmax(logits, dim=-1)
    order = torch.argsort(prob, descending=True)
    rank = int((order == truth).nonzero(as_tuple=False)[0, 0]) + 1
    return {
        "top1": int(rank == 1),
        "top5": int(rank <= 5),
        "top50": int(rank <= 50),
        "entropy_bits": bits(prob),
        "rank": rank,
        "p_true": float(prob[truth]),
    }


def ngram_counts(ids: torch.Tensor, order: int) -> dict[tuple[int, ...], Counter]:
    values = [int(v) for v in ids.tolist()]
    table: dict[tuple[int, ...], Counter] = defaultdict(Counter)
    for i in range(order - 1, len(values)):
        table[tuple(values[i - order + 1:i])][values[i]] += 1
    return dict(table)


def ngram_prob(tables: list[dict[tuple[int, ...], Counter]], context: list[int],
               max_order: int, vocab: int) -> torch.Tensor:
    for n in range(min(max_order, len(context) + 1), 1, -1):
        # An n-gram probability uses n-1 preceding tokens as context.
        counter = tables[n - 1].get(tuple(context[-(n - 1):]))
        if counter:
            counts = torch.full((vocab,), ALPHA, dtype=torch.float32)
            for token, count in counter.items():
                counts[int(token)] += float(count)
            return counts / counts.sum()
    # Unigram fallback: all observed tokens get their count, unseen get alpha.
    counts = torch.full((vocab,), ALPHA, dtype=torch.float32)
    for token, count in tables[0].get((), Counter()).items():
        counts[int(token)] += float(count)
    return counts / counts.sum()


def ngram_stats(tables, context: list[int], truth: int, vocab: int, max_order: int) -> dict:
    prob = ngram_prob(tables, context, max_order, vocab)
    order = torch.argsort(prob, descending=True)
    rank = int((order == truth).nonzero(as_tuple=False)[0, 0]) + 1
    return {
        "top1": int(rank == 1),
        "top5": int(rank <= 5),
        "top50": int(rank <= 50),
        "entropy_bits": bits(prob),
        "rank": rank,
        "p_true": float(prob[truth]),
    }


def load_model(path: str):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    cfg = LangueConfig.from_dict(saved["cfg"])
    model = build_model(cfg)
    model.load_state_dict(saved["model"], strict=True)
    model.eval()
    return model, cfg, saved


def prose_prefixes(corpus, count: int) -> list[dict]:
    """Only prose-like validation sentences, not cast lists or bare fragments.

    A usable sentence has 10 to 40 words, at least one comma, at least two
    function words among the first eight, and a conjugated verb among them.
    This keeps the same corpus, split and tokenizer.
    """
    rows = []
    for sentence in re.split(r"(?<=[.!?])\s+", corpus.val):
        sentence = sentence.strip()
        words = tokenize_words(sentence)
        if len(words) < 10 or len(words) > 40 or "," not in sentence:
            continue
        first8 = words[:8]
        if sum(w in FUNCTION_WORDS for w in first8) < 2:
            continue
        if not any(w in VERBS for w in first8):
            continue
        prompt = " ".join(words[:4])
        next_words = words[4:8]
        if len(next_words) < 4:
            continue
        rows.append({"prompt": prompt, "next_words": next_words, "sentence": sentence})
        if len(rows) == count:
            break
    if len(rows) != count:
        raise RuntimeError(f"needed {count} prose segments, got {len(rows)}")
    return rows


def build_segments(tok, corpus, count: int) -> list[dict]:
    rows = []
    for item in prose_prefixes(corpus, count):
        prompt_ids = list(tok.encode(item["prompt"]))
        all_ids = list(tok.encode(item["prompt"] + " " + " ".join(item["next_words"])))
        if all_ids[:len(prompt_ids)] != prompt_ids:
            raise RuntimeError("prompt is not a token prefix")
        target = all_ids[len(prompt_ids):len(prompt_ids) + 4]
        if len(target) < 4:
            continue
        rows.append({"prompt_ids": prompt_ids, "target": target,
                     "prompt": item["prompt"], "next_words": item["next_words"]})
    if len(rows) != count:
        raise RuntimeError(f"needed {count} segments, got {len(rows)}")
    return rows


def wilson_upper(k: int, n: int, z: float = 1.96) -> float:
    p = k / n
    z2 = z * z
    centre = (p + z2 / (2 * n)) / (1 + z2 / n)
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    return min(1.0, centre + half)


def evaluate_model(name: str, checkpoint: str, tok, corpus, segments,
                   model_loader=None) -> tuple[list[dict], dict]:
    model, cfg, _ = (model_loader or load_model)(checkpoint)
    vocab = cfg.vocab_size
    per_position = [{"n": 0, "top1": 0, "top5": 0, "top50": 0,
                     "entropy": 0.0, "rank": 0} for _ in range(4)]
    correct = [[False] * 4 for _ in segments]
    teacher_exact = 0
    teacher_exact_30 = 0
    free_exact = 0
    free30 = 0
    for si, seg in enumerate(segments):
        prompt = seg["prompt_ids"]
        target = seg["target"]
        all_teacher = True
        with torch.no_grad():
            for k in range(4):
                context = prompt + target[:k]
                logits = model(torch.tensor([context], dtype=torch.long))["logits"][0, -1]
                s = model_stats(logits, target[k])
                correct[si][k] = bool(s["top1"])
                all_teacher &= bool(s["top1"])
                p = per_position[k]
                p["n"] += 1
                p["top1"] += s["top1"]
                p["top5"] += s["top5"]
                p["top50"] += s["top50"]
                p["entropy"] += s["entropy_bits"]
                p["rank"] += s["rank"]
            teacher_exact += int(all_teacher)
            if si < 30:
                teacher_exact_30 += int(all_teacher)
            # Free generation: the model's own prefix, four argmax tokens.
            seq = list(prompt)
            hits = 0
            for k in range(4):
                logits = model(torch.tensor([seq], dtype=torch.long))["logits"][0, -1]
                nxt = int(logits.argmax())
                hits += int(nxt == target[k])
                seq.append(nxt)
            if hits == 4:
                free_exact += 1
                if si < 30:
                    free30 += 1
    positions = []
    for k, p in enumerate(per_position):
        n = p["n"]
        positions.append({"run": name, "position": k + 1, "n": n,
                          "top1": p["top1"] / n, "top5": p["top5"] / n,
                          "top50": p["top50"] / n,
                          "entropy_bits": p["entropy"] / n,
                          "mean_rank": p["rank"] / n})
    # Pairwise phi on correctness.
    phis = {}
    for i in range(4):
        for j in range(i + 1, 4):
            a = [correct[s][i] for s in range(len(segments))]
            b = [correct[s][j] for s in range(len(segments))]
            pi = sum(a) / len(a)
            pj = sum(b) / len(b)
            p11 = sum(x and y for x, y in zip(a, b)) / len(a)
            denom = math.sqrt(max(pi * (1 - pi) * pj * (1 - pj), 1e-12))
            phis[f"phi_{i+1}{j+1}"] = (p11 - pi * pj) / denom
    # Bootstrap over whole segments keeps the correlations between positions.
    rng = random.Random(0)
    boots = []
    for _ in range(5000):
        sample = [rng.randrange(len(segments)) for _ in segments]
        boots.append(sum(1 for i in sample if all(correct[i])) / len(segments))
    boots.sort()
    lo, hi = boots[125], boots[4874]  # 2.5% and 97.5%
    p_upper = wilson_upper(teacher_exact, len(segments))
    top5_pos234 = sum(p["top5"] for p in positions[1:]) / 3
    crit1 = int(top5_pos234 > 0.90)
    crit2 = int(positions[1]["top1"] < 0.10 and 0.20 <= positions[0]["top1"] <= 0.30)
    crit3 = int(30 * 0.0 <= 0.1 <= 30 * p_upper)
    decision = ("decode" if crit1 else "capacity_data" if crit2
                else "normal" if crit3 else "non_tranche")
    joint = {"run": name, "n": len(segments),
             "teacher_exact": teacher_exact,
             "teacher_exact_30": teacher_exact_30,
             "teacher_rate": teacher_exact / len(segments),
             "free_exact": free_exact,
             "free_rate": free_exact / len(segments),
             "free_exact_30": free30,
             "expected_independent_30": 30 * math.prod(
                 sum(correct[s][k] for s in range(len(segments))) / len(segments)
                 for k in range(4)),
             "bootstrap_lo": lo, "bootstrap_hi": hi,
             "expected_30_lo": 30 * lo, "expected_30_hi": 30 * hi,
             "contains_0_1": int(30 * lo <= 0.1 <= 30 * hi),
             "p_upper_wilson": p_upper,
             "expected_30_wilson_upper": 30 * p_upper,
             "contains_0_1_wilson": crit3,
             "top5_pos234": top5_pos234,
             "decision": decision,
             **phis}
    return positions, joint


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", action="append", required=True,
                        help="name=path")
    args = parser.parse_args()
    tok, data = load_inputs("bpe1024")
    corpus = load_corpus(ROOT)
    segments = build_segments(tok, corpus, N_PREFIXES)
    OUT.mkdir(parents=True, exist_ok=True)
    all_positions: list[dict] = []
    all_joint: list[dict] = []
    for spec in args.checkpoint:
        name, path = spec.split("=", 1)
        positions, joint = evaluate_model(name, path, tok, corpus, segments)
        all_positions.extend(positions)
        all_joint.append(joint)
        print(json.dumps(joint, indent=2), flush=True)

    # Token n-gram references, order 1 to 4, on the training stream.
    vocab = 1024
    ngram_rows = []
    tables = [ngram_counts(data.train_ids, order) for order in range(1, 5)]
    for order in range(1, 5):
        for k in range(4):
            vals = []
            for seg in segments:
                context = seg["prompt_ids"] + seg["target"][:k]
                vals.append(ngram_stats(tables, context, seg["target"][k], vocab, order))
            n = len(vals)
            ngram_rows.append({"order": order, "position": k + 1, "n": n,
                               "top1": sum(v["top1"] for v in vals) / n,
                               "top5": sum(v["top5"] for v in vals) / n,
                               "top50": sum(v["top50"] for v in vals) / n,
                               "entropy_bits": sum(v["entropy_bits"] for v in vals) / n,
                               "mean_rank": sum(v["rank"] for v in vals) / n})
    with (RESULTS / "e19_positions.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(all_positions[0]))
        w.writeheader(); w.writerows(all_positions)
    with (RESULTS / "e19_joint.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(all_joint[0]))
        w.writeheader(); w.writerows(all_joint)
    with (RESULTS / "e19_ngram.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(ngram_rows[0]))
        w.writeheader(); w.writerows(ngram_rows)
    print(json.dumps({"positions": all_positions, "joint": all_joint,
                      "ngram": ngram_rows}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
