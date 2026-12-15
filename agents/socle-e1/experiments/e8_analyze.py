"""E8 analysis: samples, ablation table, scaling fit and projection."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import torch

from pulse.corpus import corpus_trigrams, load_corpus, load_dictionary
from pulse.langue import (
    GRULM,
    build_model,
    evaluate_tokens,
    sample_metrics,
    sample_token_texts,
    sentence_rate,
    trigram_hit_rate,
    word_validity,
)
from pulse.tokenizer import BPETokenizer, TokenizedCorpus, WordTokenizer
from experiments.e8_langue import VARIANTS, gru_widths, make_cfg, read_summary, ROOT, RESULTS


def _row(run: str) -> dict:
    rows = read_summary()
    found = next((r for r in rows if r["run"] == run), None)
    if found is None:
        raise SystemExit(f"missing run {run}")
    return found


def load_model_for(row: dict):
    variant = row["variant"]
    data = TokenizedCorpus.load(Path(row["data"]))
    kwargs = dict(VARIANTS[variant])
    cfg = make_cfg(kwargs, float(row["minutes"]), int(row["seed"]))
    if row.get("notes") == "gru":
        gd, gh = gru_widths(data.vocab_size)
        model = GRULM(data.vocab_size, d_model=gd, hidden=gh)
    else:
        model = build_model(cfg)
    payload = torch.load(row["checkpoint"], map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model"])
    model.eval()
    return model, data


def load_tokenizer(name: str):
    return BPETokenizer.load(ROOT / "bpe.json") if name == "bpe" else WordTokenizer.load(ROOT / "words.json")


def samples(args) -> None:
    row = _row(args.run)
    variant = row["variant"]
    model, data = load_model_for(row)
    tok = load_tokenizer(variant)
    dictionary = load_dictionary("data/corpus/dictionnaire.txt")
    corpus = load_corpus(ROOT)
    trigrams = corpus_trigrams(corpus.train)
    out_dir = Path("results/echantillons2")
    out_dir.mkdir(parents=True, exist_ok=True)
    sample_rows = []
    prompts = [args.prompt] * 16
    for temp, tag in ((0.7, "t07"), (0.2, "t02")):
        texts = sample_token_texts(
            model, tok, prompts, n_chars=120, temperature=temp,
            seed=args.seed, max_new_tokens=600,
        )
        path = out_dir / f"{variant}_{tag}.txt"
        with path.open("w", encoding="utf-8") as fh:
            for i, text in enumerate(texts, 1):
                m = sample_metrics([text], dictionary, trigrams, unknown_marker="?")
                fault = "aucune" if m["no_fault"] else f"{m['mean_chars']:.1f}"
                fh.write(
                    f"--- {i:02d} | T={temp} | seed={args.seed + i - 1} | "
                    f"mots_valides={m['word_validity']:.3f} | "
                    f"trigrammes={m['trigram_hit_rate']:.3f} | "
                    f"premiere_faute={fault} ---\n{text}\n\n"
                )
                questions = text.count("?")
                sample_rows.append({
                    "variant": variant, "temperature": temp, "sample": i,
                    "seed": args.seed + i - 1,
                    "word_validity": round(m["word_validity"], 6),
                    "strict_word_validity": round(
                        m["valid_words"] / max(1, m["words"] + questions), 6
                    ),
                    "question_marks": questions,
                    "trigram_hit_rate": round(m["trigram_hit_rate"], 6),
                    "first_fault": round(m["mean_chars"], 3),
                    "no_fault": int(m["no_fault"]),
                    "sentence_rate": round(m["sentence_rate"], 6),
                    "text": text.replace("\n", "\\n"),
                })
        print(path, flush=True)
    with (RESULTS / "e8_samples.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(sample_rows[0]))
        w.writeheader()
        w.writerows(sample_rows)

    # 30 independent samples for the hand-checked level B test.
    texts = sample_token_texts(
        model, tok, [args.prompt] * 30, n_chars=120, temperature=0.7,
        seed=args.seed + 100, max_new_tokens=600,
    )
    with (out_dir / f"{variant}_niveau_b_30.txt").open("w", encoding="utf-8") as fh:
        for i, text in enumerate(texts, 1):
            fh.write(f"{i:02d}. {text.replace(chr(10), ' ')}\n")
    print("30 B samples written", flush=True)


def ablation(args) -> None:
    wanted = {
        "small_data_short": "word_p1_short",
        "large_data_short": "word_short",
        "small_data_long": "word_p1_long",
        "large_data_long": "word_s0",
        "architecture_gru": "word_gru",
    }
    rows = {name: _row(run) for name, run in wanted.items()}
    large_data = TokenizedCorpus.load(ROOT / "tok_word.pt")
    out = []
    for name, row in rows.items():
        model, _ = load_model_for(row)
        cfg = make_cfg(dict(VARIANTS[row["variant"]]), float(row["minutes"]), int(row["seed"]))
        cross = evaluate_tokens(model, large_data, cfg, max_batches=10**9)["val_bpc"]
        out.append({
            "cell": name, "run": row["run"], "params": row["params"],
            "minutes": row["minutes"], "chars_seen": row["chars_seen"],
            "val_bpc_large": round(cross, 6),
        })
    small_short = float(out[0]["val_bpc_large"])
    large_short = float(out[1]["val_bpc_large"])
    small_long = float(out[2]["val_bpc_large"])
    large_long = float(out[3]["val_bpc_large"])
    gru = float(out[4]["val_bpc_large"])
    out.extend([
        {"cell": "effet_donnees", "run": "large_short - small_short", "params": "",
         "minutes": "", "chars_seen": "", "val_bpc_large": round(large_short - small_short, 6)},
        {"cell": "effet_calcul", "run": "small_long - small_short", "params": "",
         "minutes": "", "chars_seen": "", "val_bpc_large": round(small_long - small_short, 6)},
        {"cell": "effet_architecture", "run": "gru - pulse_large_long", "params": "",
         "minutes": "", "chars_seen": "", "val_bpc_large": round(gru - large_long, 6)},
    ])
    path = RESULTS / "e8_ablations.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(json.dumps(out, indent=2), flush=True)


def fit_power_law(points: list[tuple[float, float]]) -> dict:
    xs = [math.log(p) for p, _ in points]
    ys = [math.log(b) for _, b in points]
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    intercept = my - slope * mx
    pred = [intercept + slope * x for x in xs]
    ss_res = sum((y - p) ** 2 for y, p in zip(ys, pred))
    ss_tot = sum((y - my) ** 2 for y in ys)
    return {"slope": slope, "alpha": -slope, "intercept": intercept,
            "r2": 1 - ss_res / ss_tot if ss_tot else 0.0}


def scale(args) -> None:
    # The four scaling runs share one 3-minute budget and one architecture
    # (no adapter).  The 15-minute equal-budget word run is deliberately not
    # mixed into this fit: its budget is different.
    rows = [r for r in read_summary() if r["notes"] == "scale"]
    points = [(float(r["params"]), float(r["val_bpc_full"])) for r in rows]
    points = sorted(set(points))
    if len(points) < 4:
        raise SystemExit(f"need at least 4 distinct sizes, got {points}")
    fit = fit_power_law(points)
    path = RESULTS / "e8_echelle.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["params", "bpc", "run"])
        w.writeheader()
        for r in sorted(rows, key=lambda x: int(x["params"])):
            w.writerow({"params": r["params"], "bpc": r["val_bpc_full"], "run": r["run"]})
    print("fit", json.dumps(fit, indent=2), flush=True)
    best = _row(args.best_run)
    alpha = fit["alpha"]
    projection = []
    if alpha > 0 and fit["r2"] >= 0.8:
        target = 1.5
        params = math.exp((math.log(target) - fit["intercept"]) / fit["slope"])
        chars_per_s = float(best["chars_per_s"]) or 1.0
        tokens_per_s = float(best["tokens_per_s"]) or 1.0
        # 20 tokens per parameter is an explicit, unvalidated hypothesis; the
        # projection is reported but rejected in docs/LANGUE2.md.
        tokens = 20.0 * params
        hours = tokens / tokens_per_s / 3600.0
        projection = [
            {"target_bpc": target, "params": params, "tokens": tokens,
             "cpu_hours": hours, "tokens_per_s": tokens_per_s, "chars_per_s": chars_per_s},
            {"target_bpc": 1.0, "params": math.exp((math.log(1.0) - fit["intercept"]) / fit["slope"]),
             "tokens": 20.0 * math.exp((math.log(1.0) - fit["intercept"]) / fit["slope"]),
             "cpu_hours": 20.0 * math.exp((math.log(1.0) - fit["intercept"]) / fit["slope"]) / tokens_per_s / 3600.0,
             "tokens_per_s": tokens_per_s, "chars_per_s": chars_per_s},
        ]
    with (RESULTS / "e8_projection.csv").open("w", newline="", encoding="utf-8") as fh:
        fields = ["target_bpc", "params", "tokens", "cpu_hours", "tokens_per_s", "chars_per_s"]
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for row in projection:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()})
    print("projection", json.dumps(projection, indent=2), flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=["samples", "ablation", "scale"])
    parser.add_argument("--run", default="word_s0")
    parser.add_argument("--best-run", default="word_s0")
    parser.add_argument("--prompt", default="il ")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.stage == "samples":
        samples(args)
    elif args.stage == "ablation":
        ablation(args)
    else:
        scale(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
