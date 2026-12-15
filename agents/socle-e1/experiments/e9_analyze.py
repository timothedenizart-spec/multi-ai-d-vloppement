"""E9 analysis: held-out test set, samples, compute curve, projection gate."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path

import torch
import torch.nn.functional as F

from pulse.corpus import corpus_trigrams, load_corpus, load_dictionary
from pulse.langue import build_model, sample_metrics, sample_token_texts
from pulse.tokenizer import BPETokenizer, BPECharFallback, TokenizedCorpus
from experiments.e9_langue import ROOT, RESULTS, make_cfg, read_rows

OUT = RESULTS / "echantillons3"
TEST = ROOT / "test_phrases.csv"


def last_row(run: str) -> dict:
    rows = [r for r in read_rows() if r["run"] == run]
    if not rows:
        raise SystemExit(f"missing run {run}")
    return rows[-1]


def load_model(run: str):
    row = last_row(run)
    data = TokenizedCorpus.load(ROOT / "tok_bpe_oov.pt")
    cfg = make_cfg(int(row["seed"]), 15.0)
    model = build_model(cfg)
    payload = torch.load(row["checkpoint"], map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model"])
    model.eval()
    bpe = BPETokenizer.load(ROOT / "bpe.json")
    tok = BPECharFallback.load(ROOT / "bpe_oov.json", bpe)
    return model, data, tok, row


@torch.no_grad()
def text_nll(model, tok, text: str) -> dict:
    ids, lens = tok.encode_with_lengths(text)
    if len(ids) < 2:
        raise ValueError("text is too short")
    x = torch.tensor([ids[:-1]], dtype=torch.long)
    y = torch.tensor([ids[1:]], dtype=torch.long)
    yl = torch.tensor([lens[1:]], dtype=torch.long)
    logits = model(x)["logits"]
    nll = float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="sum"))
    chars = int(yl.sum())
    return {"nll": nll, "tokens": len(ids) - 1, "chars": chars,
            "bpc": nll / (chars * math.log(2.0)),
            "ppl_char": math.exp(nll / chars),
            "ppl_token": math.exp(nll / (len(ids) - 1))}


def test(args) -> None:
    model, _, tok, row = load_model(args.run)
    corpus = load_corpus(ROOT)
    trigrams = corpus_trigrams(corpus.train)
    phrases = list(csv.DictReader(TEST.open(encoding="utf-8")))
    per = []
    total_nll = total_chars = total_tokens = 0
    hit = total_tri = 0
    oov_words = 0
    words = 0
    for phrase in phrases:
        text = phrase["text"]
        m = text_nll(model, tok, text)
        total_nll += m["nll"]; total_chars += m["chars"]; total_tokens += m["tokens"]
        ws = re.findall(r"[a-z]+", text)
        tri = list(zip(ws, ws[1:], ws[2:]))
        hits = sum(1 for t in tri if t in trigrams)
        hit += hits; total_tri += len(tri)
        o = tok.oov_stats(text)
        oov_words += o["oov_words"]; words += o["words"]
        per.append({
            "id": phrase["id"], "text": text, "words": len(ws),
            "chars": m["chars"], "raw_chars": len(text), "tokens": m["tokens"],
            "bpc": round(m["bpc"], 6),
            "ppl_char": round(m["ppl_char"], 4), "ppl_token": round(m["ppl_token"], 4),
            "trigram_hits": hits, "trigrams": len(tri),
            "trigram_rate": round(hits / len(tri), 6) if tri else 0.0,
            "oov_words": o["oov_words"],
        })
    summary = {
        "run": args.run, "seed": row["seed"], "phrases": len(phrases),
        "chars": total_chars, "raw_chars": sum(len(p["text"]) for p in phrases),
        "tokens": total_tokens,
        "bpc": round(total_nll / (total_chars * math.log(2.0)), 6),
        "ppl_char": round(math.exp(total_nll / total_chars), 4),
        "ppl_token": round(math.exp(total_nll / total_tokens), 4),
        "trigram_rate": round(hit / total_tri, 6) if total_tri else 0.0,
        "trigrams": total_tri,
        "oov_word_rate": round(oov_words / words, 6) if words else 0.0,
    }
    per_path = RESULTS / f"e9_test_{args.run}.csv"
    with per_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(per[0])); w.writeheader(); w.writerows(per)
    if args.run == "bpe_oov_s0":
        (RESULTS / "e9_test.csv").write_bytes(per_path.read_bytes())
    summary_path = RESULTS / "e9_test_summary.csv"
    old = []
    if summary_path.exists():
        old = [r for r in csv.DictReader(summary_path.open(encoding="utf-8")) if r["run"] != args.run]
    with summary_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary)); w.writeheader()
        w.writerows(old + [summary])
    print(json.dumps(summary, indent=2), flush=True)


def samples(args) -> None:
    model, _, tok, row = load_model(args.run)
    dictionary = load_dictionary("data/corpus/dictionnaire.txt")
    corpus = load_corpus(ROOT)
    trigrams = corpus_trigrams(corpus.train)
    OUT.mkdir(parents=True, exist_ok=True)
    rule = OUT / "regle_b.txt"
    rule.write_text(
        "Règle B, écrite avant la lecture des échantillons.\n"
        "Un échantillon vaut 1 si, hors invite « il », il contient au moins une\n"
        "phrase ou un segment de 4 mots français ou plus, grammaticalement correct,\n"
        "sans mot inventé, sans répétition immédiate d'un mot ou d'un trigramme, et\n"
        "avec un sens complet. Les listes, les fragments et les boucles ne comptent\n"
        "pas. Un échantillon vaut au plus 1. Seuil B : 20 / 30.\n",
        encoding="utf-8",
    )
    texts = sample_token_texts(
        model, tok, ["il "] * 30, n_chars=120, temperature=0.7,
        seed=int(row["seed"]) + 100, max_new_tokens=600,
    )
    rows = []
    sample_path = OUT / ("bpe_oov_niveau_b_30.txt" if args.run == "bpe_oov_s0"
                         else f"{args.run}_niveau_b_30.txt")
    with sample_path.open("w", encoding="utf-8") as fh:
        for i, text in enumerate(texts, 1):
            fh.write(f"{i:02d}. {text.replace(chr(10), ' ')}\n")
            m = sample_metrics([text], dictionary, trigrams, unknown_marker="?")
            rows.append({
                "sample": i, "text": text.replace("\n", "\\n"),
                "word_validity": round(m["word_validity"], 6),
                "trigram_hit_rate": round(m["trigram_hit_rate"], 6),
                "sentence_rate": round(m["sentence_rate"], 6),
                "first_fault": round(m["mean_chars"], 3),
                "no_fault": int(m["no_fault"]),
            })
    with (RESULTS / f"e9_samples_{args.run}.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    if args.run == "bpe_oov_s0":
        with (RESULTS / "e9_samples.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"wrote {sample_path}", flush=True)


def curve(args) -> None:
    rows = []
    for run in args.runs.split(","):
        row = last_row(run)
        path = Path(row["checkpoint"]).parent / "steps.csv"
        evals = [r for r in csv.DictReader(path.open(encoding="utf-8"))
                 if r.get("evaluated") == "1" and r.get("val_bpc") not in ("", "nan")]
        for target in (60, 180, 600):
            near = min(evals, key=lambda r: abs(float(r["elapsed_s"]) - target))
            rows.append({"run": run, "seed": row["seed"], "target_s": target,
                         "actual_s": round(float(near["elapsed_s"]), 1),
                         "bpc": round(float(near["val_bpc"]), 6),
                         "step": near["step"]})
        final = max(evals, key=lambda r: float(r["elapsed_s"]))
        rows.append({"run": run, "seed": row["seed"], "target_s": "final",
                     "actual_s": round(float(final["elapsed_s"]), 1),
                     "bpc": round(float(final["val_bpc"]), 6),
                     "step": final["step"]})
    with (RESULTS / "e9_courbe.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(json.dumps(rows, indent=2), flush=True)


def projection(args) -> None:
    rows = list(csv.DictReader((RESULTS / "e9_courbe.csv").open(encoding="utf-8")))
    reasons = []
    for run in sorted({r["run"] for r in rows}):
        sub = [r for r in rows if r["run"] == run]
        final = [r for r in sub if r["target_s"] == "final"][0]
        late = [r for r in sub if r["target_s"] == "600"]
        if late and float(final["bpc"]) < float(late[0]["bpc"]) - 0.002:
            reasons.append(f"{run}: bpc still falling after 10 min "
                           f"({late[0]['bpc']} -> {final['bpc']})")
    status = "aucune projection credible" if reasons else "converged"
    with (RESULTS / "e9_projection.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["status", "reason"])
        w.writeheader()
        w.writerow({"status": status, "reason": " | ".join(reasons) if reasons else
                    "bpc stable over the last window; a fit could be attempted"})
    print(status, "|", " | ".join(reasons), flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=["test", "samples", "curve", "projection", "all"])
    parser.add_argument("--run", default="bpe_oov_s0")
    parser.add_argument("--runs", default="bpe_oov_s0,bpe_oov_s1")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.stage in ("test", "all"):
        test(args)
    if args.stage in ("samples", "all"):
        samples(args)
    if args.stage in ("curve", "all"):
        curve(args)
    if args.stage in ("projection", "all"):
        projection(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
