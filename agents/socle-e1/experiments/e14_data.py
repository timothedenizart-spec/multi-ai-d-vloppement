"""E14 — 15-minute continuation on a filtered short-sentence corpus.

Starting point: E13 current_120 (BPE 1 024, d_model=16, 2.170 bpc, B=0/30).
Filter criterion is written before training to results/e14_filter_rule.txt.
Validation and test stay the original frozen sets, so bpc is comparable.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from pulse.corpus import corpus_trigrams, load_corpus, load_dictionary, tokenize_words
from pulse.langue import (LangueConfig, build_model, evaluate_tokens, sample_metrics,
                          sample_token_texts)
from pulse.tokenizer import (BPETokenizer, BPECharFallback, TokenizedCorpus,
                             token_batch)

ROOT = Path("data/corpus2")
RESULTS = Path("results")
RUN = RESULTS / "e14_runs/data_filtered_s0"
CKPT = RESULTS / "e13_runs/s0/current_120.pt"
TEST = ROOT / "e10_test_phrases.csv"
SHA = "1153f2ff98ed8f64e2b2c0ebefd2359f1995375073cc822156272049315b5c30"
MAX_WORDS = 12
MIN_WORDS = 5
MAX_CHARS = 90


def criterion() -> str:
    return (
        "Filtre E14, écrit avant le run.\n"
        "Phrase retenue si : 5 à 12 mots (maximum fixé à 12), 90 caractères au plus,\n"
        "aucune virgule, aucun chiffre, aucun guillemet, aucun deux-points ou\n"
        "point-virgule, tous les mots dans le dictionnaire français fourni,\n"
        "aucun mot de plus de 12 lettres, aucune répétition immédiate du même mot.\n"
        "Les phrases sont jointes par un espace. Validation et test inchangés.\n"
    )


def filtered_text(corpus) -> tuple[str, int, int]:
    keep = []
    total = 0
    for sentence in re.split(r"(?<=[.!?])\s+", corpus.train):
        sentence = sentence.strip()
        total += 1
        if not sentence or len(sentence) > MAX_CHARS:
            continue
        if any(c in sentence for c in ",;:!?\"0123456789"):
            continue
        if not re.fullmatch(r"[a-z' ]+\.?", sentence):
            continue
        words = tokenize_words(sentence)
        if not (MIN_WORDS <= len(words) <= MAX_WORDS):
            continue
        if any(len(w) > 12 for w in words):
            continue
        if any(a == b for a, b in zip(words, words[1:])):
            continue
        if any(w not in DICTIONARY for w in words):
            continue
        keep.append(sentence)
    return " ".join(keep), total, len(keep)


@torch.no_grad()
def test_metrics(model, tok) -> dict:
    rows = list(csv.DictReader(TEST.open(encoding="utf-8")))
    total_nll = total_chars = 0
    per = []
    for row in rows:
        ids, lens = tok.encode_with_lengths(row["text"])
        x = torch.tensor([ids[:-1]], dtype=torch.long)
        y = torch.tensor([ids[1:]], dtype=torch.long)
        yl = torch.tensor([lens[1:]], dtype=torch.long)
        logits = model(x)["logits"]
        nll = float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                    y.reshape(-1), reduction="sum"))
        chars = int(yl.sum())
        total_nll += nll; total_chars += chars
        per.append({"id": row["id"], "text": row["text"], "chars": chars,
                    "nll_nats": round(nll, 6),
                    "bpc": round(nll / (chars * math.log(2.0)), 6)})
    path = RESULTS / "e14_test_filtered_s0.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(per[0])); w.writeheader(); w.writerows(per)
    return {"bpc": total_nll / (total_chars * math.log(2.0)), "chars": total_chars,
            "ppl_char": math.exp(total_nll / total_chars)}


def samples(model, tok, dictionary, trigrams) -> tuple[str, str]:
    texts = sample_token_texts(model, tok, ["il "] * 30, n_chars=120,
                               temperature=0.7, seed=100, max_new_tokens=600)
    txt = RUN / "samples.txt"; csv_path = RUN / "samples.csv"
    txt.write_text("\n".join(f"{i:02d}. {t}" for i, t in enumerate(texts, 1)),
                   encoding="utf-8")
    rows = []
    for i, text in enumerate(texts, 1):
        m = sample_metrics([text], dictionary, trigrams, unknown_marker="?")
        rows.append({"sample": i, "text": text,
                     "word_validity": round(m["word_validity"], 6),
                     "trigram_hit_rate": round(m["trigram_hit_rate"], 6),
                     "sentence_rate": round(m["sentence_rate"], 6)})
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    return str(txt), str(csv_path)


def main() -> int:
    global DICTIONARY
    parser = argparse.ArgumentParser()
    parser.add_argument("--minutes", type=float, default=15.0)
    parser.add_argument("--build-only", action="store_true")
    args = parser.parse_args()
    if hashlib.sha256(TEST.read_bytes()).hexdigest() != SHA:
        raise SystemExit("frozen test set changed")
    RUN.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "e14_filter_rule.txt").write_text(criterion(), encoding="utf-8")
    bpe = BPETokenizer.load(ROOT / "e10_bpe1024.json")
    tok = BPECharFallback.load(ROOT / "e10_bpe1024_oov.json", bpe)
    original = TokenizedCorpus.load(ROOT / "e10_tok.pt")
    corpus = load_corpus(ROOT)
    DICTIONARY = load_dictionary("data/corpus/dictionnaire.txt")
    text, total, kept = filtered_text(corpus)
    (ROOT / "e14_filtered_train.txt").write_text(text, encoding="utf-8")
    ids, lens = tok.encode_with_lengths(text)
    data = TokenizedCorpus(
        name="e14_filtered", train_ids=torch.tensor(ids, dtype=torch.long),
        val_ids=original.val_ids, train_lens=torch.tensor(lens, dtype=torch.long),
        val_lens=original.val_lens, vocab_size=1024,
    )
    (RESULTS / "e14_filter_stats.json").write_text(json.dumps({
        "sentences_total": total, "sentences_kept": kept,
        "train_chars": len(text), "train_tokens": len(ids),
        "max_words": MAX_WORDS, "min_words": MIN_WORDS, "max_chars": MAX_CHARS,
        "vocab": 1024,
    }, indent=2), encoding="utf-8")
    print(f"filtered: {kept}/{total} sentences, {len(text)} chars, {len(ids)} tokens", flush=True)
    if args.build_only:
        return 0
    saved = torch.load(CKPT, map_location="cpu", weights_only=False)
    cfg = LangueConfig.from_dict(saved["cfg"])
    model = build_model(cfg)
    model.load_state_dict(saved["model"])
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, nesterov=True)
    started = time.time(); step = 0; last_val = float("nan")
    log_path = RUN / "steps.csv"
    with log_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["step", "train_loss", "val_bpc", "elapsed_s"])
        writer.writeheader()
        model.train()
        while time.time() - started < args.minutes * 60.0:
            step += 1
            x, y, yl = token_batch(data, cfg.batch_size, cfg.seq_len, step, seed=cfg.seed)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)["logits"]
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            if step % 500 == 0:
                metrics = evaluate_tokens(model, original, cfg, max_batches=64)
                last_val = metrics["val_bpc"]
                writer.writerow({"step": step, "train_loss": round(float(loss), 6),
                                 "val_bpc": round(last_val, 6),
                                 "elapsed_s": round(time.time() - started, 1)})
                fh.flush()
                print(f"step {step} val_bpc {last_val:.6f} {time.time()-started:.1f}s", flush=True)
            if step >= cfg.max_steps:
                break
    elapsed = time.time() - started
    val = evaluate_tokens(model, original, cfg, max_batches=10**9)
    test = test_metrics(model, tok)
    dictionary = DICTIONARY
    trigrams = corpus_trigrams(corpus.train)
    txt, csv_path = samples(model, tok, dictionary, trigrams)
    params = int(sum(p.numel() for p in model.parameters()))
    row = {"run": "e14_data_filtered_s0", "init": str(CKPT), "seed": 0,
           "minutes": args.minutes, "step": step, "elapsed_s": round(elapsed, 1),
           "params": params, "val_bpc": round(val["val_bpc"], 6),
           "test_bpc": round(test["bpc"], 6), "test_ppl_char": round(test["ppl_char"], 4),
           "sentences_total": total, "sentences_kept": kept, "train_chars": len(text),
           "train_tokens": len(ids), "samples_txt": txt, "samples_csv": csv_path}
    torch.save({"model": model.state_dict(), "cfg": cfg.to_dict(), "row": row},
               RUN / "checkpoint.pt")
    (RUN / "summary.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
    print(json.dumps(row, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
