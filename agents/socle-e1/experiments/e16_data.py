"""E16 — low-learning-rate continuation on the filtered short corpus.

Protocol, written before the first run:
  * start: E13 current_120 (2.170150 val bpc);
  * data: data/corpus2/e14_filtered_train.txt (9 402 sentences, <=12 words);
  * optimizer: SGD momentum 0.9, lr 0.003 cosine to 0.0003 over 900 s;
  * stop: max 900 s, or first full validation bpc outside [2.12, 2.22];
  * two seeds 0 and 1; validation and test stay the original frozen sets.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from pulse.corpus import corpus_trigrams, load_corpus, load_dictionary
from pulse.langue import LangueConfig, build_model, evaluate_tokens, sample_metrics, sample_token_texts
from pulse.tokenizer import BPETokenizer, BPECharFallback, TokenizedCorpus, token_batch

ROOT = Path("data/corpus2")
RESULTS = Path("results")
FILTERED = ROOT / "e14_filtered_train.txt"
CKPT = RESULTS / "e13_runs/s0/current_120.pt"
TEST = ROOT / "e10_test_phrases.csv"
SHA = "1153f2ff98ed8f64e2b2c0ebefd2359f1995375073cc822156272049315b5c30"
BAND = (2.12, 2.22)


def lr_at(t: float, lr_max: float, lr_min: float) -> float:
    progress = min(1.0, max(0.0, t / 900.0))
    return lr_min + (lr_max - lr_min) * 0.5 * (1.0 + math.cos(math.pi * progress))


def tok_load():
    bpe = BPETokenizer.load(ROOT / "e10_bpe1024.json")
    return BPECharFallback.load(ROOT / "e10_bpe1024_oov.json", bpe)


@torch.no_grad()
def test_metrics(model, tok) -> dict:
    rows = list(csv.DictReader(TEST.open(encoding="utf-8")))
    total_nll = total_chars = 0
    for row in rows:
        ids, lens = tok.encode_with_lengths(row["text"])
        x = torch.tensor([ids[:-1]], dtype=torch.long)
        y = torch.tensor([ids[1:]], dtype=torch.long)
        yl = torch.tensor([lens[1:]], dtype=torch.long)
        logits = model(x)["logits"]
        nll = float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                    y.reshape(-1), reduction="sum"))
        total_nll += nll
        total_chars += int(yl.sum())
    return {"bpc": total_nll / (total_chars * math.log(2.0))}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--minutes", type=float, default=15.0)
    parser.add_argument("--lr-max", type=float, default=0.003)
    parser.add_argument("--lr-min", type=float, default=0.0003)
    parser.add_argument("--tag", default="lr003")
    # Protocol B was written after the lr003 runs left the band at +0.050 bit.
    # It uses half the learning rate and the same stop band.
    args = parser.parse_args()
    if hashlib.sha256(TEST.read_bytes()).hexdigest() != SHA:
        raise SystemExit("frozen test changed")
    run = RESULTS / "e16_runs" / f"data_{args.tag}_s{args.seed}"
    run.mkdir(parents=True, exist_ok=True)
    tok = tok_load()
    saved = torch.load(CKPT, map_location="cpu", weights_only=False)
    cfg = LangueConfig.from_dict(saved["cfg"])
    model = build_model(cfg)
    model.load_state_dict(saved["model"])
    original = TokenizedCorpus.load(ROOT / "e10_tok.pt")
    text = FILTERED.read_text(encoding="utf-8")
    ids, lens = tok.encode_with_lengths(text)
    data = TokenizedCorpus(
        name="e14_filtered", train_ids=torch.tensor(ids, dtype=torch.long),
        val_ids=original.val_ids, train_lens=torch.tensor(lens, dtype=torch.long),
        val_lens=original.val_lens, vocab_size=1024,
    )
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr_max, momentum=0.9, nesterov=True)
    started = time.time()
    step = 0
    tokens_seen = chars_seen = 0
    stop_reason = "time"
    history = []
    log_path = run / "steps.csv"
    with log_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["step", "train_loss", "val_bpc", "lr", "elapsed_s"])
        writer.writeheader()
        model.train()
        while time.time() - started < args.minutes * 60.0:
            step += 1
            elapsed = time.time() - started
            lr = lr_at(elapsed, args.lr_max, args.lr_min)
            for group in optimizer.param_groups:
                group["lr"] = lr
            x, y, yl = token_batch(data, cfg.batch_size, cfg.seq_len, step,
                                   seed=args.seed * 1_000_003 + step)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)["logits"]
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            tokens_seen += int(y.numel())
            chars_seen += int(yl.sum())
            if step % 200 == 0:
                val = evaluate_tokens(model, original, cfg, max_batches=10**9)
                history.append({"step": step, "val_bpc": round(val["val_bpc"], 6),
                                "lr": round(lr, 7), "elapsed_s": round(time.time() - started, 1)})
                writer.writerow({"step": step, "train_loss": round(float(loss.detach()), 6),
                                 "val_bpc": round(val["val_bpc"], 6),
                                 "lr": round(lr, 7), "elapsed_s": round(time.time() - started, 1)})
                fh.flush()
                print(f"step {step} val_bpc {val['val_bpc']:.6f} lr {lr:.6f} {time.time()-started:.1f}s", flush=True)
                if not (BAND[0] <= val["val_bpc"] <= BAND[1]):
                    stop_reason = "outside_band"
                    break
            if step >= cfg.max_steps:
                stop_reason = "max_steps"
                break
    elapsed = time.time() - started
    val = evaluate_tokens(model, original, cfg, max_batches=10**9)
    test = test_metrics(model, tok)
    dictionary = load_dictionary("data/corpus/dictionnaire.txt")
    corpus = load_corpus(ROOT)
    trigrams = corpus_trigrams(corpus.train)
    texts = sample_token_texts(model, tok, ["il"] * 30, n_chars=120,
                               temperature=0.7, seed=100, max_new_tokens=600)
    samples_txt = run / "samples.txt"
    samples_txt.write_text("\n".join(f"{i:02d}. {t}" for i, t in enumerate(texts, 1)),
                           encoding="utf-8")
    sample_rows = []
    for i, t in enumerate(texts, 1):
        m = sample_metrics([t], dictionary, trigrams, unknown_marker="?")
        sample_rows.append({"sample": i, "text": t,
                            "word_validity": round(m["word_validity"], 6),
                            "trigram_hit_rate": round(m["trigram_hit_rate"], 6),
                            "sentence_rate": round(m["sentence_rate"], 6)})
    with (run / "samples.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(sample_rows[0])); w.writeheader(); w.writerows(sample_rows)
    row = {"run": f"data_{args.tag}_s{args.seed}", "seed": args.seed, "init": str(CKPT),
           "minutes": args.minutes, "step": step, "elapsed_s": round(elapsed, 1),
           "lr_max": args.lr_max, "lr_min": args.lr_min, "band": list(BAND),
           "stop_reason": stop_reason, "val_bpc": round(val["val_bpc"], 6),
           "test_bpc": round(test["bpc"], 6), "tokens_seen": tokens_seen,
           "chars_seen": chars_seen, "params": int(sum(p.numel() for p in model.parameters())),
           "samples_txt": str(samples_txt), "history": history}
    torch.save({"model": model.state_dict(), "cfg": cfg.to_dict(), "row": row},
               run / "checkpoint.pt")
    (run / "summary.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
    print(json.dumps(row, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
