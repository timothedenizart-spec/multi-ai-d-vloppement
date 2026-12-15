"""E11 — 2x2 ablation: tokenizer (4000/1024) x optimizer (AdamW/SGD).

All cells use:
  * the same PULSE model size (125,104 parameters);
  * the same corpus2 train/validation split;
  * 8 sequences of 128 tokens per step, batch 8;
  * 15 minutes of wall clock, one thread per run;
  * constant learning rate, no warmup, no cosine schedule;
  * raw weights at evaluation (no EMA), because E9 reports raw weights.

The tokenizer is the only input representation that changes.  The adapter width
compensates the vocabulary size so the parameter count stays constant:
4000 tokens -> adapter 1866; 1024 tokens -> adapter 4842.

Each run writes its own directory and summary.  ``e11_collect.py`` joins the
summaries after the runs.  No E9 result file is written.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from pulse.corpus import corpus_trigrams, load_corpus, load_dictionary
from pulse.langue import (LangueConfig, build_model, evaluate_tokens,
                          sample_metrics, sample_token_texts)
from pulse.tokenizer import (BPETokenizer, BPECharFallback, TokenizedCorpus,
                             token_batch)

ROOT = Path("data/corpus2")
RESULTS = Path("results")
TEST = ROOT / "e10_test_phrases.csv"


def make_cfg(tokenizer: str, optimizer: str, seed: int, minutes: float,
             d_model: int = 10, adapter_hidden: int | None = None) -> LangueConfig:
    if tokenizer == "bpe4000":
        vocab, adapter = 4000, 1866
    elif tokenizer == "bpe1024":
        vocab, adapter = 1024, 4842
    else:
        raise ValueError(tokenizer)
    if adapter_hidden is not None:
        adapter = int(adapter_hidden)
    if optimizer == "adamw":
        lr, wd = 3e-3, 0.01
    elif optimizer == "sgd":
        lr, wd = 1.0, 0.0
    else:
        raise ValueError(optimizer)
    return LangueConfig(
        d_model=int(d_model), n_heads=2, n_subspaces=2, tie_output=True,
        adapter_hidden=adapter, vocab_size=vocab,
        tokenizer=f"{tokenizer}_oov", seq_len=128, batch_size=8,
        lr=lr, weight_decay=wd, grad_clip=1.0, seed=int(seed),
        max_steps=2_000_000, max_seconds=float(minutes) * 60.0,
        eval_every=500, checkpoint_every=500, val_seq_len=128, val_batches=64,
    )


def load_inputs(tokenizer: str):
    if tokenizer == "bpe4000":
        bpe = BPETokenizer.load(ROOT / "bpe.json")
        tok = BPECharFallback.load(ROOT / "bpe_oov.json", bpe)
        data = TokenizedCorpus.load(ROOT / "tok_bpe_oov.pt")
    elif tokenizer == "bpe1024":
        bpe = BPETokenizer.load(ROOT / "e10_bpe1024.json")
        tok = BPECharFallback.load(ROOT / "e10_bpe1024_oov.json", bpe)
        data = TokenizedCorpus.load(ROOT / "e10_tok.pt")
    else:
        raise ValueError(tokenizer)
    return tok, data


def optimizer_for(model, name: str):
    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    if name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=1.0, momentum=0.9,
                              nesterov=True, weight_decay=0.0)
    raise ValueError(name)


@torch.no_grad()
def test_metrics(model, tok, minutes: float, seed: int) -> tuple[dict, list[dict]]:
    rows = list(csv.DictReader(TEST.open(encoding="utf-8")))
    total_nll = total_chars = total_tokens = 0
    per = []
    for row in rows:
        text = row["text"]
        ids, lens = tok.encode_with_lengths(text)
        if len(ids) < 2:
            raise ValueError("short test phrase")
        x = torch.tensor([ids[:-1]], dtype=torch.long)
        y = torch.tensor([ids[1:]], dtype=torch.long)
        yl = torch.tensor([lens[1:]], dtype=torch.long)
        logits = model(x)["logits"]
        nll = float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                    y.reshape(-1), reduction="sum"))
        chars = int(yl.sum())
        total_nll += nll
        total_chars += chars
        total_tokens += len(ids) - 1
        per.append({
            "id": row["id"], "text": text, "chars": chars, "tokens": len(ids) - 1,
            "nll_nats": round(nll, 6), "bpc": round(nll / (chars * math.log(2.0)), 6),
            "ppl_char": round(math.exp(nll / chars), 6),
        })
    summary = {
        "seed": seed, "minutes": minutes, "phrases": len(rows),
        "chars": total_chars, "tokens": total_tokens,
        "nll_nats": total_nll,
        "bpc": total_nll / (total_chars * math.log(2.0)),
        "ppl_char": math.exp(total_nll / total_chars),
        "ppl_token": math.exp(total_nll / total_tokens),
    }
    return summary, per


def train(args) -> None:
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    cfg = make_cfg(args.tokenizer, args.optimizer, args.seed, args.minutes,
                   d_model=args.d_model, adapter_hidden=args.adapter_hidden)
    tok, data = load_inputs(args.tokenizer)
    run = args.run or f"{args.tokenizer}_{args.optimizer}_s{args.seed}"
    run_dir = RESULTS / "e11_runs" / run
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = run_dir / "checkpoint.pt"
    model = build_model(cfg)
    params = int(sum(p.numel() for p in model.parameters()))
    optimizer = optimizer_for(model, args.optimizer)
    step = 0
    tokens_seen = chars_seen = 0
    pending: list[float] = []
    started = time.time()
    log_path = run_dir / "steps.csv"
    log_fh = log_path.open("w", newline="", encoding="utf-8")
    writer = csv.DictWriter(log_fh, fieldnames=[
        "step", "train_loss", "val_bpc", "lr", "grad_norm", "elapsed_s",
        "tokens_seen", "chars_seen"])
    writer.writeheader()
    last_val = float("nan")
    last_train = float("nan")
    target = args.minutes * 60.0
    model.train()
    while step < cfg.max_steps:
        elapsed = time.time() - started
        if elapsed >= target:
            break
        step += 1
        x, y, yl = token_batch(data, cfg.batch_size, cfg.seq_len, step, seed=cfg.seed)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)["logits"]
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip))
        optimizer.step()
        tokens_seen += int(y.numel())
        chars_seen += int(yl.sum())
        pending.append(float(loss.detach()))
        if step % cfg.eval_every == 0:
            metrics = evaluate_tokens(model, data, cfg, max_batches=64)
            last_val = metrics["val_bpc"]
            last_train = sum(pending) / len(pending)
            writer.writerow({
                "step": step, "train_loss": last_train, "val_bpc": last_val,
                "lr": cfg.lr, "grad_norm": grad_norm,
                "elapsed_s": time.time() - started,
                "tokens_seen": tokens_seen, "chars_seen": chars_seen,
            })
            log_fh.flush()
            pending.clear()
            print(f"step {step:>6} | train {last_train:.3f} | val_bpc {last_val:.6f} | "
                  f"{time.time() - started:6.1f}s", flush=True)
    elapsed = time.time() - started
    full = evaluate_tokens(model, data, cfg, max_batches=10**9)
    test, per = test_metrics(model, tok, args.minutes, args.seed)
    with (run_dir / "test_phrases.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(per[0])); w.writeheader(); w.writerows(per)
    sample_info = {}
    if args.samples:
        dictionary = load_dictionary("data/corpus/dictionnaire.txt")
        corpus = load_corpus(ROOT)
        trigrams = corpus_trigrams(corpus.train)
        texts = sample_token_texts(model, tok, ["il "] * 30, n_chars=120,
                                   temperature=0.7, seed=args.seed + 100,
                                   max_new_tokens=600)
        text_path = run_dir / "samples.txt"
        text_path.write_text("\n".join(f"{i:02d}. {t}" for i, t in enumerate(texts, 1)),
                             encoding="utf-8")
        sample_rows = []
        for i, text in enumerate(texts, 1):
            m = sample_metrics([text], dictionary, trigrams, unknown_marker="?")
            sample_rows.append({"sample": i, "text": text,
                                "word_validity": round(m["word_validity"], 6),
                                "trigram_hit_rate": round(m["trigram_hit_rate"], 6),
                                "sentence_rate": round(m["sentence_rate"], 6)})
        with (run_dir / "samples.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(sample_rows[0])); w.writeheader(); w.writerows(sample_rows)
        sample_info = {"samples": str(text_path), "samples_csv": str(run_dir / "samples.csv")}
    row = {
        "run": run, "tokenizer": args.tokenizer, "optimizer": args.optimizer,
        "seed": args.seed, "minutes": args.minutes,
        "step": step, "elapsed_s": round(elapsed, 1),
        "tokens_seen": tokens_seen, "chars_seen": chars_seen, "params": params,
        "val_nll_nats": full["val_loss"] * full["val_tokens"],
        "val_tokens": full["val_tokens"], "val_chars": full["val_chars"],
        "val_bpc": round(full["val_bpc"], 6),
        "val_bits_per_token": round(full["val_loss"] / math.log(2.0), 6),
        "val_chars_per_token": round(full["val_chars"] / full["val_tokens"], 6),
        "train_loss": round(last_train, 6),
        "test_bpc": round(test["bpc"], 6),
        "test_ppl_char": round(test["ppl_char"], 4),
        "test_chars": test["chars"], "test_tokens": test["tokens"],
        "lr": cfg.lr, "weight_decay": cfg.weight_decay,
        "momentum": 0.9 if args.optimizer == "sgd" else 0.0,
        "nesterov": bool(args.optimizer == "sgd"),
        "batch_size": cfg.batch_size, "seq_len": cfg.seq_len,
        "warmup": False, "cosine": False, "ema": False,
        "checkpoint": str(ckpt_path),
        "d_model": cfg.d_model, "adapter_hidden": cfg.adapter_hidden,
        **sample_info,
    }
    torch.save({"model": model.state_dict(), "cfg": cfg.to_dict(), "step": step,
                "elapsed": elapsed, "tokens_seen": tokens_seen,
                "chars_seen": chars_seen, "row": row}, ckpt_path)
    (run_dir / "summary.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
    log_fh.close()
    print(json.dumps(row, indent=2), flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", choices=["bpe4000", "bpe1024"], required=True)
    parser.add_argument("--optimizer", choices=["adamw", "sgd"], required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--minutes", type=float, default=15.0)
    parser.add_argument("--run", default="")
    parser.add_argument("--d-model", type=int, default=10)
    parser.add_argument("--adapter-hidden", type=int, default=None)
    parser.add_argument("--samples", action="store_true")
    args = parser.parse_args()
    train(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
