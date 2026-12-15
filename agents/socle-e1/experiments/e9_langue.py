"""E9 — BPE with explicit character fallback, long resumed runs.

The tokenizer is BPE 4 000 for words seen in training.  A word absent from the
training vocabulary is encoded one character at a time, so there is no silent
``<unk>``.  The model and vocabulary size are unchanged from E8 BPE.

A run is trained in 15-minute sessions.  ``--resume`` continues from the
checkpoint; the shell loop stops at the announced 60-minute cap or when the
session reports early stopping.  Every session writes one row to
``results/e9_runs.csv``.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
from pathlib import Path

import torch

from pulse.corpus import load_corpus
from pulse.langue import LangueConfig, build_model, evaluate_tokens, train_tokens
from pulse.tokenizer import BPETokenizer, BPECharFallback, TokenizedCorpus

ROOT = Path("data/corpus2")
RESULTS = Path("results")
RUNS = RESULTS / "e9_runs"
FIELDS = [
    "run", "seed", "chunk", "session_elapsed_s", "total_elapsed_s", "step",
    "tokens_seen", "chars_seen", "params", "val_bpc_eval", "val_bpc_full",
    "bits_per_token", "stop_reason", "best_step", "checkpoint",
    "oov_words", "oov_chars", "oov_word_rate",
]


def make_cfg(seed: int, minutes: float, patience: float = 0.5) -> LangueConfig:
    return LangueConfig(
        d_model=10,
        n_heads=2,
        n_subspaces=2,
        tie_output=True,
        adapter_hidden=1866,
        vocab_size=4000,
        tokenizer="bpe_oov",
        seq_len=128,
        batch_size=8,
        lr=3e-3,
        weight_decay=0.01,
        grad_clip=1.0,
        seed=int(seed),
        max_steps=2_000_000,
        max_seconds=float(minutes) * 60.0,
        eval_every=100,
        checkpoint_every=100,
        val_seq_len=128,
        val_batches=128,
        patience_fraction=float(patience),
    )


def build_data() -> None:
    corpus = load_corpus(ROOT)
    bpe = BPETokenizer.load(ROOT / "bpe.json")
    known = sorted(set(re.findall(r"[a-z]+", corpus.train)))
    fallback = BPECharFallback(bpe, known)
    fallback.save(ROOT / "bpe_oov.json")
    print(f"known words: {len(known)} | BPE vocab: {bpe.vocab_size}", flush=True)
    for split, text in (("train", corpus.train), ("val", corpus.val)):
        out = ROOT / f"tok_bpe_oov_{split}.pt"
        ids, lens = fallback.encode_with_lengths(text)
        stats = fallback.oov_stats(text)
        print(
            f"{split}: {len(ids)} tokens / {len(text)} chars "
            f"({len(ids)/len(text):.3f} token/char) | OOV words "
            f"{stats['oov_words']}/{stats['words']} ({stats['oov_word_rate']:.4%}) | "
            f"OOV chars {stats['oov_chars']}",
            flush=True,
        )
        torch.save({"ids": torch.tensor(ids, dtype=torch.long),
                    "lens": torch.tensor(lens, dtype=torch.long)}, out)
    train = torch.load(ROOT / "tok_bpe_oov_train.pt", weights_only=False)
    val = torch.load(ROOT / "tok_bpe_oov_val.pt", weights_only=False)
    TokenizedCorpus(
        name="bpe_oov",
        train_ids=train["ids"], val_ids=val["ids"],
        train_lens=train["lens"], val_lens=val["lens"],
        vocab_size=bpe.vocab_size,
    ).save(ROOT / "tok_bpe_oov.pt")
    for split in ("train", "val"):
        (ROOT / f"tok_bpe_oov_{split}.pt").unlink(missing_ok=True)
    print(f"wrote {ROOT / 'tok_bpe_oov.pt'}", flush=True)


def append_row(row: dict) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / "e9_runs.csv"
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in FIELDS})


def read_rows() -> list[dict]:
    path = RESULTS / "e9_runs.csv"
    if not path.exists():
        return []
    return list(csv.DictReader(path.open(encoding="utf-8")))


def train(args) -> None:
    data = TokenizedCorpus.load(ROOT / "tok_bpe_oov.pt")
    run = args.run or f"bpe_oov_s{args.seed}"
    run_dir = RUNS / run
    cfg = make_cfg(args.seed, args.minutes, args.patience)
    out = train_tokens(data, cfg, run_dir, resume=args.resume, verbose=True)
    full = evaluate_tokens(out["model"], data, cfg, max_batches=10**9)
    params = int(sum(p.numel() for p in out["model"].parameters()))
    fallback = BPECharFallback.load(ROOT / "bpe_oov.json", BPETokenizer.load(ROOT / "bpe.json"))
    corpus = load_corpus(ROOT)
    oov = fallback.oov_stats(corpus.val)
    rows = read_rows()
    chunk = 1 + sum(1 for r in rows if r["run"] == run)
    row = {
        "run": run,
        "seed": args.seed,
        "chunk": chunk,
        "session_elapsed_s": "",
        "total_elapsed_s": round(out["elapsed"], 1),
        "step": out["step"],
        "tokens_seen": out["tokens_seen"],
        "chars_seen": out["chars_seen"],
        "params": params,
        "val_bpc_eval": round(out["best_val_bpc"], 6),
        "val_bpc_full": round(full["val_bpc"], 6),
        "bits_per_token": round(full["val_bpc"] * float(data.val_lens.float().mean()), 6),
        "stop_reason": out["stop_reason"],
        "best_step": out["best_step"],
        "checkpoint": out["checkpoint"],
        "oov_words": oov["oov_words"],
        "oov_chars": oov["oov_chars"],
        "oov_word_rate": round(oov["oov_word_rate"], 6),
    }
    # Session time is the difference from the previous row of the same run.
    previous = [r for r in rows if r["run"] == run]
    if previous:
        row["session_elapsed_s"] = round(out["elapsed"] - float(previous[-1]["total_elapsed_s"]), 1)
    else:
        row["session_elapsed_s"] = round(out["elapsed"], 1)
    append_row(row)
    (run_dir / "summary.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
    print(json.dumps(row, indent=2), flush=True)


def full_eval(args) -> None:
    rows = [r for r in read_rows() if r["run"] == args.run]
    if not rows:
        raise SystemExit(f"unknown run {args.run}")
    row = rows[-1]
    data = TokenizedCorpus.load(ROOT / "tok_bpe_oov.pt")
    cfg = make_cfg(int(row["seed"]), 15.0)
    model = build_model(cfg)
    payload = torch.load(row["checkpoint"], map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model"])
    full = evaluate_tokens(model, data, cfg, max_batches=10**9)
    print(args.run, "full bpc", full["val_bpc"], "tokens", full["val_tokens"])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=["data", "train", "full-eval"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--minutes", type=float, default=15.0)
    parser.add_argument("--run", default="")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--patience", type=float, default=0.5)
    args = parser.parse_args()
    torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", "2")))
    if args.stage == "data":
        build_data()
    elif args.stage == "train":
        train(args)
    else:
        full_eval(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
