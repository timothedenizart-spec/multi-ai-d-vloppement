"""E8 — language piece 2: x10 corpus, tokenizers, long runs, ablations.

The script is deliberately stage-based so a run can be resumed or repeated
without rebuilding the corpus or the tokenizers.

Examples::

    python experiments/e8_langue.py --stage byte-data
    python experiments/e8_langue.py --stage train --variant bpe --minutes 20 --seed 0
    python experiments/e8_langue.py --stage refs
    python experiments/e8_langue.py --stage full-eval --run bpe_s0
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from pathlib import Path

import torch

from pulse import corpus as corpus_mod
from pulse.corpus import load_corpus, load_dictionary, corpus_trigrams
from pulse.langue import (
    CharNgram,
    GRULM,
    LangueConfig,
    build_model,
    evaluate_tokens,
    sample_metrics,
    train_tokens,
    UniformByte,
    validation_sequences,
)
from pulse.tokenizer import BPETokenizer, TokenizedCorpus, WordTokenizer

ROOT = Path("data/corpus2")
P1 = Path("data/corpus")
RESULTS = Path("results")
RUNS = RESULTS / "e8_runs"

# Exact equal-budget models.  The adapter hidden width is chosen from the
# measured non-adapter count so each model lands within 0.05 % of 125,100.
VARIANTS = {
    "byte": dict(
        data="tok_byte.pt", vocab_size=256, d_model=68, n_heads=4,
        n_subspaces=4, tie_output=True, adapter_hidden=128,
    ),
    "bpe": dict(
        data="tok_bpe.pt", vocab_size=4000, d_model=10, n_heads=2,
        n_subspaces=2, tie_output=True, adapter_hidden=1866,
    ),
    "word": dict(
        data="tok_word.pt", vocab_size=8000, d_model=5, n_heads=1,
        n_subspaces=1, tie_output=True, adapter_hidden=3320,
    ),
}

FIELDS = [
    "run", "variant", "seed", "data", "params", "minutes", "steps", "elapsed_s",
    "tokens_seen", "chars_seen", "tokens_per_s", "chars_per_s", "val_bpc_eval",
    "val_bpc_full", "bits_per_token", "stop_reason", "best_step", "checkpoint", "notes",
]


def gru_widths(vocab_size: int) -> tuple[int, int]:
    """The GRU widths used by ``train_variant`` for each vocabulary size."""
    if vocab_size <= 256:
        return 64, 128
    if vocab_size <= 4000:
        return 15, 15
    return 8, 8


def ensure_byte_data() -> None:
    out = ROOT / "tok_byte.pt"
    if out.exists():
        print(f"byte data exists: {out}")
        return
    corpus = load_corpus(ROOT)
    train = torch.tensor(list(corpus.train_bytes), dtype=torch.long)
    val = torch.tensor(list(corpus.val_bytes), dtype=torch.long)
    TokenizedCorpus(
        name="byte", train_ids=train, val_ids=val,
        train_lens=torch.ones_like(train), val_lens=torch.ones_like(val),
        vocab_size=256,
    ).save(out)
    print(f"byte data: {train.numel()} train / {val.numel()} val -> {out}")


def append_summary(row: dict) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / "e8_langue.csv"
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in FIELDS})


def read_summary() -> list[dict]:
    path = RESULTS / "e8_langue.csv"
    if not path.exists():
        return []
    return list(csv.DictReader(path.open(encoding="utf-8")))


def make_cfg(kwargs: dict, minutes: float, seed: int) -> LangueConfig:
    return LangueConfig(
        d_model=int(kwargs["d_model"]),
        n_heads=int(kwargs["n_heads"]),
        n_subspaces=int(kwargs["n_subspaces"]),
        tie_output=bool(kwargs.get("tie_output", False)),
        adapter_hidden=int(kwargs.get("adapter_hidden", 0)),
        vocab_size=int(kwargs["vocab_size"]),
        tokenizer=str(kwargs.get("tokenizer", "bpe")),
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
        patience_fraction=0.15,
    )


def train_variant(
    variant: str,
    *,
    minutes: float,
    seed: int,
    data_path: Path | None = None,
    run_name: str | None = None,
    resume: bool = False,
    model_kind: str = "pulse",
    overrides: dict | None = None,
    notes: str | None = None,
) -> dict:
    kwargs = dict(VARIANTS[variant])
    if overrides:
        kwargs.update({k: v for k, v in overrides.items() if v is not None})
    data_file = data_path or (ROOT / kwargs.pop("data"))
    data = TokenizedCorpus.load(data_file)
    run_name = run_name or f"{variant}_s{seed}"
    run_dir = RUNS / run_name
    cfg = make_cfg(kwargs, minutes, seed)
    if model_kind == "gru":
        # Architecture reference with nearly the same parameter count as the
        # equal-budget PULSE.  Byte uses the piece-1 widths; token views use a
        # narrower embedding/hidden state because the vocabulary is larger.
        gd, gh = gru_widths(data.vocab_size)
        model = GRULM(data.vocab_size, d_model=gd, hidden=gh)
        cfg = LangueConfig(
            d_model=gd, n_heads=1, n_subspaces=1, vocab_size=data.vocab_size,
            tokenizer=variant, seq_len=128, batch_size=8, lr=3e-3,
            seed=seed, max_steps=2_000_000, max_seconds=minutes * 60.0,
            eval_every=100, checkpoint_every=100, val_seq_len=128,
            val_batches=128, patience_fraction=0.15,
        )
    else:
        model = None
    out = train_tokens(
        data, cfg, run_dir, resume=resume, model=model, verbose=True
    )
    full = evaluate_tokens(out["model"], data, cfg, max_batches=10**9)
    params = int(sum(p.numel() for p in out["model"].parameters()))
    row = {
        "run": run_name,
        "variant": variant,
        "seed": seed,
        "data": str(data_file),
        "params": params,
        "minutes": round(out["elapsed"] / 60.0, 2),
        "steps": out["step"],
        "elapsed_s": round(out["elapsed"], 1),
        "tokens_seen": out["tokens_seen"],
        "chars_seen": out["chars_seen"],
        "tokens_per_s": round(out["tokens_seen"] / out["elapsed"], 2) if out["elapsed"] else 0,
        "chars_per_s": round(out["chars_seen"] / out["elapsed"], 2) if out["elapsed"] else 0,
        "val_bpc_eval": round(out["best_val_bpc"], 6),
        "val_bpc_full": round(full["val_bpc"], 6),
        "bits_per_token": round(full["val_bpc"] * float(data.val_lens.float().mean()), 6),
        "stop_reason": out["stop_reason"],
        "best_step": out["best_step"],
        "checkpoint": out["checkpoint"],
        "notes": notes or model_kind,
    }
    append_summary(row)
    (run_dir / "summary.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
    print(json.dumps(row, indent=2), flush=True)
    return row


def refs() -> None:
    corpus = load_corpus(ROOT)
    cfg = LangueConfig(val_seq_len=128, val_batches=32)
    uniform = UniformByte(corpus.train_bytes)
    print("uniform byte bpc", uniform.evaluate(corpus.val_bytes), flush=True)
    ng = CharNgram(3).fit(corpus.train_bytes)
    seqs = validation_sequences(corpus, cfg)
    bpc32 = ng.bits_per_char_windows(seqs)
    bpc_full = ng.bits_per_char(corpus.val_bytes)
    print(f"char 3-gram: 32 windows {bpc32:.6f} | full {bpc_full:.6f}", flush=True)
    rows = [
        {"kind": "uniform_byte", "bpc": uniform.bpc, "detail": "33-symbol uniform"},
        {"kind": "char3gram", "bpc": bpc32, "detail": "same 32 windows"},
        {"kind": "char3gram_full", "bpc": bpc_full, "detail": "full validation"},
    ]
    # Uniform token references: log2(V) per token divided by observed chars/token.
    for name in ("bpe", "word"):
        data = TokenizedCorpus.load(ROOT / f"tok_{name}.pt")
        avg = float(data.val_lens.float().mean())
        bpc = math.log2(data.vocab_size) / avg
        rows.append({"kind": f"uniform_{name}", "bpc": bpc,
                     "detail": f"log2({data.vocab_size})/{avg:.3f} chars per token"})
    path = RESULTS / "e8_refs.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["kind", "bpc", "detail"])
        w.writeheader()
        for row in rows:
            w.writerow({**row, "bpc": round(float(row["bpc"]), 6)})
    print(f"refs -> {path}", flush=True)


def train(args) -> None:
    overrides = {}
    if args.d is not None:
        overrides["d_model"] = args.d
    if args.heads is not None:
        overrides["n_heads"] = args.heads
    if args.subspaces is not None:
        overrides["n_subspaces"] = args.subspaces
    if args.adapter is not None:
        overrides["adapter_hidden"] = args.adapter
    if args.no_tie:
        overrides["tie_output"] = False
    train_variant(
        args.variant, minutes=args.minutes, seed=args.seed,
        run_name=args.run or None, resume=args.resume, model_kind=args.model,
        data_path=Path(args.data) if args.data else None,
        overrides=overrides or None, notes=args.notes or None,
    )


def full_eval(args) -> None:
    rows = read_summary()
    row = next((r for r in rows if r["run"] == args.run), None)
    if row is None:
        raise SystemExit(f"unknown run {args.run}")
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
    full = evaluate_tokens(model, data, cfg, max_batches=10**9)
    print(args.run, "full bpc", full["val_bpc"], "tokens", full["val_tokens"])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=["byte-data", "train", "refs", "full-eval"])
    parser.add_argument("--variant", default="bpe")
    parser.add_argument("--minutes", type=float, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--run", default="")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--model", default="pulse", choices=["pulse", "gru"])
    parser.add_argument("--data", default="", help="override tokenized .pt file")
    parser.add_argument("--d", type=int, default=None)
    parser.add_argument("--heads", type=int, default=None)
    parser.add_argument("--subspaces", type=int, default=None)
    parser.add_argument("--adapter", type=int, default=None)
    parser.add_argument("--no-tie", action="store_true")
    parser.add_argument("--notes", default="")
    args = parser.parse_args()
    torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", "2")))
    if args.stage == "byte-data":
        ensure_byte_data()
    elif args.stage == "refs":
        refs()
    elif args.stage == "train":
        train(args)
    elif args.stage == "full-eval":
        full_eval(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
