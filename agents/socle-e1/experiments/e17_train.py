"""E17 — baseline jeton-suivant et objectif segment de 4 jetons.

Protocole (écrit avant les runs complets) :
  * d48, BPE 1024, corpus2, AdamW lr 3e-3, batch 8, seq 128 par défaut ;
  * `--seq-len` change la fenêtre d'entraînement, sans paramètre de plus ;
  * `--threads` change seulement le calcul, pas le modèle ;
  * mêmes pas pour les deux objectifs, plafond mural réglé par `--minutes` ;
  * baseline : une entropie croisée sur t+1 ;
  * segment : quatre codes d'offset, somme des entropies croisées t+1..t+4 ;
  * deux graines par objectif, un run à la fois.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from experiments.e11_ablation import load_inputs, make_cfg, test_metrics
from pulse.corpus import corpus_trigrams, load_corpus, load_dictionary
from pulse.langue import build_model, evaluate_tokens, sample_metrics, sample_token_texts
from pulse.segment import SegmentPULSE
from pulse.tokenizer import token_batch

ROOT = Path("data/corpus2")
RESULTS = Path("results")
RUNS = RESULTS / "e17_runs"


def segment_batch(data, batch_size: int, seq_len: int, step: int, *, seed: int,
                  horizons: int = 4):
    """One batch with 4 future targets per position.

    The window holds ``seq_len + horizons`` tokens.  ``x`` is the first
    ``seq_len`` tokens; target k is ``x`` shifted by k, so no target can be read
    from the input at the same position.
    """
    values = data.train_ids
    lens = data.train_lens
    need = seq_len + horizons
    n = int(values.numel())
    if n <= need:
        raise ValueError("data too short")
    generator = torch.Generator(device="cpu").manual_seed(
        (int(seed) * 1_000_003 + int(step)) % (2**63 - 1)
    )
    starts = torch.randint(0, n - need, (batch_size,), generator=generator)
    rows = [values[o:o + need] for o in starts.tolist()]
    rows_l = [lens[o:o + need] for o in starts.tolist()]
    stacked = torch.stack(rows, dim=0)
    stacked_l = torch.stack(rows_l, dim=0)
    x = stacked[:, :seq_len].contiguous()
    targets = [stacked[:, k:k + seq_len].contiguous() for k in range(1, horizons + 1)]
    lengths = [stacked_l[:, k:k + seq_len] for k in range(1, horizons + 1)]
    return x, targets, lengths, int(stacked_l.sum())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--objective", choices=["next", "segment"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, default=4500)
    parser.add_argument("--minutes", type=float, default=15.0)
    parser.add_argument("--seq-len", type=int, default=128,
                        help="training context window in tokens (default 128)")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--d-model", type=int, default=48)
    parser.add_argument("--adapter-hidden", type=int, default=4842)
    parser.add_argument("--run", required=True)
    parser.add_argument("--samples", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(int(args.threads))
    torch.manual_seed(args.seed)
    cfg = make_cfg("bpe1024", "adamw", args.seed, args.minutes,
                   d_model=args.d_model, adapter_hidden=args.adapter_hidden)
    cfg.max_steps = int(args.steps)
    cfg.seq_len = int(args.seq_len)
    tok, data = load_inputs("bpe1024")
    run_dir = RUNS / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    base = build_model(cfg)
    model = SegmentPULSE(base, horizons=4) if args.objective == "segment" else base
    params = int(sum(p.numel() for p in model.parameters()))
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                                  weight_decay=cfg.weight_decay)
    step = 0
    tokens_seen = target_positions = chars_seen = target_chars = context_chars = 0
    pending: list[float] = []
    started = time.time()
    last_val = float("nan")
    last_train = float("nan")
    stop_reason = "steps"
    log_path = run_dir / "steps.csv"
    with log_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=[
            "step", "train_loss", "val_bpc", "lr", "grad_norm", "elapsed_s",
            "tokens_seen", "chars_seen"])
        writer.writeheader()
        model.train()
        while step < cfg.max_steps:
            if time.time() - started >= args.minutes * 60.0:
                stop_reason = "time"
                break
            step += 1
            optimizer.zero_grad(set_to_none=True)
            if args.objective == "next":
                x, y, yl = token_batch(data, cfg.batch_size, cfg.seq_len, step,
                                       seed=args.seed)
                logits = model(x)["logits"]
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                       y.reshape(-1))
                tokens_seen += int(y.numel())
                target_positions += int(y.numel())
                chars_seen += int(yl.sum())
                target_chars += int(yl.sum())
                context_chars += int(yl.sum())
                clip = 1.0
            else:
                x, targets, lengths, ctx = segment_batch(
                    data, cfg.batch_size, cfg.seq_len, step,
                    seed=args.seed, horizons=4)
                logits4 = model(x)["logits4"]
                loss = sum(
                    F.cross_entropy(logits4[k].reshape(-1, logits4.shape[-1]),
                                    targets[k].reshape(-1))
                    for k in range(4)
                )
                tokens_seen += int(targets[0].numel())
                target_positions += sum(int(t.numel()) for t in targets)
                chars_seen += int(lengths[0].sum())
                target_chars += sum(int(l.sum()) for l in lengths)
                context_chars += ctx
                # The sum is four times a one-step loss; a four-times larger
                # clip keeps the per-head gradient scale comparable.
                clip = 4.0
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), clip))
            optimizer.step()
            pending.append(float(loss.detach()))
            if step % 500 == 0:
                metrics = evaluate_tokens(model, data, cfg, max_batches=64)
                last_val = metrics["val_bpc"]
                last_train = sum(pending) / len(pending)
                writer.writerow({"step": step, "train_loss": last_train,
                                 "val_bpc": last_val, "lr": cfg.lr,
                                 "grad_norm": grad_norm,
                                 "elapsed_s": time.time() - started,
                                 "tokens_seen": tokens_seen,
                                 "chars_seen": chars_seen})
                fh.flush()
                pending.clear()
                print(f"step {step:>5} | train {last_train:.3f} | "
                      f"val_bpc {last_val:.6f} | {time.time()-started:6.1f}s",
                      flush=True)
                model.train()
    elapsed = time.time() - started
    full = evaluate_tokens(model, data, cfg, max_batches=10**9)
    test, per = test_metrics(model, tok, args.minutes, args.seed)
    with (run_dir / "test_phrases.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(per[0]))
        w.writeheader()
        w.writerows(per)
    sample_info = {}
    if args.samples:
        dictionary = load_dictionary("data/corpus/dictionnaire.txt")
        corpus = load_corpus(ROOT)
        trigrams = corpus_trigrams(corpus.train)
        texts = sample_token_texts(model, tok, ["il"] * 30, n_chars=120,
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
            w = csv.DictWriter(fh, fieldnames=list(sample_rows[0]))
            w.writeheader()
            w.writerows(sample_rows)
        sample_info = {"samples": str(text_path), "samples_csv": str(run_dir / "samples.csv")}

    row = {
        "run": args.run, "objective": args.objective, "seed": args.seed,
        "d_model": cfg.d_model, "params": params, "horizons": 4 if args.objective == "segment" else 1,
        "step": step, "planned_steps": args.steps,
        "stop_reason": stop_reason, "elapsed_s": round(elapsed, 1),
        "tokens_seen": tokens_seen, "target_positions": target_positions,
        "chars_seen": chars_seen, "target_chars_seen": target_chars,
        "context_chars_seen": context_chars,
        "val_bpc": round(full["val_bpc"], 6), "test_bpc": round(test["bpc"], 6),
        "train_loss": round(last_train, 6), "last_eval_bpc": round(last_val, 6),
        "lr": cfg.lr, "weight_decay": cfg.weight_decay,
        "grad_clip": 4.0 if args.objective == "segment" else 1.0,
        "tokenizer": "bpe1024", "optimizer": "adamw",
        "batch_size": cfg.batch_size, "seq_len": cfg.seq_len,
        "threads": int(args.threads),
        "checkpoint": str(run_dir / "checkpoint.pt"),
        **sample_info,
    }
    torch.save({"model": model.state_dict(), "cfg": cfg.to_dict(),
                "step": step, "elapsed": elapsed, "row": row,
                "objective": args.objective, "horizons": row["horizons"]},
               run_dir / "checkpoint.pt")
    (run_dir / "summary.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
    print(json.dumps(row, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
