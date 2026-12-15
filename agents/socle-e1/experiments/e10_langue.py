"""E10 — BPE 1 024, character fallback, SGD + EMA, scale curve.

One stage trains from the previous checkpoint to a cumulative wall-clock target
(15, 30, 60, 120 minutes).  Evaluation always uses the EMA weights (decay
0.999).  At each stage the script measures validation bpc, the frozen 40-sentence
test set, and 30 level-B samples.  No E9 file is read or written.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from pulse.corpus import corpus_trigrams, load_corpus, load_dictionary, tokenize_words
from pulse.langue import LangueConfig, build_model, evaluate_tokens, sample_metrics, sample_token_texts
from pulse.tokenizer import BPETokenizer, BPECharFallback, TokenizedCorpus, token_batch

ROOT = Path("data/corpus2")
RESULTS = Path("results")
RUNS = RESULTS / "e10_runs"
SAMPLES = RESULTS / "e10_samples"
TEST = ROOT / "e10_test_phrases.csv"
EMA_DECAY = 0.999
TOTAL_SCHEDULE_S = 120 * 60.0
LR_MAX = 1.0
LR_FLOOR = 0.1

RUN_FIELDS = [
    "run", "seed", "target_minutes", "session_elapsed_s", "total_elapsed_s",
    "step", "tokens_seen", "chars_seen", "params", "val_bpc_eval",
    "val_bpc_full", "bits_per_token", "stop_reason", "best_step", "checkpoint",
    "oov_words", "oov_chars", "oov_word_rate", "test_bpc", "test_ppl_char",
    "test_trigram_rate",
]


def make_cfg(seed: int) -> LangueConfig:
    return LangueConfig(
        d_model=10, n_heads=2, n_subspaces=2, tie_output=True,
        adapter_hidden=4842, vocab_size=1024, tokenizer="bpe1024_oov",
        seq_len=128, batch_size=8, lr=LR_MAX, weight_decay=0.0,
        grad_clip=1.0, seed=int(seed), max_steps=2_000_000,
        max_seconds=TOTAL_SCHEDULE_S, eval_every=500, checkpoint_every=500,
        val_seq_len=128, val_batches=64,
    )


def lr_at(total_s: float) -> float:
    progress = min(1.0, max(0.0, total_s / TOTAL_SCHEDULE_S))
    return LR_FLOOR + (LR_MAX - LR_FLOOR) * 0.5 * (1.0 + math.cos(math.pi * progress))


def load_tokenizer():
    bpe = BPETokenizer.load(ROOT / "e10_bpe1024.json")
    return BPECharFallback.load(ROOT / "e10_bpe1024_oov.json", bpe), bpe


@torch.no_grad()
def test_text_nll(model, tok, text: str) -> dict:
    ids, lens = tok.encode_with_lengths(text)
    if len(ids) < 2:
        raise ValueError("text too short")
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


def atomic_save(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def update_ema(ema: dict, model: torch.nn.Module, decay: float) -> None:
    with torch.no_grad():
        for name, param in model.named_parameters():
            ema[name].mul_(decay).add_(param.detach(), alpha=1.0 - decay)
        for name, buf in model.named_buffers():
            if name in ema:
                ema[name].copy_(buf)


def ema_metrics(model, ema: dict, data, cfg, *, max_batches: int) -> dict:
    backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(ema)
    out = evaluate_tokens(model, data, cfg, max_batches=max_batches)
    model.load_state_dict(backup)
    return out


def read_rows() -> list[dict]:
    path = RESULTS / "e10_runs.csv"
    if not path.exists():
        return []
    return list(csv.DictReader(path.open(encoding="utf-8")))


def append_row(row: dict) -> None:
    path = RESULTS / "e10_runs.csv"
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=RUN_FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in RUN_FIELDS})


def eval_test(model, tok, corpus, minutes: int, seed: int) -> dict:
    rows = list(csv.DictReader(TEST.open(encoding="utf-8")))
    trigrams = corpus_trigrams(corpus.train)
    total_nll = total_chars = total_tokens = hits = total_tri = 0
    per = []
    for row in rows:
        text = row["text"]
        m = test_text_nll(model, tok, text)
        words = tokenize_words(text)
        tri = list(zip(words, words[1:], words[2:]))
        h = sum(1 for g in tri if g in trigrams)
        hits += h
        total_tri += len(tri)
        total_nll += m["nll"]
        total_chars += m["chars"]
        total_tokens += m["tokens"]
        per.append({"id": row["id"], "text": text, "chars": m["chars"],
                    "tokens": m["tokens"], "bpc": round(m["bpc"], 6),
                    "ppl_char": round(m["ppl_char"], 4),
                    "trigram_hits": h, "trigrams": len(tri)})
    out = {
        "seed": seed, "minutes": minutes, "phrases": len(rows),
        "chars": total_chars, "tokens": total_tokens,
        "bpc": total_nll / (total_chars * math.log(2.0)),
        "ppl_char": math.exp(total_nll / total_chars),
        "ppl_token": math.exp(total_nll / total_tokens),
        "trigram_hits": hits, "trigrams": total_tri,
        "trigram_rate": hits / total_tri if total_tri else 0.0,
    }
    path = RESULTS / f"e10_test_s{seed}_{minutes}.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(per[0]))
        w.writeheader(); w.writerows(per)
    return out


def eval_samples(model, tok, seed: int, minutes: int) -> dict:
    SAMPLES.mkdir(parents=True, exist_ok=True)
    dictionary = load_dictionary("data/corpus/dictionnaire.txt")
    corpus = load_corpus(ROOT)
    trigrams = corpus_trigrams(corpus.train)
    texts = sample_token_texts(
        model, tok, ["il "] * 30, n_chars=120, temperature=0.7,
        seed=seed + 100, max_new_tokens=600,
    )
    text_path = SAMPLES / f"s{seed}_{minutes}.txt"
    text_path.write_text("\n".join(f"{i:02d}. {t}" for i, t in enumerate(texts, 1)),
                         encoding="utf-8")
    rows = []
    for i, text in enumerate(texts, 1):
        m = sample_metrics([text], dictionary, trigrams, unknown_marker="?")
        rows.append({"sample": i, "text": text, "word_validity": round(m["word_validity"], 6),
                     "trigram_hit_rate": round(m["trigram_hit_rate"], 6),
                     "sentence_rate": round(m["sentence_rate"], 6),
                     "first_fault": round(m["mean_chars"], 3), "no_fault": m["no_fault"]})
    path = RESULTS / f"e10_samples_s{seed}_{minutes}.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    return {"sample_file": str(text_path), "sample_csv": str(path)}


def train(args) -> None:
    data = TokenizedCorpus.load(ROOT / "e10_tok.pt")
    tok, bpe = load_tokenizer()
    cfg = make_cfg(args.seed)
    run_dir = RUNS / f"s{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = run_dir / "checkpoint.pt"
    model = build_model(cfg)
    optimizer = torch.optim.SGD(model.parameters(), lr=LR_MAX, momentum=0.9, nesterov=True)
    ema = {k: v.detach().clone() for k, v in model.state_dict().items()}
    step = 0
    elapsed = 0.0
    tokens_seen = 0
    chars_seen = 0
    best_val = float("inf")
    best_step = 0

    if args.resume and checkpoint.exists():
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        saved = payload.get("cfg", {})
        for key in ("d_model", "n_heads", "vocab_size", "seq_len", "batch_size", "seed"):
            if int(saved.get(key, -1)) != int(getattr(cfg, key)):
                raise ValueError(f"resume mismatch {key}: {saved.get(key)} vs {getattr(cfg, key)}")
        model.load_state_dict(payload["model"])
        optimizer.load_state_dict(payload["optimizer"])
        ema = payload["ema"]
        step = int(payload["step"])
        elapsed = float(payload["elapsed"])
        tokens_seen = int(payload["tokens_seen"])
        chars_seen = int(payload["chars_seen"])
        best_val = float(payload.get("best_val", float("inf")))
        best_step = int(payload.get("best_step", 0))
        if "torch_rng" in payload:
            torch.set_rng_state(payload["torch_rng"])
        print(f"resume seed {args.seed}: step {step}, {elapsed:.1f}s", flush=True)

    target_s = float(args.minutes) * 60.0
    started = time.time()
    pending: list[float] = []
    last_eval = {"val_bpc": float("nan")}
    steps_path = run_dir / "steps.csv"
    steps_exists = steps_path.exists() and steps_path.stat().st_size > 0
    steps_fh = steps_path.open("a" if steps_exists and args.resume else "w", newline="", encoding="utf-8")
    steps_writer = csv.DictWriter(steps_fh, fieldnames=[
        "step", "train_loss", "val_bpc", "lr", "grad_norm", "elapsed_s",
        "tokens_seen", "chars_seen", "evaluated"])
    if not (steps_exists and args.resume):
        steps_writer.writeheader()

    def used() -> float:
        return elapsed + (time.time() - started)

    def save(current_step: int, total_s: float, stop_reason: str) -> None:
        atomic_save({
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "ema": ema, "step": current_step, "elapsed": total_s,
            "tokens_seen": tokens_seen, "chars_seen": chars_seen,
            "cfg": cfg.to_dict(), "best_val": best_val, "best_step": best_step,
            "torch_rng": torch.get_rng_state(), "stop_reason": stop_reason,
        }, checkpoint)

    model.train()
    while step < cfg.max_steps:
        current = used()
        if current >= target_s:
            break
        step += 1
        lr = lr_at(current)
        for group in optimizer.param_groups:
            group["lr"] = lr
        x, y, yl = token_batch(data, cfg.batch_size, cfg.seq_len, step, seed=cfg.seed)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)["logits"]
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip))
        optimizer.step()
        update_ema(ema, model, EMA_DECAY)
        tokens_seen += int(y.numel())
        chars_seen += int(yl.sum())
        pending.append(float(loss.detach()))

        evaluated = 0
        if step % cfg.eval_every == 0:
            metrics = ema_metrics(model, ema, data, cfg, max_batches=32)
            last_eval = metrics
            evaluated = 1
            if metrics["val_bpc"] < best_val:
                best_val = metrics["val_bpc"]
                best_step = step
            print(f"step {step:>6} | train {sum(pending)/len(pending):.3f} | "
                  f"bpc {metrics['val_bpc']:.3f} | lr {lr:.3f} | {used():6.1f}s", flush=True)
            pending.clear()
        steps_writer.writerow({
            "step": step, "train_loss": float(loss.detach()), "val_bpc": last_eval["val_bpc"],
            "lr": lr, "grad_norm": grad_norm, "elapsed_s": used(),
            "tokens_seen": tokens_seen, "chars_seen": chars_seen, "evaluated": evaluated,
        })
        if step % cfg.checkpoint_every == 0:
            save(step, used(), "running")

    total_s = used()
    full = ema_metrics(model, ema, data, cfg, max_batches=10**9)
    if full["val_bpc"] < best_val:
        best_val = full["val_bpc"]
        best_step = step
    # Test and samples use the same EMA weights.
    backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(ema)
    model.eval()
    corpus = load_corpus(ROOT)
    test = eval_test(model, tok, corpus, args.minutes, args.seed)
    samples = eval_samples(model, tok, args.seed, args.minutes)
    model.load_state_dict(backup)
    save(step, total_s, "time" if total_s >= target_s else "steps")
    fallback_stats = tok.oov_stats(corpus.val)
    previous = [r for r in read_rows() if r["run"] == f"e10_s{args.seed}"]
    session_elapsed = total_s - (float(previous[-1]["total_elapsed_s"]) if previous else 0.0)
    row = {
        "run": f"e10_s{args.seed}", "seed": args.seed, "target_minutes": args.minutes,
        "session_elapsed_s": round(session_elapsed, 1), "total_elapsed_s": round(total_s, 1),
        "step": step, "tokens_seen": tokens_seen, "chars_seen": chars_seen,
        "params": int(sum(p.numel() for p in model.parameters())),
        "val_bpc_eval": round(last_eval["val_bpc"], 6),
        "val_bpc_full": round(full["val_bpc"], 6),
        "bits_per_token": round(full["val_bpc"] * float(data.val_lens.float().mean()), 6),
        "stop_reason": "time" if total_s >= target_s else "steps",
        "best_step": best_step, "checkpoint": str(checkpoint),
        "oov_words": fallback_stats["oov_words"], "oov_chars": fallback_stats["oov_chars"],
        "oov_word_rate": round(fallback_stats["oov_word_rate"], 6),
        "test_bpc": round(test["bpc"], 6), "test_ppl_char": round(test["ppl_char"], 4),
        "test_trigram_rate": round(test["trigram_rate"], 6),
    }
    append_row(row)
    (run_dir / "summary.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
    steps_fh.flush(); steps_fh.close()
    print(json.dumps(row, indent=2), flush=True)
    print(json.dumps(samples, indent=2), flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["train"], default="train")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--minutes", type=float, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", "2")))
    train(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
