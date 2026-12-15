#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Execution NORMALE (directe, sans etapes ni paquets) de S1 long.

Sert de reference pour verifier l'invariance et pour chiffrer l'avant :
  --mode corpus : un processus, construction directe du corpus long/court ;
  --mode train  : un processus, encodage direct + initialisation + 2 800 pas
                  d'entrainement + evaluations + grille B + 4-gram + export.

Usage :
  .venv/bin/python run_baseline.py --mode corpus --run-dir runs/baseline
  .venv/bin/python run_baseline.py --mode train  --run-dir runs/baseline
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from pulse_essaim import s1_core  # noqa: E402
from pulse_essaim.resources import ResourceSampler, current_rss_bytes, peak_rss_bytes  # noqa: E402

DEFAULT_DATA_ROOT = os.path.abspath(os.path.join(ROOT, "..", "..", ".."))


class Phase:
    def __init__(self) -> None:
        self.rows = []
        self.sampler = ResourceSampler(interval_s=0.005)
        self.sampler.start()

    def run(self, name: str, fn):
        self.sampler.reset()
        t0 = time.time()
        out = fn()
        wall = time.time() - t0
        peak = max(self.sampler.rss_peak, current_rss_bytes())
        self.rows.append({
            "phase": name, "wall_s": wall,
            "rss_peak_sampled": int(peak),
            "rss_end": int(current_rss_bytes()),
        })
        return out

    def finish(self) -> list[dict]:
        self.sampler.stop()
        return self.rows


def process_peak() -> dict:
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return {
        "ru_maxrss_bytes": int(ru.ru_maxrss * 1024),
        "vmhwm_bytes": int(peak_rss_bytes()),
    }


def run_corpus(args) -> None:
    os.makedirs(args.run_dir, exist_ok=True)
    out_dir = os.path.join(args.run_dir, "corpus")
    ph = Phase()
    res = ph.run("corpus_build", lambda: s1_core.build_corpus_direct(
        os.path.join(os.path.abspath(args.data_root), "data", "raw"), out_dir))
    rows = ph.finish()
    metrics = {
        "mode": "direct_corpus",
        "result": res,
        "phases": rows,
        "process_peak": process_peak(),
        "wall_total_s": sum(r["wall_s"] for r in rows),
    }
    path = os.path.join(args.run_dir, "baseline_corpus_metrics.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=1)
    print(json.dumps(metrics, ensure_ascii=False, indent=1))


def run_train(args) -> None:
    import torch

    os.makedirs(args.run_dir, exist_ok=True)
    corpus_dir = args.corpus_dir or os.path.join(args.run_dir, "corpus", "s1_long")
    tok_path = args.tok_path or os.path.join(os.path.abspath(args.data_root), "data", "tok",
                                            "bpe1024_s1_long.json")
    ph = Phase()
    t_start = time.time()

    raw = ph.run("chargement_textes", lambda: {
        s: s1_core.load_lines(os.path.join(corpus_dir, f"{s}.txt"))
        for s in ("train", "val", "test")
    })
    tr, va, te = raw["train"], raw["val"], raw["test"]
    tok = ph.run("tokenizer", lambda: s1_core.get_tokenizer(tok_path, None))
    V = tok.get_vocab_size()
    pad_id, bos_id, eos_id = (tok.token_to_id("[PAD]"), tok.token_to_id("[BOS]"),
                              tok.token_to_id("[EOS]"))

    def encode_all():
        out = {}
        for s, lines in (("train", tr), ("val", va), ("test", te)):
            arr = s1_core.encode_stream(tok, lines, pad_id, bos_id, eos_id)
            out[s] = {
                "ids": arr,
                "tokens": int(len(arr)),
                "sha256_bytes": hashlib.sha256(arr.tobytes()).hexdigest(),
            }
        return out

    enc = ph.run("tokenisation_directe", encode_all)
    train_ids, val_ids, test_ids = (enc["train"]["ids"], enc["val"]["ids"],
                                    enc["test"]["ids"])
    token_hashes = {s: {"tokens": enc[s]["tokens"],
                        "sha256_bytes": enc[s]["sha256_bytes"]}
                    for s in ("train", "val", "test")}

    cfg = {
        "vocab": V, "d": args.d, "batch": args.batch, "seq": args.seq,
        "lr": args.lr, "steps": args.steps, "seed": args.seed,
        "threads": args.threads,
    }

    def init_fn():
        torch.set_num_threads(args.threads)
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        model = s1_core.GRULM(V, args.d).to("cpu")
        opt, sched = s1_core.make_optimizer_scheduler(model, args.lr, args.steps)
        rng = np.random.default_rng(args.seed)
        return model, opt, sched, rng

    model, opt, sched, rng = ph.run("init_modele", init_fn)
    params = model.n_params()

    def train_fn():
        return s1_core.train_steps(
            model, opt, sched, rng, train_ids, args.steps,
            batch=args.batch, seq=args.seq, vocab=V,
            log_fn=lambda k, n, l: print(f"  step {k}/{n} loss {l:.4f}", flush=True))

    train_res = ph.run("entrainement", train_fn)

    def eval_val_fn():
        return s1_core.evaluate_direct_acc(model, val_ids, args.seq, args.batch)

    acc_val = ph.run("eval_val", eval_val_fn)
    val_metrics = s1_core.eval_metrics_from_acc(acc_val)
    val_metrics["loss_sum"] = acc_val["loss_sum"]
    val_metrics["loss_sum_hex"] = __import__("struct").pack("<d", acc_val["loss_sum"]).hex()

    acc_test = ph.run("eval_test", lambda: s1_core.evaluate_direct_acc(
        model, test_ids, args.seq, args.batch))
    test_metrics = s1_core.eval_metrics_from_acc(acc_test)
    test_metrics["loss_sum"] = acc_test["loss_sum"]
    test_metrics["loss_sum_hex"] = __import__("struct").pack("<d", acc_test["loss_sum"]).hex()

    grid = ph.run("grille_b", lambda: s1_core.grid_b_block(
        model, tok, bos_id, tr, seed=args.seed))
    four_res = ph.run("fourgram", lambda: s1_core.four_gram_on_samples(
        model, tok, te, bos_id, eos_id, n=30, seed=args.seed + 11))

    def export_fn():
        state = {
            "model": model.state_dict(),
            "opt": opt.state_dict(),
            "sched": sched.state_dict(),
            "rng": rng.bit_generator.state,
            "torch_rng": torch.get_rng_state().clone(),
            "step": int(args.steps),
            "config": cfg,
            "seed": args.seed,
        }
        torch.save(state, os.path.join(args.run_dir, "final_state.pt"))
        torch.save({"model": model.state_dict(), "config": cfg,
                    "step": int(args.steps)},
                   os.path.join(args.run_dir, "model.pt"))

    ph.run("export", export_fn)
    rows = ph.finish()

    with open(os.path.join(args.run_dir, "baseline_grid_b.json"), "w", encoding="utf-8") as f:
        json.dump(grid, f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.run_dir, "baseline_fourgram.json"), "w", encoding="utf-8") as f:
        json.dump(four_res, f, ensure_ascii=False, indent=2)
    four_summary = {k: v for k, v in four_res.items() if k != "details"}
    metrics = {
        "tag": "s1_long_baseline_direct",
        "seed": args.seed, "d": args.d, "params": params, "vocab": V,
        "batch": args.batch, "seq": args.seq, "lr": args.lr,
        "steps_requested": args.steps, "steps_done": args.steps,
        "final_train_loss": round(float(train_res["loss_last100_mean"]), 4),
        "train_resume": train_res,
        "chars_train": sum(len(x) for x in tr),
        "chars_val": sum(len(x) for x in va),
        "chars_test": sum(len(x) for x in te),
        "lines_train": len(tr), "lines_val": len(va), "lines_test": len(te),
        "train_tokens": int(len(train_ids)),
        "token_hashes": token_hashes,
        "val": val_metrics, "test": test_metrics,
        "grid_b": grid["grid_b"],
        "generated_word_in_vocab": grid["generated_word_in_vocab"],
        "generated_words": grid["generated_words"],
        "fourgram_30": four_summary,
        "phases": rows,
        "process_peak": process_peak(),
        "wall_total_s": time.time() - t_start,
    }
    with open(os.path.join(args.run_dir, "baseline_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: metrics[k] for k in (
        "params", "steps_done", "final_train_loss", "val", "test",
        "generated_word_in_vocab", "process_peak", "wall_total_s")},
        ensure_ascii=False, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("corpus", "train"), required=True)
    ap.add_argument("--run-dir", default=os.path.join(ROOT, "runs", "baseline"))
    ap.add_argument("--data-root", default=os.environ.get("S1_DATA_ROOT", DEFAULT_DATA_ROOT))
    ap.add_argument("--corpus-dir", default=None)
    ap.add_argument("--tok-path", default=None)
    ap.add_argument("--steps", type=int, default=2800)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--d", type=int, default=160)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    if args.mode == "corpus":
        run_corpus(args)
    else:
        run_train(args)


if __name__ == "__main__":
    main()
