"""Execution normale monolithique du socle E1 (reference de comparaison)."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import resource
import sys
import time
from pathlib import Path

ETAPES_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ETAPES_ROOT.parent
for _p in (str(ETAPES_ROOT), str(PROJECT_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
os.chdir(PROJECT_ROOT)

import torch
import torch.nn.functional as F

from pulse.corpus import build_corpus, corpus_trigrams, load_manifest, tokenize_words
from pulse.langue import LN2, build_model, evaluate_tokens
from pulse.tokenizer import (BPETokenizer, BPECharFallback, TokenizedCorpus,
                             token_batch, token_val_windows)
from socle_stages import (VOCAB, arrays_digest, state_dict_digest, triples_digest)

EXPECTED_PARAMS = 605_538


def main() -> int:
    ap = argparse.ArgumentParser(description="Reference normale monolithique du socle")
    ap.add_argument("--out", default="/tmp/socle_ref")
    ap.add_argument("--data-dir", default=str(PROJECT_ROOT / "data" / "corpus2"))
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--blocks", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir).resolve()
    steps = int(args.steps)
    blocks = int(args.blocks)
    batch_size = int(args.batch_size)
    seq_len = int(args.seq_len)
    seed = int(args.seed)
    if steps % blocks != 0:
        raise ValueError("steps doit etre divisible par blocks")
    block_steps = steps // blocks

    torch.set_num_threads(1)
    times = {}
    t_total = time.time()

    # 1. Normalisation du corpus depuis les livres bruts.
    t = time.time()
    sources = load_manifest(data_dir / "sources.csv")
    corpus = build_corpus(data_dir, sources=sources, write=False)
    times["normalisation_s"] = time.time() - t
    normalized = {
        "clean_sha256": corpus.meta["clean_sha256"],
        "train_sha256": corpus.meta["train_sha256"],
        "val_sha256": corpus.meta["val_sha256"],
        "chars": len(corpus.text), "train_chars": len(corpus.train),
        "val_chars": len(corpus.val),
        "books_total": len(corpus.meta["books"]),
        "books_included": sum(1 for b in corpus.meta["books"] if b["included"]),
    }

    # 2. BPE 1024 + repli caractere.
    t = time.time()
    source_bpe = BPETokenizer.load(data_dir / "bpe.json")
    bpe = BPETokenizer(VOCAB)
    bpe.tokens = source_bpe.tokens[:VOCAB]
    bpe.merges = source_bpe.merges[: VOCAB - 33]
    assert len(bpe.merges) == VOCAB - 33
    assert all(row[2] < VOCAB for row in bpe.merges)
    bpe.ranks = {(a, b): i for i, (a, b, _) in enumerate(bpe.merges)}
    bpe._cache.clear()
    times["bpe_prep_s"] = time.time() - t

    t = time.time()
    known = sorted(set(re.findall(r"[a-z]+", corpus.train)))
    fallback = BPECharFallback(bpe, known)
    train_ids, train_lens = fallback.encode_with_lengths(corpus.train)
    val_ids, val_lens = fallback.encode_with_lengths(corpus.val)
    data = TokenizedCorpus(
        name="bpe1024_oov", train_ids=train_ids, val_ids=val_ids,
        train_lens=train_lens, val_lens=val_lens, vocab_size=VOCAB,
    )
    tokenized_sha = arrays_digest([
        ("train_ids", data.train_ids.numpy()),
        ("train_lens", data.train_lens.numpy()),
        ("val_ids", data.val_ids.numpy()),
        ("val_lens", data.val_lens.numpy()),
    ])
    times["bpe_encode_s"] = time.time() - t

    t = time.time()
    rows = list(csv.DictReader((data_dir / "e10_test_phrases.csv").open(encoding="utf-8")))
    test_text = "\n".join(row["text"] for row in rows)
    test_ids, test_lens = fallback.encode_with_lengths(test_text)
    test_stats = fallback.oov_stats(test_text)
    val_stats = fallback.oov_stats(corpus.val)
    train_trigrams = corpus_trigrams(corpus.train)
    hits = total = 0
    for row in rows:
        words = tokenize_words(row["text"])
        for gram in zip(words, words[1:], words[2:]):
            total += 1
            hits += int(gram in train_trigrams)
    test_sha = __import__("hashlib").sha256((data_dir / "e10_test_phrases.csv").read_bytes()).hexdigest()
    payload = {
        "vocab": VOCAB,
        "known_words": len(known),
        "train_chars": len(corpus.train),
        "val_chars": len(corpus.val),
        "train_tokens": len(train_ids),
        "val_tokens": len(val_ids),
        "train_token_per_char": len(train_ids) / len(corpus.train),
        "val_token_per_char": len(val_ids) / len(corpus.val),
        "val_oov_words": val_stats["oov_words"],
        "val_oov_chars": val_stats["oov_chars"],
        "val_oov_rate": val_stats["oov_word_rate"],
        "test_chars": len(test_text),
        "test_tokens": len(test_ids),
        "test_oov_words": test_stats["oov_words"],
        "test_oov_chars": test_stats["oov_chars"],
        "test_oov_rate": test_stats["oov_word_rate"],
        "test_trigram_hits": hits,
        "test_trigrams": total,
        "test_trigram_rate": hits / total if total else 0.0,
        "test_sha256": test_sha,
    }
    tracked_payload = json.loads((PROJECT_ROOT / "results" / "e10_data.json").read_text(encoding="utf-8"))
    times["bpe_payload_s"] = time.time() - t

    # 3. Signaux : batches d'entrainement, fenetres val, phrases test.
    t = time.time()
    train_pairs = []
    for step in range(1, steps + 1):
        train_pairs.append(token_batch(data, batch_size, seq_len, step, seed=seed))
    block_digests = []
    for b in range(blocks):
        block = train_pairs[b * block_steps:(b + 1) * block_steps]
        block_digests.append(triples_digest(block))
    val_triples = token_val_windows(data, 128, max_batches=64)
    test_triples = []
    for row in rows:
        r_ids, r_lens = fallback.encode_with_lengths(row["text"])
        test_triples.append((
            torch.tensor([r_ids[:-1]], dtype=torch.long),
            torch.tensor([r_ids[1:]], dtype=torch.long),
            torch.tensor([r_lens[1:]], dtype=torch.long),
        ))
    signals_meta = {
        "steps": steps, "blocks": blocks, "block_steps": block_steps,
        "batch_size": batch_size, "seq_len": seq_len, "seed": seed,
        "val_seq_len": 128, "val_batches": 64,
        "train_blocks_sha256": block_digests,
        "train_sha256_combined": __import__("hashlib").sha256("".join(block_digests).encode()).hexdigest(),
        "val_sha256": triples_digest(val_triples),
        "test_sha256": triples_digest(test_triples),
        "test_phrases": len(test_triples),
        "train_tokens_seen": sum(int(y.numel()) for _x, y, _yl in train_pairs),
    }
    times["signaux_s"] = time.time() - t

    # 4. Modele PULSE 605 538 parametres : init, entrainement, eval, export.
    from experiments.e11_ablation import make_cfg, test_metrics

    t = time.time()
    torch.manual_seed(seed)
    cfg = make_cfg("bpe1024", "adamw", seed, 15.0, d_model=48, adapter_hidden=4842)
    cfg.max_steps = steps
    cfg.seq_len = seq_len
    model = build_model(cfg)
    params = int(sum(p.numel() for p in model.parameters()))
    if params != EXPECTED_PARAMS:
        raise ValueError(f"parameter count {params} != {EXPECTED_PARAMS}")
    initial_sha = state_dict_digest(model.state_dict())
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                                  weight_decay=cfg.weight_decay)
    times["init_modele_s"] = time.time() - t

    t = time.time()
    model.train()
    tokens_seen = 0
    last_loss = float("nan")
    grad_norm = float("nan")
    for step in range(1, steps + 1):
        x, y, yl = token_batch(data, batch_size, seq_len, step, seed=seed)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)["logits"]
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        optimizer.step()
        last_loss = float(loss.detach())
        tokens_seen += int(y.numel())
    times["entrainement_s"] = time.time() - t

    t = time.time()
    val_metrics = evaluate_tokens(model, data, cfg, max_batches=64)
    test_summary, _per = test_metrics(model, fallback, 15.0, seed)
    eval_res = {
        "val_loss": val_metrics["val_loss"],
        "val_bpc": val_metrics["val_bpc"],
        "val_tokens": val_metrics["val_tokens"],
        "val_chars": val_metrics["val_chars"],
        "test_nll_nats": test_summary["nll_nats"],
        "test_chars": test_summary["chars"],
        "test_tokens": test_summary["tokens"],
        "test_bpc": test_summary["bpc"],
        "test_ppl_char": test_summary["ppl_char"],
        "test_ppl_token": test_summary["ppl_token"],
        "test_phrases": test_summary["phrases"],
        "step": steps,
    }
    times["eval_s"] = time.time() - t

    t = time.time()
    weights = model.state_dict()
    model_sha = state_dict_digest(weights)
    torch.save(weights, out_dir / "normal_model.pt")
    times["export_s"] = time.time() - t

    wall_total = time.time() - t_total
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    try:
        with open("/proc/self/status", "r") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    peak_rss = max(peak_rss, int(line.split()[1]) * 1024)
    except OSError:
        pass
    result = {
        "label": "reference_normale_monolithique",
        "steps": steps, "blocks": blocks, "block_steps": block_steps,
        "batch_size": batch_size, "seq_len": seq_len, "seed": seed,
        "params": params, "expected_params": EXPECTED_PARAMS,
        "initial_model_sha256": initial_sha,
        "normalized": normalized,
        "bpe": {
            "vocab": VOCAB, "known_words": len(known),
            "tokenized_sha256": tokenized_sha,
            "payload": payload,
            "payload_matches_tracked": payload == tracked_payload,
        },
        "signals_meta": signals_meta,
        "training": {"last_loss": last_loss, "grad_norm": grad_norm,
                     "tokens_seen": tokens_seen, "step": steps},
        "eval": eval_res,
        "model_sha256": model_sha,
        "peak_rss_bytes": peak_rss,
        "peak_rss_mb": peak_rss / 1e6,
        "wall_total_s": wall_total,
        "component_times_s": times,
    }
    (out_dir / "normal_result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "label": result["label"], "params": params,
        "peak_rss_mb": round(result["peak_rss_mb"], 1),
        "wall_total_s": round(wall_total, 3),
        "component_times_s": {k: round(v, 3) for k, v in times.items()},
        "eval": eval_res, "model_sha256": model_sha,
    }, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
