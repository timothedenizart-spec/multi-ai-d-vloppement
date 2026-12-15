"""E13 — one 120-minute E10 run with separate current and EMA milestones.

At 15, 30, 60 and 120 minutes the script saves both weight sets and evaluates
them on the full validation set, the frozen 40-phrase test, and 30 B samples.
The B rule and the sampling seed are fixed before reading.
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

from experiments.e10_langue import (EMA_DECAY, TOTAL_SCHEDULE_S, lr_at,
                                    make_cfg, test_text_nll, update_ema)
from pulse.corpus import corpus_trigrams, load_corpus, load_dictionary
from pulse.langue import evaluate_tokens, sample_metrics, sample_token_texts
from pulse.tokenizer import TokenizedCorpus, token_batch

ROOT = Path("data/corpus2")
RESULTS = Path("results")
RUNS = RESULTS / "e13_runs"
SAMPLES = RESULTS / "e13_samples"
TEST = ROOT / "e10_test_phrases.csv"
MILESTONES = [15, 30, 60, 120]
SHA = "1153f2ff98ed8f64e2b2c0ebefd2359f1995375073cc822156272049315b5c30"
FIELDS = ["run", "seed", "minutes", "weights", "step", "elapsed_s",
          "tokens_seen", "chars_seen", "val_bpc", "val_nll_nats",
          "val_tokens", "val_chars", "test_bpc", "test_ppl_char",
          "samples_txt", "samples_csv", "checkpoint"]


def check_test() -> None:
    digest = hashlib.sha256(TEST.read_bytes()).hexdigest()
    if digest != SHA:
        raise SystemExit(f"frozen test set changed: {digest}")


def eval_test(model, tok, minutes: int, weights: str) -> tuple[dict, list[dict]]:
    rows = list(csv.DictReader(TEST.open(encoding="utf-8")))
    total_nll = total_chars = total_tokens = 0
    per = []
    for row in rows:
        m = test_text_nll(model, tok, row["text"])
        total_nll += m["nll"]
        total_chars += m["chars"]
        total_tokens += m["tokens"]
        per.append({"id": row["id"], "text": row["text"], "chars": m["chars"],
                    "tokens": m["tokens"], "nll_nats": round(m["nll"], 6),
                    "bpc": round(m["bpc"], 6), "ppl_char": round(m["ppl_char"], 4)})
    summary = {"seed": 0, "minutes": minutes, "weights": weights,
               "phrases": len(rows), "chars": total_chars, "tokens": total_tokens,
               "nll_nats": total_nll,
               "bpc": total_nll / (total_chars * math.log(2.0)),
               "ppl_char": math.exp(total_nll / total_chars)}
    path = RESULTS / f"e13_test_s0_{minutes}_{weights}.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(per[0])); w.writeheader(); w.writerows(per)
    return summary, per


def eval_samples(model, tok, minutes: int, weights: str,
                 dictionary, trigrams) -> tuple[str, str]:
    texts = sample_token_texts(
        model, tok, ["il "] * 30, n_chars=120, temperature=0.7,
        seed=100, max_new_tokens=600,
    )
    txt = SAMPLES / f"s0_{minutes}_{weights}.txt"
    txt.write_text("\n".join(f"{i:02d}. {t}" for i, t in enumerate(texts, 1)),
                   encoding="utf-8")
    rows = []
    for i, text in enumerate(texts, 1):
        m = sample_metrics([text], dictionary, trigrams, unknown_marker="?")
        rows.append({"sample": i, "text": text,
                     "word_validity": round(m["word_validity"], 6),
                     "trigram_hit_rate": round(m["trigram_hit_rate"], 6),
                     "sentence_rate": round(m["sentence_rate"], 6)})
    csv_path = SAMPLES / f"s0_{minutes}_{weights}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    return str(txt), str(csv_path)


def save_weights(path: Path, state: dict, cfg, step: int, elapsed: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": state, "cfg": cfg.to_dict(), "step": step,
                "elapsed": elapsed}, path)


def evaluate_snapshot(model, ema: dict, data, cfg, tok, minutes: int,
                      step: int, elapsed: float, tokens_seen: int,
                      chars_seen: int, corpus, dictionary, trigrams) -> list[dict]:
    out = []
    raw_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    save_weights(RUNS / "s0" / f"current_{minutes}.pt", raw_state, cfg, step, elapsed)
    for weights, state in (("current", raw_state), ("ema", ema)):
        model.load_state_dict(state)
        model.eval()
        val = evaluate_tokens(model, data, cfg, max_batches=10**9)
        test, _ = eval_test(model, tok, minutes, weights)
        samples_txt, samples_csv = eval_samples(model, tok, minutes, weights,
                                                dictionary, trigrams)
        save_weights(RUNS / "s0" / f"{weights}_{minutes}.pt", state, cfg, step, elapsed)
        out.append({
            "run": "e13_s0", "seed": 0, "minutes": minutes, "weights": weights,
            "step": step, "elapsed_s": round(elapsed, 1),
            "tokens_seen": tokens_seen, "chars_seen": chars_seen,
            "val_bpc": round(val["val_bpc"], 6),
            "val_nll_nats": round(val["val_loss"] * val["val_tokens"], 6),
            "val_tokens": val["val_tokens"], "val_chars": val["val_chars"],
            "test_bpc": round(test["bpc"], 6),
            "test_ppl_char": round(test["ppl_char"], 4),
            "samples_txt": samples_txt, "samples_csv": samples_csv,
            "checkpoint": str(RUNS / "s0" / f"{weights}_{minutes}.pt"),
        })
    model.load_state_dict(raw_state)
    model.train()
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--minutes", type=float, default=120.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(int(__import__("os").environ.get("TORCH_NUM_THREADS", "2")))
    check_test()
    RUNS.mkdir(parents=True, exist_ok=True)
    SAMPLES.mkdir(parents=True, exist_ok=True)
    (SAMPLES / "regle_b.txt").write_text(
        "Règle B E13, écrite avant lecture.\n"
        "Un échantillon vaut 1 si, hors invite « il », il contient un segment de\n"
        "4 mots français ou plus, grammaticalement correct, sans mot inventé,\n"
        "sans répétition immédiate, avec un sens complet. Les tags de citation\n"
        "fautifs et les fragments ne comptent pas. Seuil B : 20 / 30.\n",
        encoding="utf-8",
    )
    data = TokenizedCorpus.load(ROOT / "e10_tok.pt")
    cfg = make_cfg(args.seed)
    cfg.max_seconds = TOTAL_SCHEDULE_S
    tok, _ = __import__("experiments.e10_langue", fromlist=["load_tokenizer"]).load_tokenizer()
    model = __import__("pulse.langue", fromlist=["build_model"]).build_model(cfg)
    optimizer = torch.optim.SGD(model.parameters(), lr=1.0, momentum=0.9, nesterov=True)
    ema = {k: v.detach().clone() for k, v in model.state_dict().items()}
    corpus = load_corpus(ROOT)
    dictionary = load_dictionary("data/corpus/dictionnaire.txt")
    trigrams = corpus_trigrams(corpus.train)
    step = 0
    tokens_seen = chars_seen = 0
    started = time.time()
    done: list[int] = []
    rows: list[dict] = []
    target_s = args.minutes * 60.0
    model.train()
    while step < cfg.max_steps:
        elapsed = time.time() - started
        if elapsed >= target_s:
            break
        step += 1
        for group in optimizer.param_groups:
            group["lr"] = lr_at(elapsed)
        x, y, yl = token_batch(data, cfg.batch_size, cfg.seq_len, step, seed=cfg.seed)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)["logits"]
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()
        update_ema(ema, model, EMA_DECAY)
        tokens_seen += int(y.numel())
        chars_seen += int(yl.sum())
        elapsed = time.time() - started
        for milestone in MILESTONES:
            if milestone not in done and elapsed >= milestone * 60.0:
                rows.extend(evaluate_snapshot(
                    model, ema, data, cfg, tok, milestone, step, elapsed,
                    tokens_seen, chars_seen, corpus, dictionary, trigrams))
                done.append(milestone)
                print(f"milestone {milestone} min: step {step}, {elapsed:.1f}s", flush=True)
    # If the wall-clock limit lands before the last milestone callback, force it.
    elapsed = time.time() - started
    for milestone in MILESTONES:
        if milestone not in done:
            rows.extend(evaluate_snapshot(
                model, ema, data, cfg, tok, milestone, step, elapsed,
                tokens_seen, chars_seen, corpus, dictionary, trigrams))
            done.append(milestone)
    with (RESULTS / "e13_milestones.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader(); w.writerows(rows)
    print(json.dumps(rows, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
