"""E22 — can the d48 backbone memorize 20 complete sentences?

The 20 sentences are drawn once from the long training corpus with seed 16.
Training uses only these sentences, full batch, teacher forcing.  The run stops
when every real token is predicted correctly, or at 3 000 steps.

Metrics after training:
  * token accuracy over all real tokens of the 20 sentences;
  * 4-token exact suites for the 20 prompts (first four words);
  * all sliding 4-token suites inside the sentences;
  * free generation of four tokens from the 20 prompts.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import resource
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from experiments.e11_ablation import load_inputs, make_cfg
from pulse.corpus import tokenize_words
from pulse.langue import build_model

ROOT = Path("data/corpus2")
RESULTS = Path("results")
RUN = RESULTS / "e22_memo"
SEED = 16
N_PHRASES = 20


def choose_phrases(tok, n: int = N_PHRASES, seed: int = SEED) -> list[dict]:
    lines = ROOT.joinpath("e20_long_train.txt").read_text(encoding="ascii").splitlines()
    candidates = []
    for line in lines:
        sentence = " ".join(line.split())
        words = tokenize_words(sentence)
        ids = list(tok.encode(sentence))
        if not (10 <= len(words) <= 60 and 20 <= len(ids) <= 100):
            continue
        prompt = " ".join(words[:4])
        prompt_ids = list(tok.encode(prompt))
        if ids[:len(prompt_ids)] != prompt_ids:
            continue
        target4 = ids[len(prompt_ids):len(prompt_ids) + 4]
        if len(target4) < 4:
            continue
        candidates.append({"sentence": sentence, "prompt": prompt, "ids": ids,
                           "prompt_ids": prompt_ids, "target4": target4,
                           "tokens": len(ids)})
    rng = random.Random(seed)
    rows = rng.sample(candidates, n)
    if len(rows) != n:
        raise RuntimeError(f"needed {n} usable phrases, got {len(rows)}")
    return rows


BOS = 1023


def padded_batch(rows: list[dict], bos: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    max_len = max(len(r["ids"]) for r in rows)
    x = torch.zeros((len(rows), max_len if bos else max_len - 1), dtype=torch.long)
    y = torch.full((len(rows), max_len if bos else max_len - 1), -100, dtype=torch.long)
    for i, row in enumerate(rows):
        ids = row["ids"]
        if bos:
            x[i, 0] = BOS
            x[i, 1:len(ids)] = torch.tensor(ids[:-1])
            y[i, :len(ids)] = torch.tensor(ids)
        else:
            x[i, :len(ids) - 1] = torch.tensor(ids[:-1])
            y[i, :len(ids) - 1] = torch.tensor(ids[1:])
    return x, y


def context(ids: list[int], bos: bool) -> torch.Tensor:
    return torch.tensor(([BOS] if bos else []) + ids, dtype=torch.long).unsqueeze(0)


@torch.no_grad()
def token_accuracy(model, rows, bos: bool = False) -> tuple[int, int]:
    correct = total = 0
    for row in rows:
        ids = row["ids"]
        inp = context(ids if bos else ids[:-1], bos)
        logits = model(inp)["logits"][0]
        pred = logits.argmax(dim=-1)
        if bos:
            pred = pred[:len(ids)]
            target = torch.tensor(ids)
        else:
            target = torch.tensor(ids[1:])
        correct += int((pred == target).sum())
        total += int(target.numel())
    return correct, total


@torch.no_grad()
def prompt_metrics(model, rows, bos: bool = False) -> dict:
    prompt_exact = 0
    sliding_exact = sliding_total = 0
    free_exact = 0
    for row in rows:
        ids = row["ids"]
        prompt = row["prompt_ids"]
        target = row["target4"]
        all_ok = True
        for k in range(4):
            ctx = prompt + target[:k]
            logits = model(context(ctx, bos))["logits"][0, -1]
            if int(logits.argmax()) != target[k]:
                all_ok = False
                break
        prompt_exact += int(all_ok)
        seq = list(prompt)
        free_hits = 0
        for k in range(4):
            logits = model(context(seq, bos))["logits"][0, -1]
            nxt = int(logits.argmax())
            free_hits += int(nxt == target[k])
            seq.append(nxt)
        free_exact += int(free_hits == 4)
        # every sliding four-token window inside the sentence
        inp = context(ids[:-1] if not bos else ids, bos)
        logits = model(inp)["logits"][0].argmax(-1)
        if bos:
            pred = logits[:len(ids)]
            target_all = torch.tensor(ids)
        else:
            pred = logits
            target_all = torch.tensor(ids[1:])
        for start in range(max(0, len(ids) - 4)):
            sliding_total += 1
            if bool((pred[start:start + 4] == target_all[start:start + 4]).all()):
                sliding_exact += 1
    return {"prompt_exact4": prompt_exact, "free_exact4": free_exact,
            "sliding_exact4": sliding_exact, "sliding_total": sliding_total}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--minutes", type=float, default=20.0)
    parser.add_argument("--bos", action="store_true", help="prepend a learned sentence-start token")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    tok, _ = load_inputs("bpe1024")
    rows = choose_phrases(tok)
    cfg = make_cfg("bpe1024", "adamw", SEED, args.minutes,
                   d_model=48, adapter_hidden=4842)
    cfg.max_steps = args.steps
    cfg.max_seconds = args.minutes * 60.0
    model = build_model(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                                  weight_decay=cfg.weight_decay)
    x, y = padded_batch(rows, bos=args.bos)
    run_dir = RESULTS / ("e22_memo_bos" if args.bos else "e22_memo")
    run_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    step = 0
    last_acc = 0.0
    converged_step = None
    model.train()
    with (run_dir / "steps.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["step", "loss", "elapsed_s", "token_accuracy"])
        writer.writeheader()
        while step < cfg.max_steps and time.time() - started < cfg.max_seconds:
            step += 1
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)["logits"]
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                   y.reshape(-1), ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if step % 100 == 0:
                correct, total = token_accuracy(model, rows, bos=args.bos)
                last_acc = correct / total
                writer.writerow({"step": step, "loss": round(float(loss.detach()), 6),
                                 "elapsed_s": round(time.time() - started, 1),
                                 "token_accuracy": round(last_acc, 6)})
                fh.flush()
                print(f"step {step:>4} | loss {float(loss.detach()):.4f} | "
                      f"token_acc {last_acc:.4f} | {time.time()-started:.1f}s", flush=True)
                if correct == total:
                    converged_step = step
                    break
                model.train()
    correct, total = token_accuracy(model, rows, bos=args.bos)
    metrics = prompt_metrics(model, rows, bos=args.bos)
    elapsed = time.time() - started
    summary = {
        "bos": bool(args.bos), "bos_id": BOS if args.bos else None,
        "seed": SEED, "phrases": len(rows), "step": step,
        "converged_step": converged_step, "max_steps": args.steps,
        "seconds": round(elapsed, 1), "token_correct": correct, "token_total": total,
        "token_accuracy": round(correct / total, 6),
        "prompt_exact4": metrics["prompt_exact4"],
        "free_exact4": metrics["free_exact4"],
        "sliding_exact4": metrics["sliding_exact4"],
        "sliding_total": metrics["sliding_total"],
        "params": int(sum(p.numel() for p in model.parameters())),
        "max_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1),
        "checkpoint": str(run_dir / "checkpoint.pt"),
    }
    phrase_rows = []
    for i, row in enumerate(rows, 1):
        phrase_rows.append({"id": i, "prompt": row["prompt"], "sentence": row["sentence"],
                            "tokens": row["tokens"], "target4": " ".join(map(str, row["target4"]))})
    with (run_dir / "phrases.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(phrase_rows[0])); w.writeheader(); w.writerows(phrase_rows)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    torch.save({"model": model.state_dict(), "cfg": cfg.to_dict(), "step": step}, run_dir / "checkpoint.pt")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
