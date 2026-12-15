"""Tour 3 harness. Final recipe: 3/10/15 M chars, BPE 1024, SGD+Nesterov+clip+cosine+EMA.

Differences from tour 2 (train_xt.py keeps working untouched):
  --split 3m|10m|15m    which prefix of the 15 M stream to train on (same tokenizer, same val)
  evals at 1, 2, 4 and 10 min, and BOTH raw weights and EMA weights are evaluated, so an EMA
  lag can never be mistaken for a learning-speed difference.
bpc is always bits per character: nats/token / chars_per_token / ln2.
"""
import argparse
import copy
import csv
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

import architecture as A

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
BUILD = os.path.join(ROOT, "build")
CSVD = os.path.join(ROOT, "csv")
CKPT = os.path.join(ROOT, "ckpt_t3")

T_OK, B_OK = 256, 64
EVAL_AT = (60, 120, 240, 600)


def load_tokens(fname):
    return torch.from_numpy(np.fromfile(os.path.join(BUILD, fname), dtype=np.uint16).astype("int64"))


def get_batch(data, gen, bs=B_OK, T=T_OK):
    ix = torch.randint(0, len(data) - T - 1, (bs,), generator=gen)
    return torch.stack([data[i:i + T] for i in ix]), torch.stack([data[i + 1:i + T + 1] for i in ix])


@torch.no_grad()
def evaluate(model, val, vocab, bs=B_OK, T=T_OK):
    model.eval()
    total, n = 0.0, 0
    for i in range(0, len(val) - T - 1, bs * T):
        chunk = val[i:i + bs * T]
        nb = (len(chunk) - 1) // T
        if nb == 0:
            break
        x = torch.stack([chunk[j * T:(j + 1) * T] for j in range(nb)])
        y = torch.stack([chunk[j * T + 1:(j + 1) * T + 1] for j in range(nb)])
        logits, _ = model(x)
        total += F.cross_entropy(logits.reshape(-1, vocab), y.reshape(-1), reduction="sum").item()
        n += y.numel()
    model.train()
    return total / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--split", default="3m", choices=["3m", "10m", "15m"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--minutes", type=float, default=10.0)
    ap.add_argument("--tag", default="T3")
    ap.add_argument("--lr", type=float, default=0.5)
    ap.add_argument("--ema", type=float, default=0.998)
    ap.add_argument("--width", type=int, default=0)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--count-only", action="store_true")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    os.makedirs(CSVD, exist_ok=True)
    os.makedirs(CKPT, exist_ok=True)

    vocab = 1024
    info = json.load(open(os.path.join(BUILD, "splits_15m.json")))
    char_per_tok = info["val"]["chars_per_token"]
    char_per_tok_tr = info[f"stream{args.split}"]["chars_per_token"]
    train = load_tokens(f"stream{args.split}_bpe.bin")
    val = load_tokens("val_t3_bpe.bin")

    kw = {"n": vocab}
    if args.width:
        kw["d"] = args.width
    model = A.build(args.model, **kw)
    npar = A.n_params(model)
    flops_per_tok = model.flops(T_OK) / T_OK
    if args.count_only:
        print(f"{args.model} d={getattr(model,'d','?')} params={npar} flops/token={flops_per_tok:.0f}")
        return

    run = f"{args.model}_d{getattr(model, 'd', 0)}_{args.split}_lr{args.lr}_s{args.seed}_{args.tag}"
    print(f"[{run}] params={npar} chars/token={char_per_tok_tr:.3f} budget={args.minutes} min", flush=True)

    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, nesterov=True)
    eval_model = copy.deepcopy(model)
    ema_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    gen = torch.Generator().manual_seed(args.seed * 7919 + 13)
    model.train()

    step, tokens, chars, cum_flops = 0, 0, 0.0, 0.0
    t0, w0 = time.process_time(), time.time()
    budget = args.minutes * 60
    next_eval = list(EVAL_AT)
    evals = []

    def do_eval(stamp, cpu, wall):
        for weights in ("raw", "ema"):
            m = model
            if weights == "ema":
                eval_model.load_state_dict(ema_state)
                m = eval_model
            nll = evaluate(m, val, vocab)
            bpc = nll / char_per_tok / math.log(2)
            evals.append(dict(model=args.model, split=args.split, seed=args.seed, tag=args.tag,
                              weights=weights, params=npar, eval_at_s=stamp, cpu_s=round(cpu, 1),
                              wall_s=round(wall, 1), val_bpc=round(bpc, 4),
                              chars_per_s=round(chars / max(wall, 1e-9), 1), cum_flops=cum_flops,
                              step=step))
            print(f"  {stamp:4d}s {weights:3s} bpc={bpc:.4f}", flush=True)
        with open(os.path.join(CSVD, f"eval_{run}.csv"), "w", newline="") as ef:
            w = csv.DictWriter(ef, fieldnames=list(evals[0]))
            w.writeheader()
            w.writerows(evals)

    with open(os.path.join(CSVD, f"train_{run}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "cpu_s", "wall_s", "loss", "tokens_seen", "chars_seen",
                    "cum_flops", "chars_per_s", "lr", "params"])
        while True:
            cpu = time.process_time() - t0
            wall = time.time() - w0
            if cpu >= budget:
                break
            lr = args.lr * 0.5 * (1 + math.cos(math.pi * min(cpu / budget, 1.0)))
            for g in opt.param_groups:
                g["lr"] = lr
            x, y = get_batch(train, gen)
            logits, _ = model(x)
            loss = F.cross_entropy(logits.reshape(-1, vocab), y.reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                for k, a in ema_state.items():
                    a.mul_(args.ema).add_(model.state_dict()[k], alpha=1 - args.ema)
            step += 1
            tokens += x.numel()
            chars += x.numel() * char_per_tok_tr
            cum_flops += model.flops(T_OK) * 3.0 * B_OK
            cpu = time.process_time() - t0
            wall = time.time() - w0
            if step % 5 == 0 or cpu >= budget:
                w.writerow([step, f"{cpu:.2f}", f"{wall:.2f}", f"{loss.item():.4f}", tokens,
                            int(chars), f"{cum_flops:.3e}", f"{chars / max(wall, 1e-9):.1f}",
                            f"{lr:.4g}", npar])
                f.flush()
            if next_eval and cpu >= next_eval[0]:
                do_eval(next_eval.pop(0), cpu, wall)

    cpu, wall = time.process_time() - t0, time.time() - w0
    do_eval(int(cpu), cpu, wall)
    torch.save({"model": model.state_dict(), "ema": ema_state, "model_name": args.model},
               os.path.join(CKPT, f"{run}.pt"))
    raw = min((e for e in evals if e["weights"] == "raw"), key=lambda e: e["eval_at_s"])
    best_raw = min((e for e in evals if e["weights"] == "raw"), key=lambda e: e["val_bpc"])
    print(json.dumps(dict(run=run, model=args.model, split=args.split, lr=args.lr, seed=args.seed,
                          params=npar, steps=step, chars=int(chars), cpu_s=round(cpu, 1),
                          wall_s=round(wall, 1), chars_per_s=round(chars / max(wall, 1e-9), 1),
                          final_raw_bpc=raw["val_bpc"], best_raw_bpc=best_raw["val_bpc"],
                          best_raw_at=best_raw["eval_at_s"])), flush=True)


if __name__ == "__main__":
    main()
