"""Cross-test harness: same rules as train.py, but data/tokenizer/optimizer can change.

  --data byte|bpe      corpus: build/train.bin (1 M bytes) or build/train_bpe.bin (3 M chars, BPE 1024)
  --opt  adamw|sgd     SGD 1.0 + nesterov + clip 1.0 + cosinus + EMA 0.998 is the R3 recipe
  bpc is ALWAYS bits per character (BPE: nats/token x chars/token / ln2).
"""
import argparse
import copy
import csv
import json
import math
import os
import time

import torch
import torch.nn.functional as F

import architecture as A

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
BUILD = os.path.join(ROOT, "build")
CSVD = os.path.join(ROOT, "csv")
CKPT = os.path.join(ROOT, "ckpt")

T_OK, B_OK = 256, 64
EVAL_AT = (30, 60, 120, 180, 600)


def load_tokens(fname, vocab):
    import numpy as np
    dt = np.uint16 if vocab > 255 else np.uint8
    return torch.from_numpy(np.fromfile(os.path.join(BUILD, fname), dtype=dt).astype("int64"))


def get_batch(data, gen, bs=B_OK, T=T_OK):
    ix = torch.randint(0, len(data) - T - 1, (bs,), generator=gen)
    x = torch.stack([data[i:i + T] for i in ix])
    y = torch.stack([data[i + 1:i + T + 1] for i in ix])
    return x, y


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
    return total / n  # nats per token


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--minutes", type=float, default=10.0)
    ap.add_argument("--tag", default="X10")
    ap.add_argument("--data", choices=["byte", "bpe"], default="byte")
    ap.add_argument("--opt", choices=["adamw", "sgd"], default="adamw")
    ap.add_argument("--lr", type=float, default=0.0)
    ap.add_argument("--cosine", action="store_true")
    ap.add_argument("--ema", type=float, default=0.0)
    ap.add_argument("--width", type=int, default=0)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--count-only", action="store_true")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    os.makedirs(CSVD, exist_ok=True)
    os.makedirs(CKPT, exist_ok=True)

    if args.data == "bpe":
        vocab = 1024
        char_per_tok = json.load(open(os.path.join(BUILD, "val_bpe_info.json")))["chars_per_token"]
        train = load_tokens("train_bpe.bin", vocab)
        val = load_tokens("val_bpe.bin", vocab)
        char_per_tok_tr = json.load(open(os.path.join(BUILD, "train_bpe_info.json")))["chars_per_token"]
    else:
        vocab = 256
        char_per_tok = char_per_tok_tr = 1.0
        train = load_tokens("train.bin", 256)
        val = load_tokens("val.bin", 256)

    kw = {"n": vocab}
    if args.width:
        kw["d"] = args.width
    model = A.build(args.model, **kw)
    npar = A.n_params(model)
    flops_per_tok = model.flops(T_OK) / T_OK
    if args.count_only:
        print(f"{args.model} d={getattr(model,'d','?')} vocab={vocab} params={npar} flops/token={flops_per_tok:.0f}")
        return

    run = f"{args.model}_{args.data}_{args.opt}_s{args.seed}_{args.tag}"
    log_path = os.path.join(CSVD, f"train_{run}.csv")
    eval_path = os.path.join(CSVD, f"eval_{run}.csv")
    print(f"[{run}] params={npar} vocab={vocab} flops/tok={flops_per_tok:.0f} budget={args.minutes}min", flush=True)

    lr0 = args.lr if args.lr else (1.0 if args.opt == "sgd" else 2e-3)
    if args.opt == "sgd":
        opt = torch.optim.SGD(model.parameters(), lr=lr0, momentum=0.9, nesterov=True)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=lr0, weight_decay=0.01, betas=(0.9, 0.95))
    eval_model = copy.deepcopy(model) if args.ema else None
    ema_state = {k: v.detach().clone() for k, v in model.state_dict().items()} if args.ema else None

    gen = torch.Generator().manual_seed(args.seed * 7919 + 13)
    model.train()
    step, chars, cum_flops = 0, 0.0, 0.0
    running, run_n = 0.0, 0
    t0, w0 = time.process_time(), time.time()
    next_eval = list(EVAL_AT)
    evals = []
    budget = args.minutes * 60

    def do_eval(stamp, cpu):
        m = model
        if eval_model is not None:
            eval_model.load_state_dict(ema_state)
            m = eval_model
        nll = evaluate(m, val, vocab)
        bpc = nll / char_per_tok / math.log(2)  # nats/token -> nats/char -> bits/char
        evals.append(dict(model=args.model, data=args.data, opt=args.opt, seed=args.seed, tag=args.tag,
                          params=npar, vocab=vocab, eval_at_s=stamp, cpu_s=round(cpu, 1),
                          val_bpc=round(bpc, 4), tok_per_s=round(tokens / max(wall, 1e-9), 1),
                          chars_per_s=round(chars / max(wall, 1e-9), 1), cum_flops=cum_flops, step=step))
        print(f"  {stamp:4d}s eval bpc={bpc:.4f}", flush=True)
        with open(eval_path, "w", newline="") as ef:
            ew = csv.DictWriter(ef, fieldnames=list(evals[0]))
            ew.writeheader()
            ew.writerows(evals)

    with open(log_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "cpu_s", "wall_s", "loss", "bpc_train_avg", "tokens_seen",
                    "chars_seen", "cum_flops", "chars_per_s", "lr", "params"])
        tokens = 0
        while True:
            cpu = time.process_time() - t0
            wall = time.time() - w0
            if cpu >= budget:
                break
            if args.cosine:
                lr = lr0 * 0.5 * (1 + math.cos(math.pi * min(cpu / budget, 1.0)))
                for g in opt.param_groups:
                    g["lr"] = lr
            x, y = get_batch(train, gen)
            logits, _ = model(x)
            loss = F.cross_entropy(logits.reshape(-1, vocab), y.reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if ema_state is not None:
                with torch.no_grad():
                    for k, a in ema_state.items():
                        a.mul_(args.ema).add_(model.state_dict()[k], alpha=1 - args.ema)
            step += 1
            tokens += x.numel()
            chars += x.numel() * char_per_tok_tr
            cum_flops += model.flops(T_OK) * 3.0 * B_OK
            running += loss.item()
            run_n += 1
            cpu = time.process_time() - t0
            wall = time.time() - w0
            if step % 5 == 0 or cpu >= budget:
                w.writerow([step, f"{cpu:.2f}", f"{wall:.2f}", f"{loss.item():.4f}",
                            f"{running / run_n:.4f}", tokens, int(chars), f"{cum_flops:.3e}",
                            f"{chars / max(wall, 1e-9):.1f}",
                            f"{opt.param_groups[0]['lr']:.4g}", npar])
                f.flush()
            if next_eval and cpu >= next_eval[0]:
                stamp = next_eval.pop(0)
                do_eval(stamp, cpu)
    cpu = time.process_time() - t0
    wall = time.time() - w0
    do_eval(int(cpu), cpu)
    summary = dict(run=run, model=args.model, data=args.data, opt=args.opt, seed=args.seed,
                   params=npar, vocab=vocab, flops_per_token=flops_per_tok, budget_min=args.minutes,
                   steps=step, tokens=tokens, chars=int(chars), cpu_s=round(cpu, 1),
                   chars_per_s=round(chars / max(wall, 1e-9), 1), cum_flops=cum_flops,
                   val_bpc=evals[-1]["val_bpc"])
    open(os.path.join(CSVD, f"summary_{run}.json"), "w").write(json.dumps(summary, indent=1))
    torch.save({"model": model.state_dict(), "ema": ema_state},
               os.path.join(CKPT, f"{run}.pt"))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
