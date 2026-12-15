"""Training harness: fixed params, fixed CPU budget, bpc vs CPU-time / FLOPs curves.

Usage:
  python train.py --model gru --seed 0 --minutes 10 --tag phaseA
"""
import argparse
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

T_OK = 256      # sequence length (chars)
B_OK = 64       # batch size -> 16384 chars / step
LR = 2e-3
EVAL_AT = (30, 60, 120, 180, 600)


def load_bytes(name):
    return torch.tensor(list(open(os.path.join(BUILD, name), "rb").read()), dtype=torch.long)


def get_batch(data, gen, bs=B_OK, T=T_OK):
    ix = torch.randint(0, len(data) - T - 1, (bs,), generator=gen)
    x = torch.stack([data[i:i + T] for i in ix])
    y = torch.stack([data[i + 1:i + T + 1] for i in ix])
    return x, y


@torch.no_grad()
def evaluate(model, val, bs=B_OK, T=T_OK):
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
        total += F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1), reduction="sum").item()
        n += y.numel()
    model.train()
    return total / n / math.log(2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--minutes", type=float, default=10.0)
    ap.add_argument("--tag", default="phaseA")
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--width", type=int, default=0)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--count-only", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    os.makedirs(CSVD, exist_ok=True)
    os.makedirs(CKPT, exist_ok=True)

    kw = {}
    if args.width:
        kw["d"] = args.width
    if args.model == "iter":
        kw["K"] = args.K
    model = A.build(args.model, **kw)
    npar = A.n_params(model)
    flops_per_tok = model.flops(T_OK) / T_OK
    label = args.model + (f"_K{args.K}" if args.model == "iter" else "")
    if args.count_only:
        print(f"{label}\td={getattr(model,'d','?')}\tparams={npar}\tflops/token={flops_per_tok:.0f}")
        return

    run = f"{label}_s{args.seed}_{args.tag}"
    log_path = os.path.join(CSVD, f"train_{run}.csv")
    eval_path = os.path.join(CSVD, f"eval_{run}.csv")
    ck_path = os.path.join(CKPT, f"{run}.pt")
    print(f"[{run}] params={npar} flops/token={flops_per_tok:.0f} budget={args.minutes}min CPU")

    if args.resume and os.path.exists(ck_path):
        model.load_state_dict(torch.load(ck_path)["model"])
        print("resumed weights from", ck_path)

    train, val = load_bytes("train.bin"), load_bytes("val.bin")
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01, betas=(0.9, 0.95))
    gen = torch.Generator().manual_seed(args.seed * 7919 + 13)
    model.train()

    step, chars, cum_flops = 0, 0, 0.0
    running, run_n = 0.0, 0
    t0 = time.process_time()
    w0 = time.time()
    next_eval = list(EVAL_AT)
    evals = []

    with open(log_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "cpu_s", "wall_s", "loss", "bpc_train_avg", "chars_seen",
                    "cum_flops", "chars_per_s", "params"])
        while True:
            cpu = time.process_time() - t0
            if cpu >= args.minutes * 60:
                break
            x, y = get_batch(train, gen)
            logits, _ = model(x)
            loss = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            chars += x.numel()
            cum_flops += model.flops(T_OK) * 3.0 * B_OK  # x3 for fwd+bwd, x batch
            running += loss.item(); run_n += 1
            cpu = time.process_time() - t0
            wall = time.time() - w0
            if step % 5 == 0 or cpu > args.minutes * 60:
                w.writerow([step, f"{cpu:.2f}", f"{wall:.2f}", f"{loss.item():.4f}",
                            f"{running / run_n:.4f}", chars, f"{cum_flops:.3e}",
                            f"{chars / max(wall, 1e-9):.1f}", npar])
                f.flush()
            if next_eval and cpu >= next_eval[0]:
                tgt = next_eval.pop(0)
                e0 = time.process_time()
                bpc = evaluate(model, val)
                evals.append(dict(model=label, seed=args.seed, tag=args.tag, params=npar,
                                  budget_min=args.minutes, eval_at_s=tgt,
                                  cpu_s=round(cpu, 1), val_bpc=round(bpc, 4),
                                  chars_per_s=round(chars / max(wall, 1e-9), 1),
                                  cum_flops=cum_flops, step=step))
                print(f"  {tgt:4d}s eval: bpc={bpc:.4f} (eval took {time.process_time()-e0:.1f}s)", flush=True)
                with open(eval_path, "w", newline="") as ef:
                    ew = csv.DictWriter(ef, fieldnames=list(evals[0]))
                    ew.writeheader(); ew.writerows(evals)

    cpu_final = time.process_time() - t0
    wall_final = time.time() - w0
    bpc_final = evaluate(model, val)
    evals.append(dict(model=label, seed=args.seed, tag=args.tag, params=npar,
                      budget_min=args.minutes, eval_at_s=round(cpu_final, 1),
                      cpu_s=round(cpu_final, 1), val_bpc=round(bpc_final, 4),
                      chars_per_s=round(chars / max(wall_final, 1e-9), 1),
                      cum_flops=cum_flops, step=step))
    with open(eval_path, "w", newline="") as ef:
        ew = csv.DictWriter(ef, fieldnames=list(evals[0]))
        ew.writeheader(); ew.writerows(evals)
    torch.save({"model": model.state_dict()}, ck_path)
    summary = dict(run=run, model=label, seed=args.seed, tag=args.tag, params=npar,
                   flops_per_token=flops_per_tok, budget_min=args.minutes, steps=step,
                   chars_seen=chars, cpu_s=round(cpu_final, 1), wall_s=round(wall_final, 1),
                   chars_per_s=round(chars / max(wall_final, 1e-9), 1),
                   cum_flops=cum_flops, val_bpc=round(bpc_final, 4),
                   bpc_at={str(e["eval_at_s"]): e["val_bpc"] for e in evals})
    open(os.path.join(CSVD, f"summary_{run}.json"), "w").write(json.dumps(summary, indent=1))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
