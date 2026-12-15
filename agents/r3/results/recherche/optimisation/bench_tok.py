#!/usr/bin/env python3
"""Token-level bench (BPE 1024) reusing the round-1 optimisers / EMA / schedules.

bpc is always bits per *character* (total CE bits / characters covered), so it is
comparable with the byte models and with R1's numbers.
"""
import csv, json, math, os, time
import numpy as np
import torch
import torch.nn as nn
from bench_lib import EMA, build_optimizer, lr_at, set_lr_scaled, LOG2

VOCAB = 1024


class BatchSourceTok:
    def __init__(self, path, batch, seq, seed=0):
        self.data = torch.from_numpy(np.load(path).astype(np.int64))
        self.batch, self.seq = batch, seq
        self.max_start = len(self.data) - seq - 1
        self.g = torch.Generator().manual_seed(seed)

    def next(self):
        s = torch.randint(0, self.max_start, (self.batch,), generator=self.g)
        idx = s[:, None] + torch.arange(self.seq + 1)[None, :]
        w = self.data[idx]
        return w[:, :-1], w[:, 1:]


class TokenGRU(nn.Module):
    def __init__(self, vocab=VOCAB, emb=16, hid=64):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb)
        self.gru = nn.GRU(emb, hid, batch_first=True)
        self.head = nn.Linear(hid, vocab)
        nn.init.normal_(self.emb.weight, std=0.05)

    def forward(self, x):
        return self.head(self.gru(self.emb(x))[0])


def n_params_tok(vocab=VOCAB, emb=16, hid=64):
    return sum(p.numel() for p in TokenGRU(vocab, emb, hid).parameters())


@torch.no_grad()
def evaluate_tok(model, ids, off, n_batches=12, eval_batch=64, seq=64):
    tot_bits, tot_chars = 0.0, 0
    g = torch.Generator().manual_seed(999)
    lossf = nn.CrossEntropyLoss(reduction="sum")
    for _ in range(n_batches):
        s = torch.randint(0, len(ids) - seq - 1, (eval_batch,), generator=g)
        idx = s[:, None] + torch.arange(seq + 1)[None, :]
        w = ids[idx]
        x, y = w[:, :-1], w[:, 1:]
        out = model(x)
        tot_bits += lossf(out.reshape(-1, VOCAB), y.reshape(-1)).item()
        # characters spanned by each window: from first token start to last token end
        starts = s.numpy()
        for st in starts:
            tot_chars += int(off[st + seq - 1][1]) - int(off[st][0])
    return tot_bits / tot_chars / LOG2


def run_tok(cfg, outdir):
    torch.set_num_threads(cfg.get("threads", 1))
    torch.manual_seed(cfg.get("seed", 0))
    d = os.path.join(outdir, cfg["name"])
    os.makedirs(d, exist_ok=True)
    model = TokenGRU(cfg.get("vocab", VOCAB), cfg.get("emb", 16), cfg.get("hid", 64))
    opt, clip = build_optimizer(cfg["opt"], model, cfg["lr"], wd=cfg.get("wd", 0.01),
                                clip=cfg.get("clip", 1.0))
    scales = [1.0] * (2 if isinstance(opt, tuple) else 1)
    ema = EMA(model, cfg.get("ema_decay", 0.998)) if cfg.get("ema", True) else None
    src = BatchSourceTok("data3/train.ids.npy", cfg["batch"], cfg["seq"], seed=cfg.get("seed", 0) + 7)
    ids = torch.from_numpy(np.load("data3/val.ids.npy").astype(np.int64))
    off = np.load("data3/val_off.npy")
    cpt = json.load(open("data3/meta.json"))["chars_per_token_val"]
    lossf = nn.CrossEntropyLoss()

    sc = open(os.path.join(d, "step.csv"), "w", newline="")
    sw = csv.writer(sc); sw.writerow(["t_s", "step", "chars", "train_loss", "lr", "grad_norm"])
    ec = open(os.path.join(d, "eval.csv"), "w", newline="")
    ew = csv.writer(ec); ew.writerow(["t_s", "step", "chars", "bpc", "bpc_ema", "eval_s"])
    eval_at = list(cfg.get("eval_at", [60, 180, 600]))
    seconds, max_steps = cfg.get("seconds", 600), cfg.get("max_steps", 10**9)
    log_every = cfg.get("log_every", 100)
    cpu0, t0 = time.process_time(), time.perf_counter()
    step = chars = 0
    cur_loss = 0.0
    evals = []
    while step < max_steps:
        elapsed = time.perf_counter() - t0
        if elapsed >= seconds:
            break
        eff = lr_at(cfg.get("sched", "const"), cfg["lr"], elapsed / seconds)
        set_lr_scaled(opt, eff, scales)
        x, y = src.next()
        loss = lossf(model(x).reshape(-1, VOCAB), y.reshape(-1))
        opt0 = opt[0] if isinstance(opt, tuple) else opt
        opt0.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.get("clip", 1.0)).item() \
            if cfg.get("clip") else None
        step += 1
        chars += int(cfg["batch"] * cfg["seq"] * cpt)
        for o in (opt if isinstance(opt, tuple) else (opt,)):
            o.step()
        if ema:
            ema.update(model)
        cur_loss = loss.item()
        if step % log_every == 0:
            sw.writerow([f"{time.perf_counter()-t0:.2f}", step, chars, f"{cur_loss:.5f}",
                         f"{opt0.param_groups[0]['lr']:.6g}", gn])
            sc.flush()
        while eval_at and time.perf_counter() - t0 >= eval_at[0]:
            ts = eval_at.pop(0)
            te = time.perf_counter()
            b1 = evaluate_tok(model, ids, off)
            b2 = None
            if ema:
                bak = {k: v.detach().clone() for k, v in model.state_dict().items()}
                model.load_state_dict(ema.shadow, strict=True)
                b2 = evaluate_tok(model, ids, off)
                model.load_state_dict(bak, strict=True)
            ew.writerow([f"{ts:.0f}", step, chars, f"{b1:.4f}",
                         "" if b2 is None else f"{b2:.4f}", f"{time.perf_counter()-te:.2f}"])
            ec.flush()
            evals.append({"t_s": ts, "step": step, "bpc": b1, "bpc_ema": b2})
    b1 = evaluate_tok(model, ids, off)
    b2 = None
    if ema:
        model.load_state_dict(ema.shadow, strict=True)
        b2 = evaluate_tok(model, ids, off)
    wall = time.perf_counter() - t0
    ew.writerow([f"{wall:.0f}", step, chars, f"{b1:.4f}", "" if b2 is None else f"{b2:.4f}", "0"])
    sc.close(); ec.close()
    out = dict(cfg, params=n_tok_params(cfg), steps=step, chars=chars, wall_s=round(wall, 2),
               bpc_end=b1, bpc_ema_end=b2, chars_per_s=round(chars / wall, 1),
               bpc_curve=evals, cpu_s=round(time.process_time() - cpu0, 1))
    json.dump(out, open(os.path.join(d, "summary.json"), "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("name", "opt", "lr", "steps", "chars",
                                          "chars_per_s", "bpc_end", "bpc_ema_end",
                                          "wall_s", "params")}), flush=True)
    return out


def n_tok_params(cfg):
    return n_params_tok(cfg.get("vocab", VOCAB), cfg.get("emb", 16), cfg.get("hid", 64))


if __name__ == "__main__":
    import sys
    print("params token model (1024,16,64):", n_params_tok())
    cfgs = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
    for c in cfgs:
        path = os.path.join("runs", c["name"], "summary.json")
        if os.path.exists(path):
            print("skip", c["name"], flush=True)
            continue
        run_tok(c, "runs")
        r = json.load(open(path))
        with open("logs/totals.csv", "a") as f:
            f.write(json.dumps({k: r.get(k) for k in ("name", "opt", "lr", "sched", "batch",
                                                      "seq", "params", "steps", "chars",
                                                      "wall_s", "cpu_s", "chars_per_s",
                                                      "bpc_end", "bpc_ema_end",
                                                      "bpc_curve")}) + "\n")
