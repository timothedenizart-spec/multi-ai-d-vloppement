#!/usr/bin/env python3
"""Tour 2 — distillation lab, step-based budgets and soft targets held in RAM.

Reads the corpus and the teacher cache written in tour 1 (data/), writes only under
results/recherche/distillation-tour2/. Modes: ce (text only), kdc (precomputed
teacher logits), kd (teacher forward in the loop), synth (teacher-generated text).
"""
import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DATA = "data"
OUT = "results/recherche/distillation-tour3"


class Block(nn.Module):
    def __init__(self, d, nh):
        super().__init__()
        self.nh = nh
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.fc = nn.Linear(d, 4 * d)
        self.out = nn.Linear(4 * d, d)

    def forward(self, x):
        B, T, D = x.shape
        h = self.ln1(x)
        q, k, v = self.qkv(h).split(D, dim=2)
        q = q.view(B, T, self.nh, D // self.nh).transpose(1, 2)
        k = k.view(B, T, self.nh, D // self.nh).transpose(1, 2)
        v = v.view(B, T, self.nh, D // self.nh).transpose(1, 2)
        att = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        att = att.transpose(1, 2).reshape(B, T, D)
        x = x + self.proj(att)
        x = x + self.out(F.gelu(self.fc(self.ln2(x))))
        return x


class LM(nn.Module):
    def __init__(self, vocab, d, nlayers, nh, ctx):
        super().__init__()
        self.ctx = ctx
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList([Block(d, nh) for _ in range(nlayers)])
        self.ln = nn.LayerNorm(d)

    def forward(self, idx):
        B, T = idx.shape
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))[None]
        for b in self.blocks:
            x = b(x)
        return self.ln(x) @ self.tok.weight.T


def build(cfg, vocab):
    m = LM(vocab, cfg["d"], cfg["layers"], cfg["heads"], cfg["ctx"])
    for mod in m.modules():
        if isinstance(mod, nn.Linear):
            nn.init.normal_(mod.weight, 0, 0.02)
            nn.init.zeros_(mod.bias)
        if isinstance(mod, nn.Embedding):
            nn.init.normal_(mod.weight, 0, 0.02)
    return m


def load_ids(path, stoi):
    txt = open(path).read()
    unk = stoi.get(" ", 0)
    return np.array([stoi.get(c, unk) for c in txt], dtype=np.int16)


def sample(arr, ctx, batch, rng, lo=0, hi=None):
    hi = len(arr) - ctx - 1 if hi is None else hi
    lo = max(0, min(lo, hi - 1))
    ix = rng.integers(lo, hi, size=batch)
    xb = np.stack([arr[i:i + ctx] for i in ix]).astype(np.int64)
    yb = np.stack([arr[i + 1:i + 1 + ctx] for i in ix]).astype(np.int64)
    return torch.from_numpy(xb), torch.from_numpy(yb), ix


@torch.no_grad()
def evaluate(model, val, ctx, batch=64):
    model.eval()
    total, ntok = 0.0, 0
    cur = []

    def flush(cur):
        xb = torch.from_numpy(np.stack([val[s:s + ctx] for s in cur]).astype(np.int64))
        yb = torch.from_numpy(np.stack([val[s + 1:s + 1 + ctx] for s in cur]).astype(np.int64))
        return (F.cross_entropy(model(xb).reshape(-1, model.tok.num_embeddings),
                                yb.reshape(-1), reduction="sum").item(), yb.numel())

    for s in range(0, len(val) - ctx - 1, ctx):
        cur.append(s)
        if len(cur) == batch:
            a, b = flush(cur)
            total += a
            ntok += b
            cur = []
    if cur:
        a, b = flush(cur)
        total += a
        ntok += b
    model.train()
    return total / ntok / math.log(2)


@torch.no_grad()
def sample_text(model, itos, stoi, prompt, n=160, T=0.7):
    model.eval()
    ids = [stoi.get(c, 0) for c in prompt][-model.ctx:] or [0]
    idx = torch.tensor([ids])
    out = [itos[i] for i in ids]
    for _ in range(n):
        p = torch.softmax(model(idx[:, -model.ctx:])[0, -1] / T, -1)
        nxt = int(torch.multinomial(p, 1))
        out.append(itos[nxt])
        idx = torch.cat([idx, torch.tensor([[nxt]])], 1)
    model.train()
    return "".join(out)


def word_realness(text, vocab_words):
    ws = [w.strip('.,;:!?()[]"\'') for w in text.replace("\n", " ").split()]
    ws = [w for w in ws if len(w) > 1]
    return sum(w in vocab_words for w in ws) / max(1, len(ws))


def cmd_train(a):
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    rng = np.random.default_rng(a.seed)
    vocab = json.load(open(f"{DATA}/vocab.json"))
    tk = None
    if a.teacher:
        tk = torch.load(a.teacher, map_location="cpu", weights_only=False)
        vocab = tk["vocab"]
    stoi = {c: i for i, c in enumerate(vocab)}
    train = load_ids(a.train_file, stoi)
    val = load_ids(f"{DATA}/val.txt", stoi)
    synth = load_ids(a.synth_file, stoi) if a.synth_file else None
    cache = None
    if a.cache:  # keep the soft targets in RAM: 1M x 80 float32 = 320 MB
        cache = np.load(a.cache).astype(np.float32)
    cfg = {"d": a.d, "layers": a.layers, "heads": a.heads, "ctx": a.ctx}
    model = build(cfg, len(vocab))
    if a.init:  # warm start (second cosine cycle)
        init = torch.load(a.init, map_location="cpu", weights_only=False)
        model.load_state_dict(init["model"])
        print(f"init from {a.init}", flush=True)
    npar = sum(p.numel() for p in model.parameters())
    teacher = None
    if tk is not None:
        teacher = LM(len(vocab), tk["cfg"]["d"], tk["cfg"]["layers"],
                     tk["cfg"]["heads"], tk["cfg"]["ctx"])
        teacher.load_state_dict(tk["model"])
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.01)
    os.makedirs(a.outdir, exist_ok=True)
    csvp = f"{a.outdir}/{a.name}.csv"
    with open(csvp, "w") as f:
        f.write("step,elapsed_s,loss,lr,tokens_seen,bpc_val,phase\n")
    budget = a.minutes * 60
    marks = [60, 180, 600]
    done = set()
    t0 = time.time()
    step = toks = 0
    loss_acc = loss_n = 0.0
    while True:
        el = time.time() - t0
        if a.max_steps:
            if step >= a.max_steps:
                break
            p = step / a.max_steps
        else:
            if el >= budget:
                break
            p = el / budget
        warm = min(1.0, p / 0.03) if p < 0.03 else 1.0
        lr = a.lr * warm * 0.5 * (1 + math.cos(math.pi * p))
        for g in opt.param_groups:
            g["lr"] = max(lr, 1e-5)
        if a.synth_file and rng.random() > a.synth_mix:
            xb, yb, ix = sample(synth, a.ctx, a.batch, rng)
            phase = "synth"
        else:
            hi = len(cache) - a.ctx - 1 if cache is not None else None
            xb, yb, ix = sample(train, a.ctx, a.batch, rng, 0, hi)
            phase = "real"
        logits = model(xb)
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), yb.reshape(-1))
        loss = ce
        if cache is not None:
            rows = ix[:, None] + np.arange(a.ctx)[None, :]
            tl = torch.from_numpy(cache[rows])
            Tt = a.temp
            kl = F.kl_div(F.log_softmax(logits / Tt, -1), F.log_softmax(tl / Tt, -1),
                          log_target=True, reduction="sum")
            kl = kl / logits.shape[0] / logits.shape[1] * (Tt * Tt)
            loss = a.lam * kl + (1 - a.lam) * ce
            phase = f"kdc_T{a.temp}_l{a.lam}"
        elif teacher is not None:
            with torch.no_grad():
                tl = teacher(xb)
            Tt = a.temp
            kl = F.kl_div(F.log_softmax(logits / Tt, -1), F.log_softmax(tl / Tt, -1),
                          log_target=True, reduction="sum")
            kl = kl / logits.shape[0] / logits.shape[1] * (Tt * Tt)
            loss = a.lam * kl + (1 - a.lam) * ce
            phase = f"kd_T{a.temp}_l{a.lam}"
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        toks += yb.numel()
        loss_acc += float(loss.detach())
        loss_n += 1
        el = time.time() - t0
        if step % 20 == 0:
            with open(csvp, "a") as f:
                f.write(f"{step},{el:.1f},{loss_acc / loss_n:.4f},{lr:.5f},{toks},,{phase}\n")
            loss_acc = loss_n = 0
        for m in marks:
            if el >= m and m not in done:
                done.add(m)
                bpc = evaluate(model, val, a.ctx)
                with open(csvp, "a") as f:
                    f.write(f"{step},{el:.1f},,,{toks},{bpc:.4f},eval@{m}\n")
                print(f"eval {el:.0f}s step={step} bpc={bpc:.4f}", flush=True)
    bpc = evaluate(model, val, a.ctx)
    el = time.time() - t0
    vocab_words = set(w for w in open(f"{DATA}/train.txt").read().replace("\n", " ").split()
                      if w.isalpha() and len(w) > 1)
    smp = [sample_text(model, vocab, stoi, "\n", n=160, T=0.7) for _ in range(3)]
    res = {"name": a.name, "params": npar, "mode": a.mode, "seed": a.seed, "cfg": cfg,
           "budget_min": a.minutes, "max_steps": a.max_steps, "elapsed_s": round(el, 1),
           "steps": step, "tokens_seen": toks, "chars_per_s": round(toks / el, 1),
           "bpc_final": round(bpc, 4), "temp": a.temp, "lam": a.lam,
           "synth_mix_real": a.synth_mix if a.synth_file else None,
           "word_realness": round(float(np.mean([word_realness(s, vocab_words) for s in smp])), 3),
           "samples": smp}
    for m in marks:
        if m in done:
            row = [l for l in open(csvp) if f"eval@{m}" in l]
            if row:
                res[f"bpc_at_{m}s"] = float(row[-1].split(",")[5])
    json.dump(res, open(f"{a.outdir}/{a.name}.json", "w"), indent=1)
    torch.save({"model": model.state_dict(), "cfg": cfg, "vocab": vocab},
               f"{a.outdir}/{a.name}.pt")
    print(json.dumps({k: v for k, v in res.items() if k != "samples"}, indent=1), flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("train")
    p.add_argument("--name", required=True)
    p.add_argument("--outdir", default=OUT)
    p.add_argument("--mode", default="ce", choices=["ce", "kd", "kdc", "synth"])
    p.add_argument("--d", type=int, default=64)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--ctx", type=int, default=64)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--minutes", type=float, default=5)
    p.add_argument("--max-steps", dest="max_steps", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--teacher", default=None)
    p.add_argument("--init", default=None)
    p.add_argument("--cache", default=None)
    p.add_argument("--temp", type=float, default=1.0)
    p.add_argument("--lam", type=float, default=1.0)
    p.add_argument("--synth-file", dest="synth_file", default=None)
    p.add_argument("--synth-mix", dest="synth_mix", type=float, default=0.0)
    p.add_argument("--train-file", dest="train_file", default=f"{DATA}/train.txt")
    p = sub.add_parser("evalckpt")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    if a.cmd == "train":
        cmd_train(a)
    else:
        torch.set_num_threads(a.threads)
        ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
        c = ck["cfg"]
        m = LM(len(ck["vocab"]), c["d"], c["layers"], c["heads"], c["ctx"])
        m.load_state_dict(ck["model"])
        stoi = {ch: i for i, ch in enumerate(ck["vocab"])}
        val = load_ids(f"{DATA}/val.txt", stoi)
        print(json.dumps({"ckpt": a.ckpt,
                          "params": sum(p.numel() for p in m.parameters()),
                          "bpc": round(evaluate(m, val, c["ctx"]), 4)}))


if __name__ == "__main__":
    main()
