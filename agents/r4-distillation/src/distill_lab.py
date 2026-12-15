#!/usr/bin/env python3
"""Distillation lab: does a 100k student learn faster by imitating a bigger teacher?

CPU only. Corpus: French Gutenberg, ASCII-normalised (1 byte = 1 character, so bpc
is bits per character). Subcommands: prep, bench, train, generate, orders.

Honest-budget rules: every run stops at its wall-clock budget (threads=1 per
process, so wall time == CPU time of the process), logs a CSV every few steps and
resumes from its last checkpoint.
"""
import argparse
import hashlib
import json
import math
import os
import random
import time
import unicodedata

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DATA = "data"
TRAIN_BOOKS = ["data/pg17489.txt", "data/pg17989.txt", "data/pg5097.txt"]
VAL_BOOK = "data/pg800.txt"
N_TRAIN = 1_000_000
N_VAL = 100_000


# --------------------------------------------------------------------------- data
def strip_gutenberg(t):
    j = t.find("*** END OF")
    if j != -1:
        t = t[:j]
    i = t.find("*** START OF")
    if i != -1:
        nl = t.find("\n", i)
        if nl != -1:
            t = t[nl + 1:]
    return t


def normalize(t):
    t = t.replace("\r\n", "\n").replace("\r", "\n")
    for a, b in [("\u0153", "oe"), ("\u0152", "OE"), ("\u00e6", "ae"),
                 ("\u2019", "'"), ("\u00ab", '"'), ("\u00bb", '"'),
                 ("\u2014", "-"), ("\u2013", "-"), ("\u2026", "...")]:
        t = t.replace(a, b)
    t = unicodedata.normalize("NFKD", t)
    t = "".join(c for c in t if not unicodedata.combining(c))
    out = []
    for c in t:
        if c == "\n" or 32 <= ord(c) < 127:
            out.append(c)
        else:
            out.append(" ")
    lines = [l.rstrip() for l in "".join(out).split("\n")]
    keep, blank = [], 0
    for l in lines:
        if not l.strip():
            blank += 1
            if blank > 1:
                continue
        else:
            blank = 0
        while "  " in l:
            l = l.replace("  ", " ")
        keep.append(l)
    return "\n".join(keep)


def cmd_prep(a):
    os.makedirs(DATA, exist_ok=True)
    parts, hashes = [], {}
    big = []
    per = N_TRAIN // len(TRAIN_BOOKS)
    for p in TRAIN_BOOKS:
        txt = normalize(strip_gutenberg(open(p, encoding="utf-8", errors="replace").read()))
        hashes[p] = hashlib.sha256(txt.encode()).hexdigest()
        parts.append(txt[:per])
        big.append(txt)
    train = "\n".join(parts)
    val = normalize(strip_gutenberg(open(VAL_BOOK, encoding="utf-8", errors="replace").read()))[:N_VAL]
    hashes[VAL_BOOK] = hashlib.sha256(val.encode()).hexdigest()
    open(f"{DATA}/train.txt", "w").write(train)
    open(f"{DATA}/train_big.txt", "w").write("\n".join(big))
    open(f"{DATA}/val.txt", "w").write(val)
    vocab = sorted(set(train) | set(val) | set("\n".join(big)))
    json.dump(vocab, open(f"{DATA}/vocab.json", "w"))
    out = {"train_chars": len(train), "val_chars": len(val), "vocab": len(vocab),
           "sha256": hashes,
           "file_sha256": {f: hashlib.sha256(open(f, "rb").read()).hexdigest()
                           for f in TRAIN_BOOKS + [VAL_BOOK]}}
    json.dump(out, open(f"{DATA}/hashes.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


def load_ids(path, stoi):
    txt = open(path).read()
    unk = stoi.get(" ", 0)
    return np.array([stoi.get(c, unk) for c in txt], dtype=np.int16)


# -------------------------------------------------------------------------- model
class Block(nn.Module):
    def __init__(self, d, nh, drop=0.0):
        super().__init__()
        self.nh = nh
        self.drop = nn.Dropout(drop)
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.fc = nn.Linear(d, 4 * d)
        self.out = nn.Linear(4 * d, d)

    def forward_cached(self, x, cache=None):
        B, T, D = x.shape
        h = self.ln1(x)
        q, k, v = self.qkv(h).split(D, dim=2)
        q = q.view(B, T, self.nh, D // self.nh).transpose(1, 2)
        k = k.view(B, T, self.nh, D // self.nh).transpose(1, 2)
        v = v.view(B, T, self.nh, D // self.nh).transpose(1, 2)
        if cache is not None:
            L = cache[0].shape[2]
            k = torch.cat([cache[0], k], 2)
            v = torch.cat([cache[1], v], 2)
            if T == 1:
                att = F.scaled_dot_product_attention(q, k, v)
            else:
                mask = torch.ones(T, L + T, dtype=torch.bool).tril(diagonal=L)
                att = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        else:
            att = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        att = att.transpose(1, 2).reshape(B, T, D)
        x = x + self.proj(att)
        x = x + self.out(F.gelu(self.fc(self.ln2(x))))
        return x, (k, v)

    def forward(self, x):
        B, T, D = x.shape
        h = self.ln1(x)
        q, k, v = self.qkv(h).split(D, dim=2)
        q = q.view(B, T, self.nh, D // self.nh).transpose(1, 2)
        k = k.view(B, T, self.nh, D // self.nh).transpose(1, 2)
        v = v.view(B, T, self.nh, D // self.nh).transpose(1, 2)
        att = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        att = att.transpose(1, 2).reshape(B, T, D)
        x = x + self.drop(self.proj(att))
        x = x + self.drop(self.out(F.gelu(self.fc(self.ln2(x)))))
        return x


class LM(nn.Module):
    def __init__(self, vocab, d, nlayers, nh, ctx, drop=0.0):
        super().__init__()
        self.ctx = ctx
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(ctx, d)
        self.drop = nn.Dropout(drop)
        self.blocks = nn.ModuleList([Block(d, nh, drop) for _ in range(nlayers)])
        self.ln = nn.LayerNorm(d)

    def forward(self, idx):
        B, T = idx.shape
        x = self.drop(self.tok(idx) + self.pos(torch.arange(T, device=idx.device))[None])
        for b in self.blocks:
            x = b(x)
        x = self.ln(x)
        return x @ self.tok.weight.T

    def forward_cached(self, idx, caches=None):
        B, T = idx.shape
        off = caches[0][0].shape[2] if caches is not None else 0
        x = self.tok(idx) + self.pos(torch.arange(off, off + T, device=idx.device))[None]
        new = []
        for i, b in enumerate(self.blocks):
            x, c = b.forward_cached(x, None if caches is None else caches[i])
            new.append(c)
        x = self.ln(x)
        return x @ self.tok.weight.T, new


@torch.no_grad()
def generate_batch(model, vocab, stoi, prompts, n, T=1.0, batch=16):
    """Batched sampling with a KV cache. Each step costs one token per sequence."""
    model.eval()
    ctx = model.ctx
    out, caches, last = [], None, None
    seqs = [[stoi.get(c, 0) for c in p][-min(len(p), ctx // 2):] for p in prompts[:batch]]
    idx = torch.tensor(seqs)
    logits, caches = model.forward_cached(idx, None)
    last = logits[:, -1]
    out = [[] for _ in seqs]
    recent = idx
    for _ in range(n):
        nxt = torch.multinomial(torch.softmax(last / T, -1), 1)
        for i in range(len(seqs)):
            out[i].append(vocab[int(nxt[i, 0])])
        recent = torch.cat([recent, nxt], 1)[:, -(ctx // 2):]
        if caches[0][0].shape[2] + 1 >= ctx:
            logits, caches = model.forward_cached(recent, None)
            last = logits[:, -1]
        else:
            logits, caches = model.forward_cached(nxt, caches)
            last = logits[:, 0]
    model.train()
    return ["".join(o) for o in out]


def build(cfg, vocab):
    m = LM(vocab, cfg["d"], cfg["layers"], cfg["heads"], cfg["ctx"], cfg.get("drop", 0.0))
    m.apply(lambda mod: setattr(mod, "weight", nn.Parameter(torch.normal(0, 0.02, mod.weight.shape)))
            if isinstance(mod, nn.Embedding) else None)
    for mod in m.modules():
        if isinstance(mod, nn.Linear):
            nn.init.normal_(mod.weight, 0, 0.02)
            nn.init.zeros_(mod.bias)
    return m


# ----------------------------------------------------------------------- training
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
    starts = range(0, len(val) - ctx - 1, ctx)
    cur = []
    for s in starts:
        cur.append(s)
        if len(cur) == batch:
            xb = torch.from_numpy(np.stack([val[s:s + ctx] for s in cur]).astype(np.int64))
            yb = torch.from_numpy(np.stack([val[s + 1:s + 1 + ctx] for s in cur]).astype(np.int64))
            total += F.cross_entropy(model(xb).reshape(-1, model.tok.num_embeddings),
                                     yb.reshape(-1), reduction="sum").item()
            ntok += yb.numel()
            cur = []
    if cur:
        xb = torch.from_numpy(np.stack([val[s:s + ctx] for s in cur]).astype(np.int64))
        yb = torch.from_numpy(np.stack([val[s + 1:s + 1 + ctx] for s in cur]).astype(np.int64))
        total += F.cross_entropy(model(xb).reshape(-1, model.tok.num_embeddings),
                                 yb.reshape(-1), reduction="sum").item()
        ntok += yb.numel()
    model.train()
    return total / ntok / math.log(2)


@torch.no_grad()
def sample_text(model, itos, stoi, prompt, n=160, T=0.7):
    model.eval()
    ids = [stoi.get(c, 0) for c in prompt][-model.ctx:] or [0]
    idx = torch.tensor([ids])
    out = [itos[i] for i in ids]
    for _ in range(n):
        logits = model(idx[:, -model.ctx:])[0, -1] / T
        p = torch.softmax(logits, -1)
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
    if a.teacher:  # student and teacher must share one character mapping
        tk = torch.load(a.teacher, map_location="cpu", weights_only=False)
        vocab = tk["vocab"]
    stoi = {c: i for i, c in enumerate(vocab)}
    itos = vocab
    train = load_ids(a.train_file, stoi)
    val = load_ids(f"{DATA}/val.txt", stoi)
    if a.mode == "curr":
        train = load_ids(a.stream, stoi)
    synth = None
    if a.mode == "synth":
        synth = load_ids(a.synth_file, stoi)
    cache_t = None
    if a.cache:
        cache_t = np.load(a.cache, mmap_mode="r")
    cfg = {"d": a.d, "layers": a.layers, "heads": a.heads, "ctx": a.ctx, "drop": a.drop}
    model = build(cfg, len(vocab))
    if a.init:
        init = torch.load(a.init, map_location="cpu", weights_only=False)
        model.load_state_dict(init["model"])
        print(f"init from {a.init}", flush=True)
    npar = sum(p.numel() for p in model.parameters())
    print(f"model params={npar}", flush=True)
    teacher = None
    if tk is not None:
        teacher = LM(len(vocab), tk["cfg"]["d"], tk["cfg"]["layers"],
                     tk["cfg"]["heads"], tk["cfg"]["ctx"], tk["cfg"].get("drop", 0.0))
        teacher.load_state_dict(tk["model"])
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        print(f"teacher params={sum(p.numel() for p in teacher.parameters())}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.01)
    os.makedirs(a.outdir, exist_ok=True)
    tag = a.name
    csvp = f"{a.outdir}/{tag}.csv"
    with open(csvp, "w") as f:
        f.write("step,elapsed_s,loss,lr,tokens_seen,bpc_val,phase\n")
    budget = a.minutes * 60
    marks = [60, 180, 600, 1800]
    done_marks = set()
    t0 = time.time()
    step, toks, loss_acc, loss_n = 0, 0, 0.0, 0
    vocab_words = set(w for w in open(f"{DATA}/train.txt").read().replace("\n", " ").split()
                      if w.isalpha() and len(w) > 1)
    best = None
    while True:
        el = time.time() - t0
        if el >= budget:
            break
        p = el / budget
        warm = min(1.0, el / (0.03 * budget + 1e-9))
        lr = a.lr * warm * 0.5 * (1 + math.cos(math.pi * p))
        for g in opt.param_groups:
            g["lr"] = max(lr, 1e-5)
        # data
        if a.mode == "synth" and rng.random() > a.synth_mix:
            xb, yb, _ = sample(synth, a.ctx, a.batch, rng)
            phase = "synth"
        else:
            lo, hi = 0, None
            if a.mode == "curr":
                span = max(a.ctx * 8, int(0.15 * len(train)))
                lo = int(p * (len(train) - span - a.ctx - 1))
                hi = lo + span
            if cache_t is not None:
                hi = min(hi if hi is not None else len(train) - a.ctx - 1,
                         len(cache_t) - a.ctx - 1)
            xb, yb, ix = sample(train, a.ctx, a.batch, rng, lo, hi)
            phase = "real"
        logits = model(xb)
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), yb.reshape(-1))
        loss = ce
        if cache_t is not None:
            rows = ix[:, None] + np.arange(a.ctx)[None, :]
            tl = torch.from_numpy(np.asarray(cache_t[rows], dtype=np.float32))
            Tt = a.temp
            kl = F.kl_div(F.log_softmax(logits / Tt, -1),
                          F.log_softmax(tl / Tt, -1), log_target=True,
                          reduction="sum") / logits.shape[0] / logits.shape[1] * (Tt * Tt)
            loss = kl + a.kd_alpha * ce
            phase = f"kdc_T{a.temp}"
        elif teacher is not None:
            with torch.no_grad():
                tl = teacher(xb)
            Tt = a.temp
            kl = F.kl_div(F.log_softmax(logits / Tt, -1),
                          F.log_softmax(tl / Tt, -1), log_target=True,
                          reduction="sum") / logits.shape[0] / logits.shape[1] * (Tt * Tt)
            loss = kl + a.kd_alpha * ce
            if a.mode == "kd":
                phase = f"kd_T{a.temp}"
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        toks += yb.numel()
        loss_acc += float(loss)
        loss_n += 1
        el = time.time() - t0
        if step % 20 == 0:
            with open(csvp, "a") as f:
                f.write(f"{step},{el:.1f},{loss_acc / loss_n:.4f},{lr:.5f},{toks},,{phase}\n")
            loss_acc, loss_n = 0.0, 0
        for m in marks:
            if el >= m and m not in done_marks:
                done_marks.add(m)
                bpc = evaluate(model, val, a.ctx)
                with open(csvp, "a") as f:
                    f.write(f"{step},{el:.1f},,,{toks},{bpc:.4f},eval@{m}\n")
                print(f"eval at {el:.0f}s step={step} bpc={bpc:.4f}", flush=True)
                torch.save({"model": model.state_dict(), "cfg": cfg, "vocab": vocab},
                           f"{a.outdir}/{tag}.pt")
    bpc = evaluate(model, val, a.ctx)
    el = time.time() - t0
    res = {"name": tag, "params": npar, "mode": a.mode, "seed": a.seed, "cfg": cfg,
           "budget_min": a.minutes, "elapsed_s": round(el, 1), "steps": step,
           "tokens_seen": toks, "chars_per_s": round(toks / el, 1),
           "bpc_final": round(bpc, 4), "temp": a.temp, "kd_alpha": a.kd_alpha,
           "synth_mix_real": a.synth_mix if a.mode == "synth" else None,
           "stream": a.stream, "synth_file": a.synth_file}
    for m in [60, 180, 600]:
        if m in done_marks:
            row = [l for l in open(csvp) if f"eval@{m}" in l]
            if row:
                res[f"bpc_at_{m}s"] = float(row[-1].split(",")[5])
    smp = [sample_text(model, itos, stoi, "\n", n=160, T=0.7) for _ in range(3)]
    res["word_realness"] = round(float(np.mean([word_realness(s, vocab_words) for s in smp])), 3)
    res["samples"] = smp
    json.dump(res, open(f"{a.outdir}/{tag}.json", "w"), indent=1)
    torch.save({"model": model.state_dict(), "cfg": cfg, "vocab": vocab}, f"{a.outdir}/{tag}.pt")
    print(json.dumps({k: v for k, v in res.items() if k != "samples"}, indent=1), flush=True)


def cmd_bench(a):
    torch.set_num_threads(a.threads)
    vocab = json.load(open(f"{DATA}/vocab.json"))
    stoi = {c: i for i, c in enumerate(vocab)}
    train = load_ids(f"{DATA}/train.txt", stoi)
    rng = np.random.default_rng(0)
    cfg = {"d": a.d, "layers": a.layers, "heads": a.heads, "ctx": a.ctx, "drop": a.drop}
    m = build(cfg, len(vocab))
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    xb, yb, _ = sample(train, a.ctx, a.batch, rng)
    t0 = time.time()
    for _ in range(5):
        loss = F.cross_entropy(m(xb).reshape(-1, len(vocab)), yb.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    dt = time.time() - t0
    print(json.dumps({"params": sum(p.numel() for p in m.parameters()), "threads": a.threads,
                      "tokens_per_step": xb.numel(), "sec_per_step": round(dt / 5, 3),
                      "chars_per_s": round(xb.numel() * 5 / dt, 1)}))


def cmd_generate(a):
    torch.set_num_threads(a.threads)
    ck = torch.load(a.teacher, map_location="cpu", weights_only=False)
    vocab = ck["vocab"]
    c = ck["cfg"]
    stoi = {ch: i for i, ch in enumerate(vocab)}
    m = LM(len(vocab), c["d"], c["layers"], c["heads"], c["ctx"], c.get("drop", 0.0))
    m.load_state_dict(ck["model"])
    m.eval()
    train = open(f"{DATA}/train.txt").read()
    rng = random.Random(a.seed)
    pieces = []
    t0 = time.time()
    while sum(len(p) for p in pieces) < a.chars:
        prompts = [train[rng.randrange(0, len(train) - 200):][:96] for _ in range(a.batch)]
        pieces.extend(generate_batch(m, vocab, stoi, prompts, n=500, T=a.temp, batch=a.batch))
    txt = "\n".join(pieces)[:a.chars]
    open(a.out, "w").write(txt)
    print(f"wrote {a.out} chars={len(txt)} temp={a.temp} "
          f"chars_per_s={(a.chars / (time.time() - t0)):.1f}")


def cmd_orders(a):
    torch.set_num_threads(a.threads)
    ck = torch.load(a.teacher, map_location="cpu", weights_only=False)
    vocab = ck["vocab"]
    stoi = {c: i for i, c in enumerate(vocab)}
    c = ck["cfg"]
    m = LM(len(vocab), c["d"], c["layers"], c["heads"], c["ctx"], c.get("drop", 0.0))
    m.load_state_dict(ck["model"])
    m.eval()
    txt = open(f"{DATA}/train.txt").read()
    sents = [s.strip() for s in txt.split("\n")]
    sents = [s for s in sents if 40 <= len(s) <= 300]
    rng = np.random.default_rng(0)
    rng.shuffle(sents)
    sents = sents[:12000]
    ctx = min(c["ctx"], 96)
    losses = []
    with torch.no_grad():
        for i in range(0, len(sents), 32):
            chunk = sents[i:i + 32]
            arr = np.zeros((len(chunk), ctx), dtype=np.int64)
            for j, s in enumerate(chunk):
                ids = [stoi.get(ch, 0) for ch in s[-(ctx + 1):]]
                if len(ids) < ctx + 1:
                    ids = [stoi["\n"]] * (ctx + 1 - len(ids)) + ids
                arr[j] = ids[:-1]
                arr[j, -1] = ids[-1]
            xb = torch.from_numpy(arr)
            logits = m(xb[:, :-1])
            tgt = xb[:, 1:]
            l = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1),
                                reduction="none").view(len(chunk), ctx - 1).mean(1)
            losses.extend(l.tolist())
    order = np.argsort(losses)
    easy = [sents[i] for i in order]
    open(f"{DATA}/stream_easy.txt", "w").write("\n".join(easy) + "\n")
    rnd = list(sents)
    random.Random(0).shuffle(rnd)
    open(f"{DATA}/stream_random.txt", "w").write("\n".join(rnd) + "\n")
    print(json.dumps({"sentences": len(sents), "mean_loss_easy": float(np.mean([losses[i] for i in order[:100]])),
                      "mean_loss_hard": float(np.mean([losses[i] for i in order[-100:]]))}))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep")
    p = sub.add_parser("bench")
    p.add_argument("--d", type=int, default=64)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--ctx", type=int, default=64)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--threads", type=int, default=1)
    p = sub.add_parser("train")
    p.add_argument("--name", required=True)
    p.add_argument("--outdir", default="results/recherche/distillation")
    p.add_argument("--mode", default="ce", choices=["ce", "kd", "kdc", "synth", "curr"])
    p.add_argument("--d", type=int, default=64)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--ctx", type=int, default=64)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--minutes", type=float, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--teacher", default=None)
    p.add_argument("--init", default=None)
    p.add_argument("--temp", type=float, default=1.0)
    p.add_argument("--kd-alpha", dest="kd_alpha", type=float, default=0.0)
    p.add_argument("--cache", default=None)
    p.add_argument("--synth-file", dest="synth_file", default=None)
    p.add_argument("--synth-mix", dest="synth_mix", type=float, default=0.0)
    p.add_argument("--stream", default=None)
    p.add_argument("--drop", type=float, default=0.0)
    p.add_argument("--train-file", dest="train_file", default=f"{DATA}/train.txt")
    p = sub.add_parser("generate")
    p.add_argument("--teacher", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--chars", type=int, default=400000)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--temp", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=1)
    p = sub.add_parser("orders")
    p.add_argument("--teacher", required=True)
    p.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    {"prep": cmd_prep, "bench": cmd_bench, "train": cmd_train,
     "generate": cmd_generate, "orders": cmd_orders}[a.cmd](a)


if __name__ == "__main__":
    main()
