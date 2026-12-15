"""R4 distillation brick — shared model, data, training, evaluation and export code.

The training loop reproduces `results/recherche/distillation-tour3/code/lab3.py`
(tour 2/3 code) exactly, so that staged/paquet execution and the historical
direct execution give bit-identical weights.
"""
import hashlib
import json
import math
import os
import random
import struct

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

STRIDE = 64
WIN_BATCH = 8

TEACHER_CFG = {"d": 224, "layers": 4, "heads": 4, "ctx": 128}
STUDENT_CFG = {"d": 64, "layers": 2, "heads": 4, "ctx": 64}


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


def load_vocab(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def stoi_from(vocab):
    return {c: i for i, c in enumerate(vocab)}


def load_ids(path, stoi):
    txt = open(path, "r", encoding="utf-8").read()
    unk = stoi.get(" ", 0)
    return np.array([stoi.get(c, unk) for c in txt], dtype=np.int16)


def sample(arr, ctx, batch, rng, lo=0, hi=None):
    hi = len(arr) - ctx - 1 if hi is None else hi
    lo = max(0, min(lo, hi - 1))
    ix = rng.integers(lo, hi, size=batch)
    xb = np.stack([arr[i:i + ctx] for i in ix]).astype(np.int64)
    yb = np.stack([arr[i + 1:i + 1 + ctx] for i in ix]).astype(np.int64)
    return torch.from_numpy(xb), torch.from_numpy(yb), ix


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def _atomic_torch_save(path, obj):
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    with open(tmp, "rb") as f:
        os.fsync(f.fileno())
    os.replace(tmp, path)


def make_opt(model, lr):
    return torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95),
                             weight_decay=0.01)


def init_state(cfg, vocab, seed, lr, total_steps, threads=1):
    """Same initialisation order as lab3.cmd_train."""
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    random.seed(seed)
    rng = np.random.default_rng(seed)
    model = build(cfg, len(vocab))
    opt = make_opt(model, lr)
    return {
        "model": model, "opt": opt, "rng": rng, "step": 0,
        "total_steps": total_steps, "lr": lr, "cfg": dict(cfg),
        "loss_acc": 0.0, "loss_n": 0.0, "tokens_seen": 0,
    }


def state_payload(st):
    return {
        "model_state": st["model"].state_dict(),
        "opt_state": st["opt"].state_dict(),
        "rng_state": st["rng"].bit_generator.state,
        "step": int(st["step"]),
        "total_steps": int(st["total_steps"]),
        "lr": float(st["lr"]),
        "cfg": dict(st["cfg"]),
        "loss_acc": float(st["loss_acc"]),
        "loss_n": float(st["loss_n"]),
        "tokens_seen": int(st["tokens_seen"]),
    }


def save_state(path, st):
    _atomic_torch_save(path, state_payload(st))
    return os.path.getsize(path)


def load_state(path, vocab, threads=1):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    torch.set_num_threads(threads)
    torch.manual_seed(0)
    model = build(ck["cfg"], len(vocab))
    model.load_state_dict(ck["model_state"])
    opt = make_opt(model, ck["lr"])
    opt.load_state_dict(ck["opt_state"])
    rng = np.random.default_rng()
    rng.bit_generator.state = ck["rng_state"]
    return {
        "model": model, "opt": opt, "rng": rng, "step": int(ck["step"]),
        "total_steps": int(ck["total_steps"]), "lr": float(ck["lr"]),
        "cfg": dict(ck["cfg"]), "loss_acc": float(ck["loss_acc"]),
        "loss_n": float(ck["loss_n"]), "tokens_seen": int(ck["tokens_seen"]),
    }


def train_block(st, arr, cache, n_steps, ctx, batch, temp=1.0, lam=1.0):
    """Run n_steps updates; exact copy of the lab3 training step logic."""
    model, opt, rng = st["model"], st["opt"], st["rng"]
    max_steps = st["total_steps"]
    lr_base = st["lr"]
    losses = []
    for _ in range(int(n_steps)):
        step = st["step"]
        p = step / max_steps
        warm = min(1.0, p / 0.03) if p < 0.03 else 1.0
        lr = lr_base * warm * 0.5 * (1 + math.cos(math.pi * p))
        for g in opt.param_groups:
            g["lr"] = max(lr, 1e-5)
        hi = len(cache) - ctx - 1 if cache is not None else None
        xb, yb, ix = sample(arr, ctx, batch, rng, 0, hi)
        logits = model(xb)
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), yb.reshape(-1))
        loss = ce
        if cache is not None:
            rows = ix[:, None] + np.arange(ctx)[None, :]
            tl = torch.from_numpy(np.ascontiguousarray(cache[rows], dtype=np.float32))
            Tt = temp
            kl = F.kl_div(F.log_softmax(logits / Tt, -1),
                          F.log_softmax(tl / Tt, -1),
                          log_target=True, reduction="sum")
            kl = kl / logits.shape[0] / logits.shape[1] * (Tt * Tt)
            loss = lam * kl + (1 - lam) * ce
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        st["step"] = step
        st["tokens_seen"] += int(yb.numel())
        lv = float(loss.detach())
        st["loss_acc"] += lv
        st["loss_n"] += 1.0
        losses.append(lv)
    return {
        "steps": int(n_steps),
        "step": int(st["step"]),
        "loss_first": losses[0],
        "loss_last": float(np.mean(losses[-min(20, len(losses)):])),
        "loss_mean": float(np.mean(losses)),
        "lr_final": float(opt.param_groups[0]["lr"]),
        "tokens_seen": int(st["tokens_seen"]),
    }


def param_bytes(model):
    return int(sum(p.numel() * p.element_size() for p in model.parameters()))


@torch.no_grad()
def evaluate_direct(model, val, ctx, batch=64):
    """Exact copy of lab3.evaluate (sequential float64 addition order)."""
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


def eval_batches(n_ids, ctx, batch=64):
    starts = list(range(0, n_ids - ctx - 1, ctx))
    return [starts[i:i + batch] for i in range(0, len(starts), batch)]


@torch.no_grad()
def eval_batch_values(model, val, ctx, batch_starts):
    xb = torch.from_numpy(np.stack([val[s:s + ctx] for s in batch_starts]).astype(np.int64))
    yb = torch.from_numpy(np.stack([val[s + 1:s + 1 + ctx] for s in batch_starts]).astype(np.int64))
    a = F.cross_entropy(model(xb).reshape(-1, model.tok.num_embeddings),
                        yb.reshape(-1), reduction="sum").item()
    return float(a), int(yb.numel())


def bpc_from_totals(total_a, total_n):
    return total_a / total_n / math.log(2)


def pack_eval_record(a, b):
    return struct.pack("<dQ", float(a), int(b))


def unpack_eval_chunk(chunk, total_a, total_n):
    for a, b in struct.iter_unpack("<dQ", chunk):
        total_a += a
        total_n += int(b)
    return total_a, total_n


# ---------------- teacher cache (aligned with turn-1/3 make_cache) ----------------
def pad_train_ids(arr, stride=STRIDE, newline_id=None):
    return np.concatenate([np.full(stride, newline_id, dtype=np.int16), arr])


def cache_group_bytes(model, arr_p, group_idx, stride=STRIDE, win_batch=WIN_BATCH,
                      vocab_size=None, rows=None):
    """Raw fp16 bytes for one group of win_batch windows (each produces stride rows)."""
    V = vocab_size if vocab_size is not None else model.tok.num_embeddings
    N = rows if rows is not None else len(arr_p) - stride
    starts = [(group_idx * win_batch + j) * stride for j in range(win_batch)]
    xb = torch.stack([torch.from_numpy(arr_p[s:s + 2 * stride].astype(np.int64))
                      for s in starts])
    with torch.no_grad():
        logits = model(xb)[:, stride:].float()
    out = bytearray()
    for j, s in enumerate(starts):
        e = min(s + stride, N)
        if e > s:
            out += logits[j, :e - s].numpy().astype(np.float16).tobytes()
    return bytes(out)


def cache_compute_units(model, arr_p, units, stride=STRIDE, win_batch=WIN_BATCH,
                        vocab_size=None, rows=None):
    out = bytearray()
    for g in units:
        out += cache_group_bytes(model, arr_p, int(g), stride, win_batch,
                                 vocab_size=vocab_size, rows=rows)
    return bytes(out)


def cache_group_nbytes(vocab_size, stride=STRIDE, win_batch=WIN_BATCH):
    return int(stride * win_batch * vocab_size * 2)


def write_cache_from_chunks(chunk_paths, out_path, rows, vocab_size):
    """Write a standard .npy fp16 memmap (rows x vocab_size) from raw chunk files."""
    mm = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float16,
                                   shape=(rows, vocab_size))
    pos = 0
    for p in chunk_paths:
        data = np.fromfile(p, dtype=np.float16)
        r = data.size // vocab_size
        if r:
            mm[pos:pos + r] = data.reshape(r, vocab_size)
            pos += r
    if pos != rows:
        raise RuntimeError(f"cache rows mismatch: got {pos}, expected {rows}")
    mm.flush()
    del mm
    return os.path.getsize(out_path)


# ---------------- export (weights binary + index) ----------------
def tensor_raw_bytes(t):
    return t.detach().cpu().contiguous().numpy().tobytes()


def export_direct(state_dict, out_bin, out_index):
    names = list(state_dict.keys())
    offset = 0
    entries = []
    with open(out_bin, "wb") as f:
        for n in names:
            b = tensor_raw_bytes(state_dict[n])
            f.write(b)
            entries.append({
                "name": n,
                "shape": list(state_dict[n].shape),
                "dtype": str(state_dict[n].detach().cpu().numpy().dtype),
                "offset": offset,
                "nbytes": len(b),
                "sha256": sha256_bytes(b),
            })
            offset += len(b)
    index = {"format": "r4-weights-v1", "tensor_count": len(entries),
             "total_bytes": offset, "tensors": entries}
    with open(out_index, "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False, indent=1)
    return {"sha256": sha256_file(out_bin), "bytes": offset,
            "tensor_count": len(entries)}


def build_export_index(state_dict, bin_path):
    names = list(state_dict.keys())
    offset = 0
    entries = []
    for n in names:
        t = state_dict[n]
        b = tensor_raw_bytes(t)
        entries.append({
            "name": n,
            "shape": list(t.shape),
            "dtype": str(t.detach().cpu().numpy().dtype),
            "offset": offset,
            "nbytes": len(b),
            "sha256": sha256_bytes(b),
        })
        offset += len(b)
    index = {"format": "r4-weights-v1", "tensor_count": len(entries),
             "total_bytes": offset, "tensors": entries}
    return index, sha256_file(bin_path), os.path.getsize(bin_path)
