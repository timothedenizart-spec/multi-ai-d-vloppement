#!/usr/bin/env python3
"""Shared bench code for the optimisation/speed campaign (CPU only).

Everything is measured on the validation split; a run is stopped by wall clock
so every comparison is at equal compute budget.
"""
import csv, json, math, os, time
import numpy as np
import torch
import torch.nn as nn

LOG2 = math.log(2.0)
VOCAB = 256


# ---------------------------------------------------------------- data
class BatchSource:
    """Random contiguous windows from an in-memory byte corpus (zero I/O)."""

    def __init__(self, path, batch, seq, seed=0):
        self.data = torch.from_numpy(np.fromfile(path, dtype=np.uint8).astype(np.int64))
        self.batch, self.seq = batch, seq
        self.max_start = len(self.data) - seq - 1
        self.g = torch.Generator().manual_seed(seed)

    def next(self):
        s = torch.randint(0, self.max_start, (self.batch,), generator=self.g)
        idx = s[:, None] + torch.arange(self.seq + 1)[None, :]
        w = self.data[idx]
        return w[:, :-1], w[:, 1:]


# ---------------------------------------------------------------- model
class ByteGRU(nn.Module):
    """Byte in, byte out, one GRU layer, ~103k params at (32,128)."""

    def __init__(self, emb=32, hid=128, vocab=VOCAB):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb)
        self.gru = nn.GRU(emb, hid, batch_first=True)
        self.head = nn.Linear(hid, vocab)
        nn.init.normal_(self.emb.weight, std=0.05)

    def forward(self, x):
        return self.head(self.gru(self.emb(x))[0])


def n_params(emb=32, hid=128):
    return sum(p.numel() for p in ByteGRU(emb, hid).parameters())


# ---------------------------------------------------------------- EMA
class EMA:
    def __init__(self, model, decay):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def reset(self, model):
        for k, v in model.state_dict().items():
            self.shadow[k].copy_(v)

    @torch.no_grad()
    def update(self, model):
        d = self.decay
        for k, v in model.state_dict().items():
            s = self.shadow[k]
            if v.dtype.is_floating_point:
                s.mul_(d).add_(v.detach(), alpha=1 - d)
            else:
                s.copy_(v)


# ---------------------------------------------------------------- optimizers
def zeropower_via_newtonschulz5(G, steps=5):
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.float() / (G.float().norm() + 1e-7)
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X


class Muon(torch.optim.Optimizer):
    """Muon approximation: momentum + orthogonalised update on 2-D hidden weights.

    The NS update is rescaled to RMS = 1 so the learning-rate grid is directly
    comparable with AdamW's.
    """

    def __init__(self, params, lr=1e-2, beta=0.9, ns_steps=5):
        super().__init__(params, dict(lr=lr, beta=beta, ns_steps=ns_steps))

    @torch.no_grad()
    def step(self):
        for grp in self.param_groups:
            for p in grp["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if "buf" not in st:
                    st["buf"] = torch.zeros_like(p)
                buf = st["buf"]
                buf.mul_(grp["beta"]).add_(p.grad, alpha=1 - grp["beta"])
                if p.ndim == 2 and min(p.shape) > 1:
                    u = zeropower_via_newtonschulz5(buf, grp["ns_steps"])
                    u = u * math.sqrt(max(p.shape))
                else:
                    u = buf
                p.add_(u, alpha=-grp["lr"])


class Lion(torch.optim.Optimizer):
    def __init__(self, params, lr=3e-4, betas=(0.9, 0.99), wd=0.0):
        super().__init__(params, dict(lr=lr, betas=betas, wd=wd))

    @torch.no_grad()
    def step(self):
        for grp in self.param_groups:
            b1, b2 = grp["betas"]
            for p in grp["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if "m" not in st:
                    st["m"] = torch.zeros_like(p)
                m = st["m"]
                upd = (b1 * m + (1 - b1) * p.grad).sign_()
                p.add_(upd, alpha=-grp["lr"])
                if grp["wd"]:
                    p.add_(p, alpha=-grp["lr"] * grp["wd"])
                m.mul_(b2).add_(p.grad, alpha=1 - b2)


def build_optimizer(name, model, lr, wd=0.01, clip=1.0, wid=1.0):
    """Returns (optimizer, grad_clip_value_or_None).

    wid < 1 scales the LR of the GRU hidden matrices only (muP-style width
    scaling); embeddings and readout keep the base LR.
    For muon: 1-D/embedding/head tensors go to AdamW, GRU matrices to Muon.
    """
    hidden, other = [], []
    for n, p in model.named_parameters():
        (hidden if (p.ndim == 2 and "emb" not in n) else other).append(p)
    if name == "adamw":
        if wid == 1.0:
            return torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95),
                                     weight_decay=wd), clip
        opt = torch.optim.AdamW([{"params": hidden, "lr_rel": wid},
                                 {"params": other, "lr_rel": 1.0}],
                                lr=lr, betas=(0.9, 0.95), weight_decay=wd)
        return opt, clip
    if name == "lion":
        return Lion(model.parameters(), lr=lr, wd=wd), clip
    if name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, nesterov=True), clip
    if name == "muon":
        o1 = Muon(hidden, lr=lr)
        o2 = torch.optim.AdamW(other, lr=lr, betas=(0.9, 0.95), weight_decay=wd)
        return (o1, o2), clip
    raise ValueError(name)


def set_lr(opt, lr):
    opts = opt if isinstance(opt, tuple) else (opt,)
    for o in opts:
        for grp in o.param_groups:
            grp["lr"] = lr


def set_lr_scaled(opt, lr, scales):
    opts = opt if isinstance(opt, tuple) else (opt,)
    for o in opts:
        for grp in o.param_groups:
            grp["lr"] = lr * grp.get("lr_rel", 1.0)


def lr_at(kind, base, frac, warm=0.02, floor=0.1):
    """kind: const | cosine | warmcos"""
    if kind == "const":
        return base
    if kind == "cosine":
        return base * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
    if kind == "warmcos":
        if frac < warm:
            return base * (0.05 + 0.95 * frac / warm)
        f = (frac - warm) / (1 - warm)
        return base * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(f, 1.0))))
    raise ValueError(kind)


def muon_lr_scale(base_lr, hid_ref, hid, mode):
    """muP-style width scaling for the hidden matrices."""
    if mode == "sp":
        return base_lr
    if mode == "mup":
        return base_lr * (hid_ref / hid)
    raise ValueError(mode)


# ---------------------------------------------------------------- run
@torch.no_grad()
def evaluate(model, val, n_batches=12, eval_batch=64, seq=128):
    tot, n = 0.0, 0
    g = torch.Generator().manual_seed(999)
    lossf = nn.CrossEntropyLoss(reduction="sum")
    for _ in range(n_batches):
        s = torch.randint(0, len(val) - seq - 1, (eval_batch,), generator=g)
        idx = s[:, None] + torch.arange(seq + 1)[None, :]
        w = val[idx]
        x, y = w[:, :-1], w[:, 1:]
        out = model(x)
        tot += lossf(out.reshape(-1, VOCAB), y.reshape(-1)).item()
        n += y.numel()
    return tot / n / LOG2


def run(cfg, outdir):
    """cfg keys: name, opt, lr, sched, emb, hid, batch, seq, seconds, bf16,
    compile, threads, ema_decay, wd, clip, muon_scale, hid_ref, seed, eval_at,
    log_every, max_steps"""
    torch.set_num_threads(cfg.get("threads", 1))
    torch.manual_seed(cfg.get("seed", 0))
    d = os.path.join(outdir, cfg["name"])
    os.makedirs(d, exist_ok=True)

    model = ByteGRU(cfg.get("emb", 32), cfg.get("hid", 128))
    wid = 1.0
    if cfg.get("muon_scale") == "mup":
        wid = cfg.get("hid_ref", 128) / cfg.get("hid", 128)
    opt, clip = build_optimizer(cfg["opt"], model, cfg["lr"], wd=cfg.get("wd", 0.01),
                                clip=cfg.get("clip", 1.0), wid=wid)
    scales = [1.0] * (2 if isinstance(opt, tuple) else 1)
    if wid != 1.0 and isinstance(opt, tuple):
        for grp in opt[0].param_groups:
            grp["lr_rel"] = wid
    fwd = torch.compile(model) if cfg.get("compile") else model
    ema = EMA(model, cfg.get("ema_decay", 0.998)) if cfg.get("ema", True) else None
    src = BatchSource(cfg.get("data_path", "data/train.bin"), cfg["batch"], cfg["seq"],
                      seed=cfg.get("seed", 0) + 7)
    val = torch.from_numpy(np.fromfile(cfg.get("val_path", "data/val.bin"),
                                       dtype=np.uint8).astype(np.int64))
    lossf = nn.CrossEntropyLoss()

    step_csv = open(os.path.join(d, "step.csv"), "w", newline="")
    sw = csv.writer(step_csv)
    sw.writerow(["t_s", "step", "chars", "train_loss", "lr", "grad_norm"])
    ev_csv = open(os.path.join(d, "eval.csv"), "w", newline="")
    ew = csv.writer(ev_csv)
    ew.writerow(["t_s", "step", "chars", "bpc", "bpc_ema", "eval_s"])

    eval_at = list(cfg.get("eval_at", [60, 180, 600]))
    seconds = cfg.get("seconds", 600)
    max_steps = cfg.get("max_steps", 10**9)
    log_every = cfg.get("log_every", 25)
    cpu0 = time.process_time()
    t0 = time.perf_counter()
    step, chars, last = 0, 0, 0.0
    ema_on = cfg.get("ema_start", 0.0) <= 0.0
    evals = []
    while step < max_steps:
        elapsed = time.perf_counter() - t0
        if elapsed >= seconds:
            break
        frac = elapsed / seconds
        eff = lr_at(cfg.get("sched", "const"), cfg["lr"], frac)
        set_lr_scaled(opt, eff, scales)
        x, y = src.next()
        if cfg.get("bf16"):
            with torch.autocast("cpu", dtype=torch.bfloat16):
                loss = lossf(fwd(x).reshape(-1, VOCAB), y.reshape(-1))
        else:
            loss = lossf(fwd(x).reshape(-1, VOCAB), y.reshape(-1))
        opt0 = opt[0] if isinstance(opt, tuple) else opt
        opt0.zero_grad(set_to_none=True)
        loss.backward()
        gn = None
        if clip:
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), clip).item()
        step += 1
        chars += cfg["batch"] * cfg["seq"]
        for o in (opt if isinstance(opt, tuple) else (opt,)):
            o.step()
        if ema:
            prog = (step / max_steps) if max_steps < 10**9 else (elapsed / seconds)
            if prog >= cfg.get("ema_start", 0.0):
                if not ema_on:
                    ema.reset(model)
                    ema_on = True
                ema.update(model)
        last = loss.item()
        if step % log_every == 0:
            sw.writerow([f"{time.perf_counter()-t0:.2f}", step, chars, f"{last:.5f}",
                         f"{opt0.param_groups[0]['lr']:.6g}", gn])
            step_csv.flush()
        while eval_at and time.perf_counter() - t0 >= eval_at[0]:
            ts = eval_at.pop(0)
            te = time.perf_counter()
            b1 = evaluate(model, val)
            b2 = None
            if ema and ema_on:
                bak = {k: v.detach().clone() for k, v in model.state_dict().items()}
                model.load_state_dict(ema.shadow, strict=True)
                b2 = evaluate(model, val)
                model.load_state_dict(bak, strict=True)
            de = time.perf_counter() - te
            ew.writerow([f"{ts:.0f}", step, chars, f"{b1:.4f}",
                         "" if b2 is None else f"{b2:.4f}", f"{de:.2f}"])
            ev_csv.flush()
            evals.append({"t_s": ts, "step": step, "bpc": b1, "bpc_ema": b2})
    b1 = evaluate(model, val)
    b2 = None
    if ema and ema_on:
        model.load_state_dict(ema.shadow, strict=True)
        b2 = evaluate(model, val)
    ew.writerow([f"{time.perf_counter()-t0:.0f}", step, chars, f"{b1:.4f}",
                 "" if b2 is None else f"{b2:.4f}", "0"])
    wall = time.perf_counter() - t0
    step_csv.close(); ev_csv.close()
    out = dict(cfg, params=n_params(cfg.get("emb", 32), cfg.get("hid", 128)),
               steps=step, chars=chars, wall_s=round(wall, 2), bpc_end=b1, bpc_ema_end=b2,
               chars_per_s=round(chars / wall, 1),
               bpc_curve=evals,
               cpu_s=round(time.process_time() - cpu0, 1))
    with open(os.path.join(d, "summary.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: out[k] for k in ("name", "opt", "lr", "sched", "batch", "seq",
                                          "hid", "steps", "chars_per_s", "bpc_end",
                                          "bpc_ema_end", "wall_s", "cpu_s")}), flush=True)
    return out
