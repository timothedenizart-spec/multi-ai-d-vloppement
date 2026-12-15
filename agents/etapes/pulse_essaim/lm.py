"""Petit modele de langue (BPE 1024, d=48, seq=128, 10 couches, MLP 416).

Architecture et nombre de parametres :
  embeddings jetons 1024x48 = 49 152
  embeddings position 128x48 = 6 144
  10 blocs x 50 000 = 500 000
    (LayerNorm 2x96, QKV 48x144+144, projection 48x48+48,
     MLP 48x416+416 + 416x48+48)
  LayerNorm finale 96
  tete de sortie 48x1024+1024 = 50 176
  TOTAL = 605 568 parametres (reference annoncee : 605 538, ecart +30)
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB = 1024
DIM = 48
N_LAYERS = 10
N_HEADS = 4
MLP_HIDDEN = 416
SEQ = 128

BASE_CONFIG = {
    "vocab": VOCAB, "d": DIM, "n_layers": N_LAYERS, "n_heads": N_HEADS,
    "hidden": MLP_HIDDEN, "seq": SEQ,
}


class Block(nn.Module):
    def __init__(self, d, nh, hidden):
        super().__init__()
        self.nh = nh
        self.dh = d // nh
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, hidden)
        self.fc2 = nn.Linear(hidden, d)

    def forward(self, x, past_kv=None, need_weights=False):
        B, T, D = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(B, T, 3, self.nh, self.dh).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # (B, nh, T, dh)
        if past_kv is not None:
            pk, pv = past_kv
            k = torch.cat([pk, k], dim=2)
            v = torch.cat([pv, v], dim=2)
        L = k.shape[2]
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.dh)
        if T > 1:
            past_len = L - T
            mask = torch.ones(T, L, dtype=torch.bool)
            for i in range(T):
                mask[i, past_len + i + 1:] = False
            scores = scores.masked_fill(~mask, float("-inf"))
        attn = F.softmax(scores, dim=-1)
        w = torch.matmul(attn, v)  # (B, nh, T, dh)
        w = w.transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.proj(w)
        h2 = self.ln2(x)
        x = x + self.fc2(F.gelu(self.fc1(h2)))
        return x, (k, v)


class TinyLM(nn.Module):
    def __init__(self, cfg=None, readout_norm=False):
        super().__init__()
        c = dict(BASE_CONFIG)
        if cfg:
            c.update(cfg)
        self.cfg = c
        self.tok = nn.Embedding(c["vocab"], c["d"])
        self.pos = nn.Embedding(c["seq"], c["d"])
        self.blocks = nn.ModuleList([Block(c["d"], c["n_heads"], c["hidden"])
                                     for _ in range(c["n_layers"])])
        self.ln_f = nn.LayerNorm(c["d"])
        self.head = nn.Linear(c["d"], c["vocab"], bias=True)
        self.readout_norm = readout_norm
        if readout_norm:
            # +96 parametres : 48 gains + 48 biais, normalisation avant la lecture (tete)
            self.readout_ln = nn.LayerNorm(c["d"])
        self.apply(self._init)

    def _init(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, past=None, use_cache=False):
        B, T = idx.shape
        past_len = 0 if past is None else past[0][0].shape[2]
        pos_ids = torch.arange(past_len, past_len + T, device=idx.device).clamp(max=self.cfg["seq"] - 1)
        x = self.tok(idx) + self.pos(pos_ids).unsqueeze(0)
        new_past = []
        for i, blk in enumerate(self.blocks):
            x, kv = blk(x, None if past is None else past[i])
            new_past.append(kv)
        h = self.ln_f(x)
        if self.readout_norm:
            h = self.readout_ln(h)
        logits = self.head(h)
        if not use_cache:
            return logits
        return logits, new_past


def n_params(cfg=None, readout_norm=False):
    m = TinyLM(cfg, readout_norm=readout_norm)
    return sum(p.numel() for p in m.parameters())


def set_threads(n=4):
    torch.set_num_threads(n)


def make_optimizer(model, lr=3e-3):
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.95))


def lr_at(step, total_steps, base_lr=3e-3, warmup=100):
    if step < warmup:
        return base_lr * (step + 1) / warmup
    t = (step - warmup) / max(1, total_steps - warmup)
    t = min(max(t, 0.0), 1.0)
    return base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * t)))


def get_batch(ids, rng, batch, seq=SEQ):
    n = len(ids)
    starts = rng.integers(0, n - seq - 1, size=batch)
    # decalages pour couvrir le corpus sans tout copier
    idx = starts[:, None] + np.arange(seq + 1)[None, :]
    arr = ids[idx].astype(np.int64)
    t = torch.from_numpy(arr)
    return t[:, :-1], t[:, 1:]


def train_steps(model, opt, ids, start_step, n_steps, total_steps, seed=77,
                batch=16, base_lr=3e-3, log_every=0):
    """Effectue n_steps mises a jour reelles ; renvoie les metriques."""
    rng = np.random.default_rng(seed + start_step * 1000003)
    losses = []
    t0 = None
    import time as _time
    t0 = _time.time()
    for k in range(n_steps):
        step = start_step + k
        lr = lr_at(step, total_steps, base_lr)
        for g in opt.param_groups:
            g["lr"] = lr
        x, y = get_batch(ids, rng, batch)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.item()))
        if log_every and (k + 1) % log_every == 0:
            print(f"  step {step+1} loss {np.mean(losses[-log_every:]):.4f} lr {lr:.2e}", flush=True)
    compute = _time.time() - t0
    n_tok = n_steps * batch * (SEQ - 1)
    # bpc approximatif sur les tokens d'entrainement : nats/token / ln(2) / (chars par token)
    return {
        "steps": n_steps, "loss_first": float(losses[0]), "loss_last": float(np.mean(losses[-min(20, len(losses)):])),
        "loss_mean": float(np.mean(losses)), "compute_s": compute,
        "s_per_step": compute / max(1, n_steps), "tokens_per_s": n_tok / max(1e-9, compute),
    }


@torch.no_grad()
def eval_bpc(model, ids, tok_chars, batch=32, seq=SEQ, max_tokens=None):
    """BPC = somme des -log2 p(jeton cible) / nombre de caracteres des jetons cibles."""
    model.eval()
    n = len(ids) - 1
    if max_tokens is not None:
        n = min(n, max_tokens)
    starts = list(range(0, n, seq))
    total_nats = 0.0
    total_chars = 0
    total_tokens = 0
    for s in range(0, len(starts), batch):
        xs = []
        ys = []
        for st in starts[s:s + batch]:
            st = min(st, len(ids) - seq - 1) if st + seq + 1 <= len(ids) else st
            seg = ids[st:st + seq + 1]
            if len(seg) < 10:
                continue
            xs.append(seg[:-1])
            ys.append(seg[1:])
        # longueurs variables en fin de split : on complete par repetition du dernier jeton
        L = max(len(a) for a in xs)
        x = np.zeros((len(xs), L), dtype=np.int64)
        y = np.zeros((len(xs), L), dtype=np.int64)
        mask = np.zeros((len(xs), L), dtype=np.float32)
        for i, (a, b) in enumerate(zip(xs, ys)):
            x[i, :len(a)] = a
            y[i, :len(b)] = b
            mask[i, :len(b)] = 1.0
        xt = torch.from_numpy(x)
        yt = torch.from_numpy(y)
        logits = model(xt)
        logp = F.log_softmax(logits, dim=-1)
        nll = -logp.gather(-1, yt.unsqueeze(-1)).squeeze(-1).numpy()
        m = mask.astype(bool)
        total_nats += float(nll[m].sum())
        yv = yt.numpy()
        ch = tok_chars[yv.astype(np.int64)]
        total_chars += int(ch[m].sum())
        total_tokens += int(m.sum())
    model.train()
    return {
        "nats": total_nats, "bits": total_nats / math.log(2),
        "chars": total_chars, "tokens": total_tokens,
        "bpc": (total_nats / math.log(2)) / max(1, total_chars),
        "bits_per_token": (total_nats / math.log(2)) / max(1, total_tokens),
    }


@torch.no_grad()
def generate_block(model, prompt_or_ids, rng, n_new, temperature=0.8, top_k=40, kv=None):
    """Genere n_new jetons ; renvoie (ids_complets, kv_cache, text_ids_generes)."""
    model.eval()
    generated = list(prompt_or_ids)
    if kv is None:
        x = torch.tensor([generated], dtype=torch.long)
        logits, kv = model(x, past=None, use_cache=True)
        last = logits[:, -1, :]
    else:
        last = None
    for _ in range(n_new):
        if last is not None:
            logits_step = last
        else:
            x = torch.tensor([[generated[-1]]], dtype=torch.long)
            logits_step, kv = model(x, past=kv, use_cache=True)
            logits_step = logits_step[:, -1, :]
        logits_step = logits_step[0] / max(1e-6, temperature)
        if top_k and top_k < logits_step.shape[-1]:
            v, _ = torch.topk(logits_step, top_k)
            logits_step = torch.where(logits_step < v[-1], torch.full_like(logits_step, float("-inf")), logits_step)
        probs = F.softmax(logits_step, dim=-1)
        nxt = int(torch.multinomial(probs, 1, generator=rng).item())
        generated.append(nxt)
        last = None
    model.train()
    return generated, kv
