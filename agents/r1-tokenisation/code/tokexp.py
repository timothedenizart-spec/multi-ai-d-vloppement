"""Experience tokenisation / qualite de donnees, francais, CPU seul.

Modele de reference : GRU 1 couche, H=128, embeddings lies a la sortie
(~131 k parametres pour un vocabulaire de 256 octets).

Une commande = un run. Journal CSV par point de controle (1, 3, 10 min CPU).

Exemple:
  python3 tokexp.py --tok bpe1024 --chars 1000000 --seed 0 --steps 6000 \
      --time-cap 620 --out runs/bpe1024_s0.csv
"""
import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
CORPUS = os.path.join(HERE, "corpus")
TRAIN_IDS = [5154, 5250, 5711, 6470, 6497, 796, 798, 797, 14155, 14157, 12065, 11049, 24217, 799, 800, 4791, 4717, 10746, 11131, 11450, 10775, 10687, 11770, 5423, 6994, 6838, 4785, 11035, 4650, 12338, 12367, 1910, 7770, 12666, 3456, 4548, 6558, 14288, 10053, 12726, 5105, 41211, 7263, 11199, 12949, 10385, 10678, 10953, 10289, 10346, 10384, 10682, 10685, 10689, 10697, 10061, 11132, 8186, 8453, 8454, 2419, 5104, 6319, 11766]
VALID_ID = 17489          # Les Miserables I : jamais vu a l'entrainement
N_VALID = 100_000
SEQ = 32
BATCH = 16
D = 128                   # dimension cachee = dimension d'embedding (poids lies)


# ---------------------------------------------------------------- corpus
def book(i):
    return open(os.path.join(CORPUS, f"{i}.txt"), encoding="utf-8").read()


def raw_train_text(n_chars):
    """Concatene les livres dans un ordre fixe ; les petites tailles sont des
    prefixes des grandes (emboitement strict)."""
    out, total = [], 0
    for i in TRAIN_IDS:
        t = book(i)
        out.append(t)
        total += len(t)
        if total >= n_chars:
            break
    s = "\n".join(out)[:n_chars]
    return s


def valid_text():
    return book(VALID_ID)[:N_VALID]


# ---------------------------------------------------------------- nettoyage
PARA = re.compile(r"\n\s*\n")
SENT = re.compile(r"[^.!?\n]+[.!?]+[\s»\"]*|[^.!?\n]+\n")


def dedup_exact(txt):
    seen, keep, n = set(), [], 0
    for p in PARA.split(txt):
        p = p.strip()
        if len(p) < 40:
            continue
        n += 1
        h = hashlib.blake2b(p.encode(), digest_size=16).digest()
        if h in seen:
            continue
        seen.add(h)
        keep.append(p)
    return "\n\n".join(keep), n, len(keep)


def shingles(p, k=5):
    w = re.findall(r"\w+", p.lower())
    return {" ".join(w[i:i + k]) for i in range(max(0, len(w) - k + 1))}


def dedup_near(txt, thr=0.8, perms=64, seed=0):
    paras = [p.strip() for p in PARA.split(txt) if len(p.strip()) >= 40]
    if not paras:
        return txt, 0, 0
    rng = np.random.default_rng(seed)
    M = (2 ** 61 - 1)
    a = rng.integers(1, M, perms)
    b = rng.integers(0, M, perms)
    hashes = np.zeros((len(paras), perms), dtype=np.int64)
    for j, p in enumerate(paras):
        sh = shingles(p)
        if not sh:
            hashes[j] = 0
            continue
        h = np.array([int(hashlib.blake2b(s.encode(), digest_size=7).hexdigest(), 16)
                      for s in sh], dtype=np.int64)
        hashes[j] = ((a[None, :] * h[:, None] + b[None, :]) % M).min(axis=0)
    keep, dropped = [], 0
    for j in range(len(paras)):
        dup = False
        for k in keep[-4000:]:
            if np.mean(hashes[j] == hashes[k]) >= thr:
                dup = True
                break
        if dup:
            dropped += 1
        else:
            keep.append(j)
    return "\n\n".join(paras[j] for j in keep), len(paras), len(keep)


def order_sentences(txt, seed=0):
    """Curriculum : phrases courtes d'abord, par paquets de 1/5 du corpus."""
    sents = [s.strip() for s in SENT.findall(txt) if s.strip()]
    lens = np.array([len(s) for s in sents])
    order = np.argsort(lens, kind="stable")
    n = len(order)
    rng = random.Random(seed)
    parts = []
    for b in range(5):
        idx = order[b * n // 5:(b + 1) * n // 5].tolist()
        rng.shuffle(idx)
        parts.append(" ".join(sents[i] for i in idx))
    out = "\n".join(parts)
    return out[:len(txt)]


# ---------------------------------------------------------------- vocabularies
def get_tokenizer(kind, train_text, chars, seed=0):
    """Retourne (encode: str->np.int64, vocab_size, nom)."""
    cache = os.path.join(HERE, "tok")
    os.makedirs(cache, exist_ok=True)
    if kind == "bytes":
        def enc(t):
            return np.frombuffer(t.encode("utf-8"), dtype=np.uint8).astype(np.int64)
        return enc, 256, "bytes"

    if kind.startswith("bpe"):
        V = int(kind[3:])
        from tokenizers import ByteLevelBPETokenizer
        path = os.path.join(cache, f"bpe{V}_{chars}_{seed}")
        if not os.path.exists(path + "-vocab.json"):
            tk = ByteLevelBPETokenizer()
            tk.train_from_iterator([train_text], vocab_size=V, min_frequency=2,
                                   show_progress=False)
            tk.save(path)
        else:
            tk = ByteLevelBPETokenizer(path + "-vocab.json", path + "-merges.txt")
        Vv = tk.get_vocab_size()
        isz = np.zeros((Vv,), dtype=np.int64)  # placeholder

        def enc(t, tk=tk):
            # encodage par tranches : evite une liste Python de 30 M d'entiers
            out = [np.array(tk.encode(t[i:i + 2_000_000],
                                      add_special_tokens=False).ids, dtype=np.int64)
                   for i in range(0, max(1, len(t)), 2_000_000)]
            return np.concatenate(out)
        return enc, Vv, f"bpe{V}"

    if kind == "word":
        V = 4096
        cnt = {}
        for w in re.findall(r"\w+(?:['’]\w+)?|[^\s\w]", train_text.lower()):
            cnt[w] = cnt.get(w, 0) + 1
        top = sorted(cnt.items(), key=lambda kv: -kv[1])[:V - 1]
        itos = ["<unk>"] + [w for w, _ in top]
        stoi = {w: i for i, w in enumerate(itos)}

        def enc(t):
            out = []
            for i in range(0, max(1, len(t)), 2_000_000):
                chunk = t[i:i + 2_000_000].lower()
                out.append(np.array([stoi.get(w, 0) for w in
                                     re.findall(r"\w+(?:['’]\w+)?|[^\s\w]", chunk)],
                                    dtype=np.int64))
            return np.concatenate(out)
        return enc, V, "word4096"

    raise ValueError(kind)


# ---------------------------------------------------------------- model
class TinyGRU(nn.Module):
    def __init__(self, V, d=D):
        super().__init__()
        self.emb = nn.Embedding(V, d)
        self.gru = nn.GRU(d, d, batch_first=True)
        self.out = nn.Linear(d, V, bias=False)
        self.out.weight = self.emb.weight       # poids lies
        nn.init.normal_(self.emb.weight, 0, 0.02)
        self.d = d

    def forward(self, x):
        h = self.gru(self.emb(x))[0]
        return self.out(h)


# ---------------------------------------------------------------- data batches
def batches(ids, steps, seed, seq=SEQ, batch=BATCH):
    rng = np.random.default_rng(seed)
    n = len(ids) - seq - 1
    xs = np.empty((batch, seq), dtype=np.int64)
    ys = np.empty((batch, seq), dtype=np.int64)
    for s in range(steps):
        st = rng.integers(0, n, size=batch)
        for j, o in enumerate(st):
            xs[j] = ids[o:o + seq]
            ys[j] = ids[o + 1:o + seq + 1]
        yield s, torch.from_numpy(xs), torch.from_numpy(ys)


def seq_batches(ids, steps, seq=SEQ, batch=BATCH):
    n = len(ids) - seq - 1
    span = batch * seq
    hi = max(1, n - span)          # demarrage max pour que le lot soit complet
    for s in range(steps):
        o = (s * span) % hi
        xs = np.stack([ids[o + j * seq: o + (j + 1) * seq] for j in range(batch)])
        ys = np.stack([ids[o + j * seq + 1: o + (j + 1) * seq + 1] for j in range(batch)])
        yield s, torch.from_numpy(xs), torch.from_numpy(ys)


@torch.no_grad()
def evaluate(model, ids, n_chars):
    model.eval()
    n = (len(ids) - 1) // SEQ * SEQ
    x = torch.from_numpy(ids[:n].reshape(-1, SEQ))
    y = torch.from_numpy(ids[1:n + 1].reshape(-1, SEQ))
    tot, ntok = 0.0, 0
    for i in range(0, len(x), 128):
        lg = model(x[i:i + 128])
        tot += F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y[i:i + 128].reshape(-1),
                               reduction="sum").item()
        ntok += y[i:i + 128].numel()
    model.train()
    return tot / math.log(2) / n_chars, tot / math.log(2) / ntok


# ---------------------------------------------------------------- run
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok", default="bytes")
    ap.add_argument("--chars", type=int, default=1_000_000)
    ap.add_argument("--tokchars", type=int, default=0,
                    help="taille de texte pour apprendre le BPE (0 = --chars)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--time-cap", type=float, default=620)
    ap.add_argument("--data", default="raw")
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--opt", default="adamw", choices=["adamw", "sgd"])
    ap.add_argument("--ema", type=float, default=0.0)
    ap.add_argument("--dim", default=str(D),
                    help="128, ou 'auto' : d choisi pour atteindre --params")
    ap.add_argument("--params", type=int, default=131840)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--out", default=None)
    ap.add_argument("--note", default="")
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    np.random.seed(a.seed)

    t0 = time.time()
    text = raw_train_text(a.chars)
    stats = {"chars_raw": len(text)}
    if a.data == "dedup_exact":
        text, np_, nk = dedup_exact(text)
        stats.update(paras=np_, kept=nk, dup_pct=100 * (1 - nk / max(1, np_)))
    elif a.data == "dedup_near":
        text, np_, nk = dedup_near(text, seed=a.seed)
        stats.update(paras=np_, kept=nk, dup_pct=100 * (1 - nk / max(1, np_)))
    elif a.data == "sent_short":
        text = order_sentences(text, seed=a.seed)
    elif a.data in ("ppl_filter", "ppl_rand"):
        # garde 70 % des paragraphes : les mieux appris par un petit modele
        text, np_, nk = filter_ppl(text, a.seed, a.data)
        stats.update(paras=np_, kept=nk)
    elif a.data == "mix":
        # melange : filtrage par perplexite PUIS phrases courtes d'abord
        # (la deduplication est laissee de cote : 0,08 % de doublons mesures)
        text, np_, nk = filter_ppl(text, a.seed, "ppl_filter")
        stats.update(ppl_paras=np_, ppl_kept=nk)
        text = order_sentences(text, seed=a.seed)
    stats["chars_train"] = len(text)
    tp = time.time() - t0

    tok_text, tok_n = text, len(text)
    if a.tokchars and a.tokchars != len(text):
        tok_text, tok_n = raw_train_text(a.tokchars), a.tokchars
    enc, V, tname = get_tokenizer(a.tok, tok_text, tok_n, seed=a.seed)
    ids = enc(text)
    vtext = valid_text()
    vids = enc(vtext)
    n_chars = len(vtext)
    assert len(vids) > 2000, "validation trop courte pour ce vocabulaire"

    d = 0 if str(a.dim) == "auto" else int(a.dim)
    if str(a.dim) == "auto":
        # 6d^2 + (6+V)d = params  (embeddings lies, GRU 1 couche)
        d = int((-(6 + V) + math.sqrt((6 + V) ** 2 + 24 * a.params)) / 12)
    a.dim = d
    model = TinyGRU(V, d=d)
    nparam = sum(p.numel() for p in model.parameters())
    if a.opt == "sgd":
        opt = torch.optim.SGD(model.parameters(), lr=a.lr, momentum=0.9,
                              nesterov=True)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    ema = None
    if a.ema > 0:
        ema = {k: v.detach().clone() for k, v in model.state_dict().items()}
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 100))

    out = a.out or os.path.join(HERE, "runs", f"{tname}_{a.data}_c{a.chars}_s{a.seed}.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    f = open(out, "w", newline="")
    wr = csv.writer(f)
    wr.writerow(["step", "cpu_s", "wall_s", "train_loss", "bpc", "bits_per_token",
                 "chars_seen", "tok_per_char", "lr"])
    meta = dict(vars(a), vocab=V, tok=tname, params=nparam, detail=stats,
                prep_s=round(tp, 1),
                chars_per_tok=round(len(text) / len(ids), 4))
    print(json.dumps(meta))
    with open(out.replace(".csv", ".json"), "w") as jf:
        json.dump(meta, jf, indent=1)

    def ev():
        if ema is None:
            return evaluate(model, vids, n_chars)
        cur = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(ema)
        r = evaluate(model, vids, n_chars)
        model.load_state_dict(cur)
        return r

    marks = [60, 180, 600]
    mi, run_loss, nb = 0, 0.0, 0
    t_start = time.process_time()
    twall = time.time()
    cpu = 0.0
    loss = float("nan")
    model.train()
    it = batches(ids, a.steps, a.seed) if a.data not in ("sent_short", "mix") \
        else seq_batches(ids, a.steps)
    for step, x, y in it:
        lg = model(x)
        loss = F.cross_entropy(lg.reshape(-1, V), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if ema is not None:
            with torch.no_grad():
                sd = model.state_dict()
                for k in ema:
                    if ema[k].dtype.is_floating_point:
                        ema[k].mul_(a.ema).add_(sd[k], alpha=1 - a.ema)
                    else:
                        ema[k].copy_(sd[k])
        run_loss += loss.item()
        nb += 1
        cpu = time.process_time() - t_start
        if mi < len(marks) and cpu >= marks[mi]:
            bpc, bpt = ev()
            wr.writerow([step, round(cpu, 1), round(time.time() - twall, 1),
                         round(run_loss / nb, 4), round(bpc, 4), round(bpt, 4),
                         int(step * BATCH * SEQ * meta["chars_per_tok"]),
                         round(len(vids) / n_chars, 4), opt.param_groups[0]["lr"]])
            f.flush()
            print(f"  t={marks[mi]:4d}s cpu step={step:6d} bpc={bpc:.4f} "
                  f"b/tok={bpt:.4f}", flush=True)
            mi += 1
        if cpu > a.time_cap:
            break
    bpc, bpt = ev()
    wr.writerow([step, round(cpu, 1), round(time.time() - twall, 1),
                 round(run_loss / nb, 4), round(bpc, 4), round(bpt, 4),
                 int(step * BATCH * SEQ * meta["chars_per_tok"]),
                 round(len(vids) / n_chars, 4), opt.param_groups[0]["lr"]])
    f.close()
    print(f"FINAL step={step} cpu={cpu:.1f}s bpc={bpc:.4f} b/tok={bpt:.4f} "
          f"params={nparam} vocab={V}")
    with open(out.replace(".csv", ".json"), "w") as jf:
        json.dump(dict(meta, final_bpc=bpc, final_bpt=bpt, final_step=step,
                       final_cpu=cpu), jf, indent=1)


def filter_ppl(text, seed, mode="ppl_filter"):
    paras = [p.strip() for p in PARA.split(text) if len(p.strip()) >= 40]
    if mode == "ppl_filter":
        idx = prefilter_by_ppl(paras, seed)
    else:
        idx = list(np.random.default_rng(seed).permutation(len(paras))[:int(.7 * len(paras))])
    return "\n\n".join(paras[i] for i in sorted(idx)), len(paras), len(idx)


def prefilter_by_ppl(paras, seed, seconds=60):
    """Petit modele octet deja entraine ; on garde les 70 % de paragraphes
    de plus faible perte (les mieux appris)."""
    torch.manual_seed(seed)
    text = raw_train_text(1_000_000)
    ids = np.frombuffer(text.encode(), dtype=np.uint8).astype(np.int64)
    m = TinyGRU(256, d=64)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    t0 = time.process_time()
    for step, x, y in batches(ids, 100000, seed):
        lg = m(x)
        l = F.cross_entropy(lg.reshape(-1, 256), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        l.backward()
        opt.step()
        if time.process_time() - t0 > seconds:
            break
    m.eval()
    scores = []
    with torch.no_grad():
        for p in paras:
            b = np.frombuffer(p.encode(), dtype=np.uint8).astype(np.int64)[:256]
            if len(b) < 8:
                scores.append(1e9)
                continue
            x = torch.from_numpy(b[None, :-1])
            y = torch.from_numpy(b[None, 1:])
            scores.append(F.cross_entropy(m(x)[0], y[0]).item())
    k = int(0.7 * len(paras))
    return list(np.argsort(scores)[:k])


if __name__ == "__main__":
    main()
