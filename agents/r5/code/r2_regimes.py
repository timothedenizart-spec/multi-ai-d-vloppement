#!/usr/bin/env python3
"""Tour 2, point 1 (suite) — ou la memoire delta bat le gradient.

Deux regimes ou le gradient est cher, memes donnees, ecritures uniques (pas de doublon) :
  R2 "changement de domaine" : 3 200 phrases du domaine A, puis k phrases du domaine B
     (memes mots, paires sujet-verbe permutees de 37). Justesse sur B apres k exemples,
     retention sur A. Chaque phrase n'est ecrite qu'une fois dans la memoire.
  R3 "contexte long" : un marqueur parmi 20, 24 mots de remplissage, puis le marqueur
     est redemande a la fin. Le gradient doit le porter sur 26 pas ; une memoire a sac
     de mots le lit directement.

Trois lectures : exemples egaux, cout CPU, et courbes.
"""
import json
import pathlib
import time

import numpy as np
import torch
import torch.nn as nn

import exp2_memory as E

ROOT = pathlib.Path(__file__).resolve().parent
OUT = ROOT / "runs"
N_MARK = 20
N_VOCAB = E.Lang.N + 2


class LangB(E.Lang):
    """Domaine B : memes mots, paires sujet-verbe permutees (decalage de 37)."""

    def sentence(self, rng):
        t = int(rng.integers(0, 4))
        s = E.OFF["S"] + int(rng.integers(0, E.S))
        v = E.OFF["V"] + ((s - E.OFF["S"]) + 37) % E.V
        o = E.OFF["O"] + ((s - E.OFF["S"]) * 7 + (v - E.OFF["V"]) * 13) % E.O
        a = E.OFF["A"] + ((o - E.OFF["O"]) * 11 + t) % E.A
        p = E.OFF["P"] + (o - E.OFF["O"]) % E.P
        l = E.OFF["L"] + ((o - E.OFF["O"]) * 3) % E.L
        seq = {0: [s, v, o, a], 1: [s, v, o, p, l], 2: [a, s, v, o]}.get(t, [s, v, o, p, l, a])
        return [self.BOS] + seq + [self.EOS]


def long_sentences(n, seed, gap=24):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        m = int(rng.integers(0, N_MARK))
        fill = [E.OFF["O"] + int(rng.integers(0, E.O)) for _ in range(gap)]
        out.append([E.Lang.BOS, m] + fill + [m, E.Lang.EOS])
    return out


def batch_tensors(seqs):
    L = max(len(s) for s in seqs)
    x = torch.zeros((len(seqs), L - 1), dtype=torch.long)
    y = torch.full((len(seqs), L - 1), -100, dtype=torch.long)
    for i, s in enumerate(seqs):
        x[i, :len(s) - 1] = torch.tensor(s[:-1])
        y[i, :len(s) - 1] = torch.tensor(s[1:])
    return x, y


class GRUWord(nn.Module):
    def __init__(self, n_vocab=N_VOCAB, emb=32, hid=64):
        super().__init__()
        self.emb = nn.Embedding(n_vocab, emb)
        self.gru = nn.GRU(emb, hid, batch_first=True)
        self.head = nn.Linear(hid, n_vocab)

    def forward(self, x):
        o, _ = self.gru(self.emb(x))
        return self.head(o)


def acc_gru(model, seqs, positions, chunk=64):
    ok = tot = 0
    with torch.no_grad():
        for i in range(0, len(seqs), chunk):
            b = seqs[i:i + chunk]
            x, _ = batch_tensors(b)
            pred = model(x).argmax(-1).numpy()
            for r, s in enumerate(b):
                for pos in positions(s):
                    ok += int(pred[r, pos - 1] == s[pos])
                    tot += 1
    return ok / max(1, tot)


class BagMemory:
    """Ecriture en une passe, sac de mots, sans gradient."""

    def __init__(self, n_out=N_VOCAB, dim=512, seed=0, window=8):
        rng = np.random.default_rng(seed + 77)
        self.K = (rng.integers(0, 2, size=(n_out, dim)) * 2 - 1).astype(np.float32)
        self.M = np.zeros((n_out, dim), dtype=np.float32)
        self.window = window

    def _key(self, ctx):
        c = ctx[-self.window:]
        k = np.zeros(self.K.shape[1], dtype=np.float32)
        for w in c:
            k += self.K[w]
        return k / np.sqrt(len(c))

    def write(self, ctx, target, eta=1.0):
        k = self._key(ctx)
        err = np.zeros(self.M.shape[0], dtype=np.float32)
        err[target] = 1.0
        err -= self.M @ k
        self.M += (eta / (float(k @ k) + 1e-6)) * np.outer(err, k)

    def predict(self, ctx):
        return self.M @ self._key(ctx)


def acc_mem(mem, seqs, positions):
    ok = tot = 0
    for s in seqs:
        for pos in positions(s):
            ok += int(mem.predict(s[:pos]).argmax() == s[pos])
            tot += 1
    return ok / max(1, tot)


def train_gru(gru, opt, seqs):
    for i in range(0, len(seqs) - 1, 32):
        x, y = batch_tensors(seqs[i:i + 32])
        loss = nn.functional.cross_entropy(gru(x).reshape(-1, N_VOCAB), y.reshape(-1),
                                           ignore_index=-100)
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(gru.parameters(), 1.0)
        opt.step()


def run_domain(seed, rows):
    langA, langB = E.Lang(0), LangB(0)
    A = langA.corpus(3200, seed * 77 + 1)
    B = langB.corpus(400, seed * 77 + 2)
    testB, testA = B[:200], A[:200]
    pos = lambda s: range(2, len(s))
    gru = GRUWord()
    opt = torch.optim.AdamW(gru.parameters(), lr=3e-3)
    mem = BagMemory(dim=512, seed=seed, window=8)
    t_g = t_m = 0.0
    t0 = time.time(); train_gru(gru, opt, A); t_g += time.time() - t0
    t0 = time.time()
    for s in A:
        for p in range(1, len(s)):
            mem.write(s[max(0, p - 8):p], s[p])
    t_m += time.time() - t0
    rows.append({"regime": "domaine", "seed": seed, "k": 0,
                 "acc_B_gru": round(acc_gru(gru, testB, pos), 3),
                 "acc_B_mem": round(acc_mem(mem, testB, pos), 3),
                 "acc_A_gru": round(acc_gru(gru, testA, pos), 3),
                 "acc_A_mem": round(acc_mem(mem, testA, pos), 3),
                 "cpu_gru": round(t_g, 1), "cpu_mem": round(t_m, 1)})
    print(json.dumps(rows[-1]), flush=True)
    written = 0
    for k in (5, 20, 50, 200):
        chunk = B[written:k]
        t0 = time.time(); train_gru(gru, opt, chunk); t_g += time.time() - t0
        t0 = time.time()
        for s in chunk:
            for p in range(1, len(s)):
                mem.write(s[max(0, p - 8):p], s[p])
        t_m += time.time() - t0
        written = k
        rows.append({"regime": "domaine", "seed": seed, "k": k,
                     "acc_B_gru": round(acc_gru(gru, testB, pos), 3),
                     "acc_B_mem": round(acc_mem(mem, testB, pos), 3),
                     "acc_A_gru": round(acc_gru(gru, testA, pos), 3),
                     "acc_A_mem": round(acc_mem(mem, testA, pos), 3),
                     "cpu_gru": round(t_g, 1), "cpu_mem": round(t_m, 1)})
        print(json.dumps(rows[-1]), flush=True)
    # lecture honnete : le gradient continue sur B jusqu'au MEME cout CPU que la memoire
    target_s = t_m
    while t_g < target_s:
        t0 = time.time(); train_gru(gru, opt, B); t_g += time.time() - t0
    rows.append({"regime": "domaine", "seed": seed, "k": "cpu_egal",
                 "acc_B_gru": round(acc_gru(gru, testB, pos), 3),
                 "acc_B_mem": round(acc_mem(mem, testB, pos), 3),
                 "acc_A_gru": round(acc_gru(gru, testA, pos), 3),
                 "acc_A_mem": round(acc_mem(mem, testA, pos), 3),
                 "cpu_gru": round(t_g, 1), "cpu_mem": round(t_m, 1)})
    print(json.dumps(rows[-1]), flush=True)


def run_long(seed, rows):
    train = long_sentences(2000, seed + 5)
    test = long_sentences(200, seed + 99)
    gru = GRUWord()
    opt = torch.optim.AdamW(gru.parameters(), lr=3e-3)
    mem = BagMemory(dim=256, seed=seed, window=40)
    tgt = lambda s: [len(s) - 2]
    seen = m_written = 0
    t_g = t_m = 0.0
    for cp in (50, 200, 800, 1600):
        t0 = time.time(); train_gru(gru, opt, train[seen:cp]); t_g += time.time() - t0
        seen = cp
        t0 = time.time()
        for s in train[m_written:cp]:
            # seule la position de rappel est ecrite : c'est l'usage associatif vise
            mem.write(s[:len(s) - 2], s[len(s) - 2])
        t_m += time.time() - t0
        m_written = cp
        rows.append({"regime": "contexte_long", "seed": seed, "k": cp,
                     "acc_gru": round(acc_gru(gru, test, tgt), 3),
                     "acc_mem": round(acc_mem(mem, test, tgt), 3),
                     "cpu_gru": round(t_g, 1), "cpu_mem": round(t_m, 1)})
        print(json.dumps(rows[-1]), flush=True)
    # le gradient continue au-dela du point d'arret de la memoire
    for cp in (6400, 12000):
        while seen < cp:
            chunk = train[seen % len(train):min(len(train), seen % len(train) + 500)]
            t0 = time.time(); train_gru(gru, opt, chunk); t_g += time.time() - t0
            seen += len(chunk)
        rows.append({"regime": "contexte_long", "seed": seed, "k": cp,
                     "acc_gru": round(acc_gru(gru, test, tgt), 3), "acc_mem": "",
                     "cpu_gru": round(t_g, 1), "cpu_mem": round(t_m, 1)})
        print(json.dumps(rows[-1]), flush=True)


def main():
    OUT.mkdir(exist_ok=True)
    rows = []
    for seed in (0, 1, 2):
        run_domain(seed, rows)
        run_long(seed, rows)
    keys = sorted({k for r in rows for k in r})
    keys = ["regime"] + [k for k in keys if k != "regime"]
    with open(OUT / "r2_regimes.csv", "w") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(str(r.get(k, "")) for k in keys) + "\n")


if __name__ == "__main__":
    main()
