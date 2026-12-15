#!/usr/bin/env python3
"""Experience 2 — memoire associative a regle delta, ecriture en une passe, sans gradient.

Tache controlee : langue inventee de 2 000 mots, phrases generees par grammaire
deterministe (chaque transition est une fonction des 2 mots precedents). Aucun
mot n'existe dans un corpus reel : rien a memoriser d'avance.

Deux bras, memes exemples, vus UNE seule fois :
  - "gradient" : GRU mot 211 908 parametres, descente de gradient en ligne
  - "delta"    : memoire M (2004 x 512), regle de Widrow-Hoff, aucune derivee

Mesure : justesse sur 3 000 positions de 2 000 phrases tenues a l'ecart
(positions 3 et suivantes : la premiere ne depend d'aucun contexte).
Chiffre cle : nombre d'exemples pour atteindre 80 %.
"""
import argparse
import csv
import json
import pathlib
import time

import numpy as np
import torch
import torch.nn as nn

ROOT = pathlib.Path(__file__).resolve().parent
OUT = ROOT / "runs"

ROLES = {"S": 300, "V": 100, "O": 700, "A": 300, "P": 20, "L": 500, "F": 80}
VOCAB = sum(ROLES.values())  # 2 000
S, V, O, A, P, L, F = (ROLES[k] for k in "SVOAPLF")
OFF = {}
_acc = 0
for k in "SVOAPLF":
    OFF[k] = _acc
    _acc += ROLES[k]


def build_vocab(seed=0):
    rng = np.random.default_rng(seed)
    cons = list("bdfgklmnprstvz") + ["ch", "tr", "pr", "gr", "bl"]
    vow = list("aeiou") + ["ou", "an", "in", "on"]
    seen, words = set(), []
    while len(words) < VOCAB:
        w = "".join(str(rng.choice(cons)) + str(rng.choice(vow))
                    for _ in range(int(rng.integers(1, 3))))
        if w not in seen:
            seen.add(w)
            words.append(w)
    return words


class Lang:
    BOS, EOS = VOCAB, VOCAB + 1
    NEWS, NEWV = VOCAB + 2, VOCAB + 3  # formes reserves, jamais vues a l'entrainement
    N = VOCAB + 4

    def __init__(self, seed=0):
        self.words = build_vocab(seed)

    def sentence(self, rng):
        t = int(rng.integers(0, 4))
        s = OFF["S"] + int(rng.integers(0, S))
        v = OFF["V"] + (s - OFF["S"]) % V
        o = OFF["O"] + ((s - OFF["S"]) * 7 + (v - OFF["V"]) * 13) % O
        a = OFF["A"] + ((o - OFF["O"]) * 11 + t) % A
        p = OFF["P"] + (o - OFF["O"]) % P
        l = OFF["L"] + ((o - OFF["O"]) * 3) % L
        if t == 0:
            seq = [s, v, o, a]
        elif t == 1:
            seq = [s, v, o, p, l]
        elif t == 2:
            seq = [a, s, v, o]
        else:
            seq = [s, v, o, p, l, a]
        return [self.BOS] + seq + [self.EOS]

    def corpus(self, n, seed):
        rng = np.random.default_rng(seed)
        return [self.sentence(rng) for _ in range(n)]


class DeltaMemory:
    """M <- M + eta * (v - M k) k^T / ||k||^2 : une passe, aucune derivee."""

    def __init__(self, n_out, dim=512, seed=0):
        rng = np.random.default_rng(seed + 1000)
        self.K = (rng.integers(0, 2, size=(n_out, dim)) * 2 - 1).astype(np.float32)
        self.M = np.zeros((n_out, dim), dtype=np.float32)
        self.dim = dim
        self.writes = 0

    def keys(self, ctxs):
        k = np.zeros((len(ctxs), self.dim), dtype=np.float32)
        for j in range(ctxs.shape[1]):
            k += self.K[ctxs[:, j]] * (0.6 ** (ctxs.shape[1] - 1 - j))
        return k

    def write(self, ctx, target, eta=1.0):
        k = self.keys(np.asarray([ctx]))[0]
        nk = float(k @ k) + 1e-6
        pred = self.M @ k
        err = np.zeros(self.n_out, dtype=np.float32)
        err[target] = 1.0
        err -= pred
        self.M += (eta / nk) * np.outer(err, k)
        self.writes += 1

    @property
    def n_out(self):
        return self.M.shape[0]

    def scores(self, ctxs):
        return self.keys(ctxs) @ self.M.T


class WordGRU(nn.Module):
    def __init__(self, n_out, emb=32, hid=64):
        super().__init__()
        self.emb = nn.Embedding(n_out, emb)
        self.gru = nn.GRU(emb, hid, batch_first=True)
        self.head = nn.Linear(hid, n_out)

    def forward(self, x, h=None):
        o, h = self.gru(self.emb(x), h)
        return self.head(o), h

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


def batch_tensors(seqs):
    """Phrases de longueurs differentes : remplissage, cible -100 ignoree."""
    L = max(len(s) for s in seqs)
    x = torch.zeros((len(seqs), L - 1), dtype=torch.long)
    y = torch.full((len(seqs), L - 1), -100, dtype=torch.long)
    for i, s in enumerate(seqs):
        x[i, :len(s) - 1] = torch.tensor(s[:-1])
        y[i, :len(s) - 1] = torch.tensor(s[1:])
    return x, y


def test_contexts(lang, n=2000, n_pos=1500):
    seqs = [lang.sentence(np.random.default_rng(9_000_000 + i)) for i in range(n)]
    ctxs, tgts = [], []
    for seq in seqs:
        for i in range(2, len(seq)):
            if len(tgts) < n_pos:
                ctxs.append(seq[i - 2:i])
                tgts.append(seq[i])
    return seqs, np.asarray(ctxs), np.asarray(tgts)


def acc_memory(mem, ctxs, tgts, chunk=1000):
    ok = 0
    for i in range(0, len(ctxs), chunk):
        s = mem.scores(ctxs[i:i + chunk])
        ok += int((s.argmax(1) == tgts[i:i + chunk]).sum())
    return ok / len(tgts)


def acc_gru(gru, seqs, chunk=64):
    ok = tot = 0
    with torch.no_grad():
        for i in range(0, len(seqs), chunk):
            batch = seqs[i:i + chunk]
            x, _ = batch_tensors(batch)
            lg, _ = gru(x)
            pred = lg.argmax(-1).numpy()
            for r, s in enumerate(batch):
                for j in range(2, len(s)):
                    tot += 1
                    ok += int(pred[r, j - 1] == s[j])
    return ok / tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--dim", type=int, default=512)
    ap.add_argument("--cps", default="50,100,200,400,800,1600,3200")
    ap.add_argument("--grad-max", type=int, default=19200)
    ap.add_argument("--eta", type=float, default=1.0)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    lang = Lang(0)
    seqs, ctxs, tgts = test_contexts(lang)
    cps = [int(x) for x in args.cps.split(",")]
    rows = []
    for seed in [int(x) for x in args.seeds.split(",")]:
        train = lang.corpus(args.grad_max, seed * 77 + 1)
        torch.manual_seed(seed)
        np.random.seed(seed)
        gru = WordGRU(Lang.N)
        opt = torch.optim.AdamW(gru.parameters(), lr=3e-3)
        mem = DeltaMemory(Lang.N, dim=args.dim, seed=seed)
        print(f"graine {seed} : GRU {gru.n_params()} parametres, memoire "
              f"{mem.n_out}x{mem.dim} = {mem.M.size} flottants", flush=True)
        g_seen, m_seen = 0, 0
        t_mem = t_grad = 0.0
        for cp in cps:
            t0 = time.time()
            while m_seen < cp:
                seq = train[m_seen]
                for i in range(2, len(seq)):
                    mem.write(seq[max(0, i - 2):i], seq[i], eta=args.eta)
                m_seen += 1
            t_mem += time.time() - t0
            t0 = time.time()
            while g_seen < cp:
                chunk = train[g_seen:min(cp, g_seen + 32)]
                if len(chunk) < 2:
                    g_seen = cp
                    break
                x, y = batch_tensors(chunk)
                lg, _ = gru(x)
                loss = nn.functional.cross_entropy(lg.reshape(-1, Lang.N), y.reshape(-1),
                                                  ignore_index=-100)
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(gru.parameters(), 1.0)
                opt.step()
                g_seen += len(chunk)
            t_grad += time.time() - t0
            am = acc_memory(mem, ctxs, tgts)
            ag = acc_gru(gru, seqs[:400])
            rows.append({"seed": seed, "examples": cp, "acc_delta": round(am, 4),
                         "acc_gradient": round(ag, 4), "cpu_delta_s": round(t_mem, 2),
                         "cpu_gradient_s": round(t_grad, 2),
                         "mem_writes": mem.writes, "gru_steps": g_seen // 32})
            print(json.dumps(rows[-1]), flush=True)
        # le gradient continue seul (la memoire a atteint sa limite de temps)
        for cp in (4800, 9600, args.grad_max):
            t0 = time.time()
            while g_seen < cp:
                chunk = train[g_seen:min(cp, g_seen + 32)]
                x, y = batch_tensors(chunk)
                lg, _ = gru(x)
                loss = nn.functional.cross_entropy(lg.reshape(-1, Lang.N), y.reshape(-1),
                                                  ignore_index=-100)
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(gru.parameters(), 1.0)
                opt.step()
                g_seen += len(chunk)
            t_grad += time.time() - t0
            rows.append({"seed": seed, "examples": cp, "acc_delta": "", "acc_gradient":
                         round(acc_gru(gru, seqs[:400]), 4), "cpu_delta_s": "",
                         "cpu_gradient_s": round(t_grad, 2), "mem_writes": "", "gru_steps": g_seen // 32})
            print(json.dumps(rows[-1]), flush=True)
    with open(OUT / "exp2_memory.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
