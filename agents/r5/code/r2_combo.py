#!/usr/bin/env python3
"""Tour 2, point 3 — cache de n-grammes + memoire delta : les gains s'additionnent-ils ?

Deux memoires delta ecrites en UNE passe sur les 1 M d'octets de TRAIN, sans gradient :
  "dense"  : cle = somme de codes +/-1 des 4 octets precedents, dim 512 (la cle du
             tour 2, transposee a l'octet)
  "sparse" : cle = one-hot du couple d'octets precedent (65 536 lignes x 256 sorties),
             ecriture delta ligne par ligne : c'est la forme classique de la memoire
             associative (et, de fait, une table)

Puis 3 graines de GRU octet a 10 min, et les bras :
  modele | modele+cache | modele+memoire | modele+cache+memoire
Les poids (lambda cache, lambda memoire) sont choisis sur TUNE a chaque evaluation.
"""
import argparse
import csv
import json
import pathlib
import time

import numpy as np
import torch
import torch.nn as nn

import common as C
import exp1_cache as X

ROOT = pathlib.Path(__file__).resolve().parent
OUT = ROOT / "runs"
DIM = 512
CTX = 4
DECAY = 0.7
SETS = ("tune", "val", "shift", "leak", "unseen")


class DenseMemory:
    """Cle = somme ponderee de codes +/-1 des CTX octets precedents."""

    def __init__(self, n_out=256, dim=DIM, seed=7, ctx=CTX):
        rng = np.random.default_rng(seed)
        self.ctx = ctx
        self.K = (rng.integers(0, 2, size=(256, dim)) * 2 - 1).astype(np.float32)
        self.M = np.zeros((n_out, dim), dtype=np.float32)
        self.w = np.array([DECAY ** (ctx - 1 - j) for j in range(ctx)], dtype=np.float32)

    def keys(self, idx):
        out = np.zeros((len(idx), self.K.shape[1]), dtype=np.float32)
        for j in range(self.ctx):
            out += self.w[j] * self.K[idx[:, j]]
        return out

    def fit(self, v, block=2048, eta=4.0, passes=1):
        for _ in range(passes):
            for s in range(0, len(v), block):
                t0 = s + self.ctx
                n = min(block, len(v) - t0)
                if n <= 0:
                    break
                idx = np.stack([v[t0 - self.ctx + j:t0 - self.ctx + j + n]
                                for j in range(self.ctx)], 1).astype(np.int64)
                tgt = v[t0:t0 + n].astype(np.int64)
                K = self.keys(idx)
                E = -(K @ self.M.T)
                E[np.arange(n), tgt] += 1.0
                nrm = (K * K).sum(1) + 1e-6
                self.M += eta * ((E / nrm[:, None]).T @ K) / n

    def logits(self, v, block=4096):
        out = np.zeros((len(v), 256), dtype=np.float32)
        for s in range(self.ctx, len(v), block):
            n = min(block, len(v) - s)
            idx = np.stack([v[s - self.ctx + j:s - self.ctx + j + n]
                            for j in range(self.ctx)], 1).astype(np.int64)
            out[s:s + n] = self.keys(idx) @ self.M.T
        return out


class SparseMemory:
    """Cle = one-hot du couple d'octets precedent ; une ligne par cle."""

    def __init__(self, n_out=256, eta=0.1):
        self.M = np.zeros((65536, n_out), dtype=np.float32)
        self.eta = eta

    def fit(self, v):
        ctx = (v[:-2].astype(np.int32) << 8) | v[1:-1].astype(np.int32)
        tgt = v[2:].astype(np.int32)
        for c, t in zip(ctx, tgt):
            row = self.M[c]
            row *= (1 - self.eta)
            row[t] += self.eta

    def logits(self, v):
        """Log de la ligne normalisee : la memoire rend une distribution, pas des scores."""
        out = np.zeros((len(v), 256), dtype=np.float32)
        ctx = (v[:-2].astype(np.int32) << 8) | v[1:-1].astype(np.int32)
        rows = self.M[ctx] / np.maximum(self.M[ctx].sum(1, keepdims=True), 1e-6)
        rows[self.M[ctx].sum(1) <= 0] = 1.0 / 256
        out[2:] = np.log(rows + 1e-6)
        return out


def softmax_beta(logits, beta):
    z = logits * beta
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def target_probs(logits, v, beta):
    p = softmax_beta(logits, beta)
    return p[np.arange(len(v)), v.astype(np.int64)]


def bpc3(pm, pc, pd, lm, lc):
    """p = (1 - lm - lc) * modele + lc * cache + lm * memoire."""
    m = ~np.isnan(pm)
    p = (1 - lm - lc) * pm[m] + lc * pc[m] + lm * pd[m]
    return float(-np.mean(np.log2(np.maximum(p, 1e-12))))


def solo_bpc(p, mask=None):
    if mask is None:
        mask = slice(None)
    return float(-np.log2(np.maximum(p[mask], 1e-12)).mean())


def build_memories():
    path = OUT / "r2_mem_probs.npz"
    sets = {k: X.load(k) for k in ("train",) + SETS}
    if path.exists():
        z = np.load(path)
        return sets, {n: {"dense": z[f"dense_{n}"], "sparse": z[f"sparse_{n}"]} for n in SETS}
    out = {}
    t0 = time.time()
    dense = DenseMemory()
    dense.fit(sets["train"], eta=4.0, passes=2)
    print(f"memoire dense (4 octets, dim {DIM}) ecrite en une passe : {time.time()-t0:.1f} s",
          flush=True)
    assert np.isfinite(dense.M).all()
    t0 = time.time()
    sparse = SparseMemory()
    sparse.fit(sets["train"])
    print(f"memoire sparse (couple d'octets, 65536 lignes) : {time.time()-t0:.1f} s", flush=True)
    for n in SETS:
        out[n] = {"dense": dense.logits(sets[n]), "sparse": sparse.logits(sets[n])}
    np.savez_compressed(path, **{f"{m}_{s}": out[s][m] for s in SETS for m in ("dense", "sparse")})
    np.save(OUT / "r2_denseM.npy", dense.M)
    return sets, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--minutes", type=float, default=10.0)
    ap.add_argument("--eval-every", type=float, default=12.0)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    sets, lg = build_memories()
    cache = C.NGramCache(sets["train"], max_order=5)
    pc = {n: cache.prob_targets(sets[n], 5).astype(np.float64) for n in SETS}

    # temperature de chaque memoire, choisie sur TUNE en solo
    beta = {}
    for kind in ("dense", "sparse"):
        best = min((solo_bpc(target_probs(lg["tune"][kind], sets["tune"], b), None), b)
                   for b in (0.25, 0.5, 1, 2, 4, 8, 16))
        beta[kind] = best[1]
        print(f"memoire {kind}: beta={best[1]}, bpc seule sur TUNE={best[0]:.4f}", flush=True)
    pd = {kind: {n: target_probs(lg[n][kind], sets[n], beta[kind]) for n in SETS}
          for kind in ("dense", "sparse")}
    for n in ("val", "shift", "unseen"):
        print(f"  {n}: dense {solo_bpc(pd['dense'][n]):.4f} bpc | sparse "
              f"{solo_bpc(pd['sparse'][n]):.4f} bpc | cache 5g {solo_bpc(pc[n]):.4f} bpc",
              flush=True)

    LMS = (0.0, 0.1, 0.2, 0.4)
    LCS = (0.0, 0.1, 0.2, 0.4, 0.6)
    for seed in [int(x) for x in args.seeds.split(",")]:
        torch.set_num_threads(2)
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = C.ByteGRU(32, 128)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
        train = torch.from_numpy(sets["train"].astype(np.int64))
        budget, seq, batch = args.minutes * 60, 64, 64
        rows, step, loss = [], 0, None
        t0 = time.time()
        next_eval = 0.0
        mem = pd["sparse"]
        while True:
            el = time.time() - t0
            if el >= budget:
                break
            frac = min(1.0, el / budget)
            lr = 3e-3 * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * frac)))
            for g in opt.param_groups:
                g["lr"] = lr
            idx = torch.randint(0, len(train) - seq - 2, (batch,))
            x = torch.stack([train[i:i + seq] for i in idx])
            y = torch.stack([train[i + 1:i + seq + 1] for i in idx])
            logits, _ = model(x)
            loss = nn.functional.cross_entropy(logits.reshape(-1, 256), y.reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            el = time.time() - t0
            if el < next_eval:
                continue
            pm = {"tune": C.eval_probs(model, sets["tune"]), "val": C.eval_probs(model, sets["val"])}
            grid = {}
            for lm in LMS:
                for lc in LCS:
                    if lm + lc <= 0.95:
                        grid[(lm, lc)] = bpc3(pm["tune"], pc["tune"], mem["tune"], lm, lc)
            arms = {"modele": (0.0, 0.0),
                    "cache": min(((v, k) for k, v in grid.items() if k[0] == 0.0))[1],
                    "memoire": min(((v, k) for k, v in grid.items() if k[1] == 0.0))[1],
                    "cache+memoire": min((v, k) for k, v in grid.items())[1]}
            row = {"seed": seed, "t": round(el, 1), "step": step,
                   "train_bpc": round(float(loss.item() / np.log(2)), 4)}
            for arm, (lm, lc) in arms.items():
                row[f"bpc_{arm}"] = round(bpc3(pm["val"], pc["val"], mem["val"], lm, lc), 4)
                row[f"lam_{arm}"] = f"{lm}/{lc}"
            rows.append(row)
            print(json.dumps({k: row[k] for k in ("t", "bpc_modele", "bpc_cache", "bpc_memoire",
                                                  "bpc_cache+memoire")}), flush=True)
            next_eval = el + args.eval_every
        torch.save(model.state_dict(), OUT / f"r2_combo_seed{seed}.pt")
        with open(OUT / f"r2_combo_seed{seed}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)

        def interp(t, key):
            pts = [(r["t"], r[key]) for r in rows]
            for (t0_, v0), (t1_, v1) in zip(pts, pts[1:]):
                if t0_ <= t <= t1_:
                    f_ = (t - t0_) / max(1e-9, t1_ - t0_)
                    return v0 + f_ * (v1 - v0)
            return pts[-1][1]

        summ = {arm: {str(tq): round(interp(tq, f"bpc_{arm}"), 4) for tq in (60, 180, 600)
                      if tq <= args.minutes * 60}
                for arm in ("modele", "cache", "memoire", "cache+memoire")}
        summ["steps"] = step
        summ["solo"] = {"dense_val": round(solo_bpc(pd["dense"]["val"]), 4),
                        "sparse_val": round(solo_bpc(pd["sparse"]["val"]), 4),
                        "cache_val": round(solo_bpc(pc["val"]), 4)}
        (OUT / f"r2_combo_seed{seed}.json").write_text(json.dumps(summ, indent=2))
        print(json.dumps(summ), flush=True)


if __name__ == "__main__":
    main()
