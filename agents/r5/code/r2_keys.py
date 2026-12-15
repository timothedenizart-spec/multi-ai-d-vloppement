#!/usr/bin/env python3
"""Tour 2, point 2 — la cle du motif : strategies automatiques de cle.

Regle nouvelle presentee UNE fois : le sujet invente `snew` prend toujours le verbe
invente `vnew`. Puis transfert mesure sur 50 contextes neufs dans TROIS cadres :

  A : [BOS] snew vnew o_k p1 l1 .              (meme forme que l'exemple)
  B : [BOS] a_k snew vnew o1 p1 l1 .           (adjectif devant le sujet)
  C : [BOS] snew et_k a_k vnew o1 p1 l1 .      (coordination : le sujet n'est plus
                                                le mot precedent du verbe)

Cles testees, toutes generiques (aucun reglage par cadre) :
  last1     : le mot precedent (reference du tour 1)
  content   : somme des mots de contenu de la fenetre (mots outils = les 80 mots de
              role F, annotation fournie avec les donnees, pas un reglage par cadre)
  bag       : sac de mots sans ordre, fenetre de 4 mots, normalise
  lastslot  : dernier mot + fonction de position (position du mot predit, bornee a 8)
  learned   : cle produite par un petit modele (attention sur 4 mots) entraine par
              gradient sur le corpus de base seulement, jamais sur la regle

Critere annonce : transfert > 0,80 avec une cle non choisie a la main = succes.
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
DIM = 512
W = 4
N_FRAME = 50
SLOTS = 8
F_IDS = set(range(E.OFF["F"], E.OFF["F"] + E.F))
CONTENT = np.array([w not in F_IDS for w in range(E.Lang.N)], dtype=bool)


class KeyedMemory:
    """Memoire associative M (n_out x dim) + 8 lignes de code pour la position."""

    def __init__(self, n_out, dim=DIM, seed=0):
        rng = np.random.default_rng(seed + 5000)
        self.n_out = n_out
        self.K = (rng.integers(0, 2, size=(n_out + SLOTS, dim)) * 2 - 1).astype(np.float32)
        self.M = np.zeros((n_out, dim), dtype=np.float32)

    def vec(self, ids, weights=1.0):
        if isinstance(weights, (int, float)):
            weights = [weights] * len(ids)
        v = np.zeros(self.K.shape[1], dtype=np.float32)
        for wid, coef in zip(ids, weights):
            v += coef * self.K[int(wid)]
        return v

    def write(self, key, target, eta=1.0):
        nk = float(key @ key) + 1e-6
        err = np.zeros(self.n_out, dtype=np.float32)
        err[target] = 1.0
        err -= self.M @ key
        self.M += (eta / nk) * np.outer(err, key)

    def scores(self, keys):
        return keys @ self.M.T


class AttentionKey(nn.Module):
    def __init__(self, n_out, dim=DIM, emb=24, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.emb = nn.Embedding(n_out, emb)
        self.att = nn.Linear(emb, 1)
        self.proj = nn.Linear(emb, dim)
        self.head = nn.Linear(dim, n_out)

    def key(self, x):
        e = self.emb(x)
        a = torch.softmax(self.att(e).squeeze(-1), -1)
        return self.proj((e * a.unsqueeze(-1)).sum(1))

    def forward(self, x):
        return self.head(self.key(x))


def corpus_with_function_words(lang, n, seed):
    """Corpus de base avec les mots de role F, pour que la cle 'contenu' ait un sens."""
    rng = np.random.default_rng(seed + 991)
    out = []
    for s in lang.corpus(n, seed):
        f = E.OFF["F"] + int(rng.integers(0, E.F))
        out.append([s[0], f] + s[1:] if int(rng.integers(0, 2)) == 0 else s[:2] + [f] + s[2:])
    return out


def key_of(mode, mem, ctx, pos, learned=None):
    ids = ctx[-W:]
    if mode == "last1":
        return mem.vec([ctx[-1]], [1.0])
    if mode == "content":
        c = [w for w in ids if CONTENT[w]]
        if not c:
            return mem.vec([ctx[-1]], [1.0])
        return mem.vec(c, [1.0 / np.sqrt(len(c))] * len(c))
    if mode == "bag":
        return mem.vec(ids, [1.0 / np.sqrt(len(ids))] * len(ids))
    if mode == "lastslot":
        slot = mem.n_out + (min(pos, 8) % SLOTS)
        return mem.vec([ctx[-1], slot], [0.8, 0.5])
    if mode == "learned":
        pad = [0] * (W - len(ids)) + list(ids)
        with torch.no_grad():
            return learned.key(torch.tensor([pad])).numpy()[0]
    raise ValueError(mode)


def key_tensor(seq, pos, w=W):
    ctx = seq[max(0, pos - w):pos]
    return [0] * (w - len(ctx)) + list(ctx)


def frames(lang, n=N_FRAME, seed=0):
    rng = np.random.default_rng(seed)
    A, B, C = [], [], []
    for _ in range(n):
        o = E.OFF["O"] + int(rng.integers(0, E.O))
        p = E.OFF["P"] + int(rng.integers(0, E.P))
        l = E.OFF["L"] + int(rng.integers(0, E.L))
        a = E.OFF["A"] + int(rng.integers(0, E.A))
        f = E.OFF["F"] + int(rng.integers(0, E.F))
        A.append([lang.BOS, lang.NEWS, lang.NEWV, o, p, l, lang.EOS])
        B.append([lang.BOS, a, lang.NEWS, lang.NEWV, o, p, l, lang.EOS])
        C.append([lang.BOS, lang.NEWS, f, a, lang.NEWV, o, p, l, lang.EOS])
    return {"A": A, "B": B, "C": C}


def train_learned_key(n_out, train, seed, steps=500):
    m = AttentionKey(n_out, DIM, seed=seed)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    xs, ys = [], []
    for s in train[:1500]:
        for pos in range(1, len(s)):
            xs.append(key_tensor(s, pos))
            ys.append(s[pos])
    xs = torch.tensor(xs)
    ys = torch.tensor(ys)
    for _ in range(steps):
        idx = torch.randint(0, len(xs), (256,))
        loss = nn.functional.cross_entropy(m(xs[idx]), ys[idx])
        opt.zero_grad(); loss.backward(); opt.step()
    return m


def main():
    OUT.mkdir(exist_ok=True)
    lang = E.Lang(0)
    F = frames(lang)
    rows = []
    for seed in (0, 1, 2):
        train = corpus_with_function_words(lang, 3000, seed * 77 + 1)
        learned = train_learned_key(E.Lang.N, train, seed)
        example = [lang.BOS, lang.NEWS, lang.NEWV, E.OFF["O"], E.OFF["P"], E.OFF["L"], lang.EOS]
        ex_vpos = example.index(lang.NEWV)
        for mode in ("last1", "content", "bag", "lastslot", "learned"):
            t0 = time.time()
            mem = KeyedMemory(E.Lang.N, DIM, seed=seed)
            for s in train[:800]:
                for pos in range(1, len(s)):
                    mem.write(key_of(mode, mem, s[max(0, pos - W):pos], pos, learned), s[pos])
            base = {f_: round(float((mem.scores(np.stack([
                key_of(mode, mem, seq[:seq.index(lang.NEWV)], seq.index(lang.NEWV), learned)
                for seq in F[f_]])).argmax(1) == lang.NEWV).mean()), 3) for f_ in "ABC"}
            mem.write(key_of(mode, mem, example[:ex_vpos], ex_vpos, learned), lang.NEWV, eta=3.0)
            line = {"seed": seed, "key": mode, "cpu_s": round(time.time() - t0, 1),
                    "base_A": base["A"], "base_B": base["B"], "base_C": base["C"]}
            for f_, seqs in F.items():
                keys = np.stack([key_of(mode, mem, seq[:seq.index(lang.NEWV)],
                                        seq.index(lang.NEWV), learned) for seq in seqs])
                line[f"frame_{f_}"] = round(float((mem.scores(keys).argmax(1) == lang.NEWV).mean()), 3)
            rows.append(line)
            print(json.dumps(line), flush=True)
    keys = ["seed", "key", "frame_A", "frame_B", "frame_C", "base_A", "base_B", "base_C", "cpu_s"]
    with open(OUT / "r2_keys.csv", "w") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(str(r[k]) for k in keys) + "\n")
    agg = {}
    for r in rows:
        for f_ in "ABC":
            agg.setdefault((r["key"], f_), []).append(r[f"frame_{f_}"])
    print("\n| cle | A | B | C |")
    print("|---|---|---|---|")
    for k in ("last1", "content", "bag", "lastslot", "learned"):
        cells = [f"{np.mean(agg[(k, f_)]):.2f} ± {np.std(agg[(k, f_)]):.2f}" for f_ in "ABC"]
        print(f"| {k} | " + " | ".join(cells) + " |")
    (OUT / "r2_keys.json").write_text(json.dumps(
        {f"{k}|{f_}": [round(float(np.mean(v)), 4), round(float(np.std(v)), 4)]
         for (k, f_), v in agg.items()}, indent=2))


if __name__ == "__main__":
    main()
