#!/usr/bin/env python3
"""Experience 3 — une regle nouvelle vue UNE fois, puis 50 contextes neufs.

Regle : le sujet invente "snew" se construit toujours avec le verbe invente
"vnew". Presentee une seule fois par le magasin (et une passe de gradient pour
le bras sans magasin).

Deux cadres de test (50 phrases chacun) :
  A : [snew] vnew oK p1 l1 .        meme forme de surface que l'exemple
  B : aK [snew] vnew o1 p1 l1 .     un adjectif s'intercale avant le sujet

Mesure : taux de transfert = part des 50 phrases ou le verbe predit est "vnew".
"""
import argparse
import csv
import json
import pathlib

import numpy as np
import torch
import torch.nn as nn

import exp2_memory as E

ROOT = pathlib.Path(__file__).resolve().parent
OUT = ROOT / "runs"


class Store:
    """Magasin de motifs : cle de contexte -> distribution de sortie + compteur.
    Aucun gradient. Une ecriture = un exemple."""

    def __init__(self, order=1, keep=3):
        self.order = order
        self.keep = keep
        self.table = {}

    def key(self, ctx):
        ctx = tuple(int(x) for x in ctx)
        return ctx[-self.order:] if self.order else ()

    def write(self, ctx, target, weight=1.0):
        d = self.table.setdefault(self.key(ctx), {})
        d[target] = d.get(target, 0.0) + weight

    def read(self, ctx):
        d = self.table.get(self.key(ctx))
        if not d:
            return None
        tot = sum(d.values())
        best = max(d, key=d.get)
        return best, d[best] / tot, tot

    def n_entries(self):
        return len(self.table)

    def dump(self, words, limit=12):
        lines = []
        for key, d in list(self.table.items())[:limit]:
            tot = sum(d.values())
            outs = ", ".join(f"{(words[t] if t < len(words) else t)} {c/tot:.2f} (n={int(c)})"
                             for t, c in sorted(d.items(), key=lambda kv: -kv[1])[:3])
            ktxt = " ".join(words[x] if x < len(words) else str(x) for x in key) if key else "<debut>"
            lines.append(f"  [{ktxt}] -> {outs}  |  total={int(tot)}")
        return "\n".join(lines)


def probe(lang, seed=0, n=50):
    rng = np.random.default_rng(seed)
    A, B = [], []
    for _ in range(n):
        o = E.OFF["O"] + int(rng.integers(0, E.O))
        p = E.OFF["P"] + int(rng.integers(0, E.P))
        l = E.OFF["L"] + int(rng.integers(0, E.L))
        a = E.OFF["A"] + int(rng.integers(0, E.A))
        A.append([lang.BOS, lang.NEWS, lang.NEWV, o, p, l, lang.EOS])
        B.append([lang.BOS, a, lang.NEWS, lang.NEWV, o, p, l, lang.EOS])
    return A, B


def transfer_gru(gru, seqs):
    ok = 0
    with torch.no_grad():
        for seq in seqs:
            lg, _ = gru(torch.tensor([seq[:-1]]))
            pred = lg[0].argmax(-1).numpy()
            vpos = seq.index(E.Lang.NEWV)
            ok += int(pred[vpos - 1] == seq[vpos])
    return ok / len(seqs)


def transfer_store(store, seqs):
    ok = 0
    for seq in seqs:
        vpos = seq.index(E.Lang.NEWV)
        r = store.read(seq[:vpos])
        ok += int(r is not None and r[0] == seq[vpos])
    return ok / len(seqs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--train-size", type=int, default=3000)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    lang = E.Lang(0)
    words = lang.words + ["<BOS>", "<EOS>", "snew", "vnew"]
    A, B = probe(lang)
    example = [lang.BOS, lang.NEWS, lang.NEWV, E.OFF["O"], E.OFF["P"], E.OFF["L"], lang.EOS]
    rows = []
    for seed in [int(x) for x in args.seeds.split(",")]:
        train = lang.corpus(args.train_size, seed * 77 + 1)
        torch.manual_seed(seed)
        gru = E.WordGRU(E.Lang.N)
        opt = torch.optim.AdamW(gru.parameters(), lr=3e-3)
        for i in range(0, len(train) - 32, 32):
            chunk = train[i:i + 32]
            x, y = E.batch_tensors(chunk)
            lg, _ = gru(x)
            loss = nn.functional.cross_entropy(lg.reshape(-1, E.Lang.N), y.reshape(-1),
                                              ignore_index=-100)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(gru.parameters(), 1.0)
            opt.step()
        # --- bras sans magasin : l'exemple unique, puis 10 pas de gradient
        for n_steps in (1, 10, 50):
            for _ in range(n_steps):
                lg, _ = gru(torch.tensor([example[:-1]]))
                loss = nn.functional.cross_entropy(lg.reshape(-1, E.Lang.N),
                                                   torch.tensor([example[1:]])[0])
                opt.zero_grad(); loss.backward(); opt.step()
            rows.append({"seed": seed, "arm": f"gradient_{n_steps}pas", "frame": "A",
                         "transfer": round(transfer_gru(gru, A), 3)})
            rows.append({"seed": seed, "arm": f"gradient_{n_steps}pas", "frame": "B",
                         "transfer": round(transfer_gru(gru, B), 3)})
        # --- bras avec magasin symbolique
        for order in (1, 2, 3):
            st = Store(order)
            for seq in train[:500]:        # memoire du corpus, une passe, sans gradient
                for i in range(1, len(seq)):
                    st.write(seq[:i], seq[i])
            for i in range(1, len(example)):      # LA regle, une seule fois
                st.write(example[:i], example[i])
            rows.append({"seed": seed, "arm": f"store{order}", "frame": "A",
                         "transfer": round(transfer_store(st, A), 3)})
            rows.append({"seed": seed, "arm": f"store{order}", "frame": "B",
                         "transfer": round(transfer_store(st, B), 3)})
            if seed == 0:
                (OUT / f"exp3_store_k{order}.txt").write_text(
                    f"magasin k={order}, {st.n_entries()} entrees, extrait lisible\n"
                    + st.dump(words, limit=40) + "\n")
                if order == 1:
                    print(st.dump(words, limit=6), flush=True)
    with open(OUT / "exp3_oneshot.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    agg = {}
    for r in rows:
        agg.setdefault(f"{r['arm']}|{r['frame']}", []).append(r["transfer"])
    out = {k: round(float(np.mean(v)), 3) for k, v in agg.items()}
    print(json.dumps(out, indent=1))
    (OUT / "exp3_summary.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
