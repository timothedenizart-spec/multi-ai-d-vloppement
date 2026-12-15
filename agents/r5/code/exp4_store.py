#!/usr/bin/env python3
"""Experience 4 — magasin symbolique imprimable et sa contribution exacte a la perte.

Le magasin stocke des motifs (cle = mots de contexte, distribution de sortie,
compteur de confiance) construits sur TRAIN en une passe, sans gradient.
Contribution mesuree au niveau du MOT, deux bases de comparaison :

    P(mot) = lam * P_modele(mot) + (1-lam) * P_magasin(mot)
    P_modele(mot) = produit des p_modele(octet) du mot
    P_magasin(mot) = compte(mot | cle) / total(cle) si mot dans le top-k, sinon 0

Bases : modele frais (0 s d'entrainement) et modele de 10 min (graine 0).
La perte est exacte ; bpc equivalent = bits/mot / (octets par mot).
"""
import argparse
import json
import pathlib

import numpy as np
import torch

import common as C
import exp1_cache as X

ROOT = pathlib.Path(__file__).resolve().parent
OUT = ROOT / "runs"
LAMS = (0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99, 1.0)


def is_letter_bytes(v):
    return (v >= 65) & (v <= 90) | (v >= 97) & (v <= 122) | (v >= 128)


def words_of(v):
    m = is_letter_bytes(v)
    dm = np.diff(np.r_[0, m.astype(np.int8), 0])
    starts = np.where(dm == 1)[0]
    ends = np.where(dm == -1)[0]
    return [(int(s), int(e), bytes(v[s:e])) for s, e in zip(starts, ends)]


class WordStore:
    def __init__(self, order=1, keep=5, min_count=3):
        self.order, self.keep, self.min_count = order, keep, min_count
        self.table = {}

    def build(self, v):
        ws = words_of(v)
        for i in range(self.order, len(ws)):
            key = tuple(ws[j][2] for j in range(i - self.order, i))
            nxt = ws[i][2]
            d = self.table.setdefault(key, {})
            d[nxt] = d.get(nxt, 0) + 1
        pruned = {}
        for key, d in self.table.items():
            tot = sum(d.values())
            if tot < self.min_count:
                continue
            top = sorted(d.items(), key=lambda kv: -kv[1])[:self.keep]
            pruned[key] = (dict(top), tot)
        self.table = pruned

    def n_entries(self):
        return len(self.table)

    def dump(self, limit=25):
        lines = []
        for key, (d, tot) in list(self.table.items())[:limit]:
            ktxt = " ".join(k.decode("utf-8", "replace") for k in key)
            outs = ", ".join(f"{w.decode('utf-8', 'replace')} {c/tot:.2f} (n={c})"
                             for w, c in sorted(d.items(), key=lambda kv: -kv[1])[:3])
            lines.append(f"  [{ktxt}] -> {outs}   total={tot}")
        return "\n".join(lines)


def score(v, p_model, store, lam, min_count=0):
    """bits/mot moyen ; min_count>0 = seulement les motifs a compteur eleve."""
    ws = words_of(v)
    bits = 0.0
    n = chars = covered = correct = 0
    for i in range(store.order, len(ws)):
        s, e, w = ws[i]
        if e >= len(p_model) or np.isnan(p_model[s:e]).any():
            continue
        ctx = tuple(ws[j][2] for j in range(i - store.order, i))
        entry = store.table.get(ctx)
        if min_count > 0 and (entry is None or entry[1] < min_count):
            continue
        pm = float(np.prod(p_model[s:e]))
        ps = (entry[0].get(w, 0) / entry[1]) if entry else 0.0
        bits += -np.log2(max(lam * pm + (1 - lam) * ps, 1e-12))
        n += 1
        chars += e - s
        if entry is not None:
            covered += 1
            correct += int(max(entry[0], key=entry[0].get) == w)
    return {"bits_per_word": bits / max(1, n), "n": n, "coverage": covered / max(1, n),
            "top1": correct / max(1, covered), "chars_per_word": chars / max(1, n)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--keep", type=int, default=5)
    ap.add_argument("--min-count", type=int, default=3)
    ap.add_argument("--conf", type=int, default=10)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    sets = {k: X.load(k) for k in ("train", "tune", "val", "shift", "unseen")}
    models = {}
    torch.manual_seed(12345)
    models["frais"] = C.ByteGRU(32, 128)
    m = C.ByteGRU(32, 128)
    m.load_state_dict(torch.load(OUT / f"seed{args.seed}.pt"))
    models["10min"] = m
    out = {}
    for order in (1, 2):
        st = WordStore(order=order, keep=args.keep, min_count=args.min_count)
        st.build(sets["train"])
        print(f"magasin ordre {order} : {st.n_entries()} motifs, top-{args.keep}, "
              f"compte >= {args.min_count}", flush=True)
        if order == 1:
            (OUT / "exp4_store_lisible.txt").write_text(
                f"magasin symbolique, ordre 1, {st.n_entries()} motifs, top-{args.keep}, "
                f"compte >= {args.min_count}\ncle = mot precedent | sortie proba (n=compte) "
                f"| total\n" + st.dump(60) + "\n")
            print(st.dump(8), flush=True)
        for base, model in models.items():
            probs = {}
            for name in ("tune", "val", "shift", "unseen"):
                if name not in probs:
                    probs[name] = C.eval_probs(model, sets[name], seq=64, batch=64)
            s_tune = {l: score(sets["tune"], probs["tune"], st, l)["bits_per_word"] for l in LAMS}
            lam = min(LAMS, key=lambda l: s_tune[l])
            out[f"o{order}|{base}"] = {"lam_star": lam}
            for name in ("val", "shift", "unseen"):
                r = {l: score(sets[name], probs[name], st, l) for l in LAMS}
                conf_m = score(sets[name], probs[name], st, 1.0, args.conf)
                conf_b = score(sets[name], probs[name], st, lam, args.conf)
                out[f"o{order}|{base}"][name] = {
                    "bits_modele": round(r[1.0]["bits_per_word"], 4),
                    "bits_melange": round(r[lam]["bits_per_word"], 4),
                    "lam": lam, "coverage": round(r[1.0]["coverage"], 3),
                    "top1": round(r[1.0]["top1"], 3),
                    "bits_modele_conf": round(conf_m["bits_per_word"], 4),
                    "bits_melange_conf": round(conf_b["bits_per_word"], 4),
                    "n_conf": conf_b["n"],
                    "chars_per_word": round(r[1.0]["chars_per_word"], 3),
                }
                print(f"  {order} {base} {name}: modele {r[1.0]['bits_per_word']:.3f} "
                      f"-> {r[lam]['bits_per_word']:.3f} bits/mot (lam={lam}), "
                      f"couverture {r[1.0]['coverage']:.2f}, top1 {r[1.0]['top1']:.2f} | "
                      f"motifs surs: {conf_m['bits_per_word']:.2f} -> "
                      f"{conf_b['bits_per_word']:.2f}", flush=True)
    (OUT / "exp4_store.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
