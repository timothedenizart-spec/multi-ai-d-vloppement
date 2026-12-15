#!/usr/bin/env python3
"""Experience 5 — le piege : quelle part du gain est de la memorisation ?

Quatre controles, sur les 3 modeles de l'experience 1 :
  1. cache honnete (comptes de TRAIN) : gain reel sur un texte jamais vu
  2. cache construit sur le TEXTE DE TEST lui-meme (leave-one-out : le compte de
     la position courante est retire) -> borne de la memorisation du corpus
  3. LEAK (suite du livre de TRAIN) vs VAL/SHIFT/UNSEEN (livres jamais vus) :
     ecart = memorisation du livre
  4. couverture des 5-grammes de TRAIN et auto-repetition dans le test
"""
import json
import pathlib

import numpy as np
import torch

import common as C
import exp1_cache as X

ROOT = pathlib.Path(__file__).resolve().parent
OUT = ROOT / "runs"
SETS = ("val", "shift", "leak", "unseen")
LAMS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)


def self_repeat_mask(v, k=4):
    seen = set()
    mask = np.zeros(len(v), dtype=bool)
    for i in range(len(v)):
        if i >= k - 1:
            key = bytes(v[i - k + 1:i + 1])
            if key in seen:
                mask[i] = True
            seen.add(key)
    return mask


def loo_probs(cache, v, order=5, alpha=1.0):
    """Cache construit sur v lui-meme, mais sans compter la position courante."""
    p = cache.p1[v].astype(np.float64).copy()
    for k in range(2, order + 1):
        m = len(v) - k + 1
        joint = C.pack_keys(v, k)[:m]
        ctx = C.pack_keys(v, k - 1)[:m]
        nj = np.maximum(cache.lookup(k, joint) - 1.0, 0.0)
        nc = np.maximum(cache.lookup(k - 1, ctx) - 1.0, 0.0)
        lo = k - 1
        p[lo:lo + m] = (nj + alpha * p[lo:lo + m]) / (nc + alpha)
    return p


def main():
    sets = {k: X.load(k) for k in ("train", "tune") + SETS}
    z = np.load(OUT / "cache_probs.npz")
    cache = C.NGramCache(sets["train"], max_order=5)
    results = {}
    for seed in (0, 1, 2):
        model = C.ByteGRU(32, 128)
        model.load_state_dict(torch.load(OUT / f"seed{seed}.pt"))
        pt = C.eval_probs(model, sets["tune"], seq=64, batch=64)
        _, order, lam = min((C.bpc_blend(pt, z[f"tune_{o}"], l), o, l)
                            for o in (2, 3, 4, 5) for l in LAMS)
        row = {"seed": seed, "order": order, "lam": round(lam, 2)}
        for name in SETS:
            v = sets[name]
            pm = C.eval_probs(model, v, seq=64, batch=64)
            pc = z[f"{name}_{order}"]
            pself = loo_probs(C.NGramCache(v, max_order=5), v)
            rep = self_repeat_mask(v, 4)
            cov = cache.lookup(5, C.pack_keys(v, 5))
            cov_mask = np.zeros(len(v), dtype=bool)
            cov_mask[4:4 + len(cov)] = cov > 0
            m = ~np.isnan(pm)
            row[name] = {
                "bpc_modele": round(C.bpc_from_p(pm), 4),
                "bpc_cache_train": round(C.bpc_from_p(pc), 4),
                "bpc_melange": round(C.bpc_blend(pm, pc, lam), 4),
                "gain_cache": round(C.bpc_from_p(pm) - C.bpc_blend(pm, pc, lam), 4),
                "bpc_cache_self": round(C.bpc_from_p(pself), 4),
                "bpc_melange_self": round(C.bpc_blend(pm, pself, lam), 4),
                "bpc_melange_self_oracle": round(min(C.bpc_blend(pm, pself, l)
                                                    for l in LAMS), 4),
                "couverture_5gram": round(float(cov_mask[m].mean()), 3),
                "part_auto_repet": round(float(rep[m].mean()), 3),
                "bpc_modele_couvert": round(C.bpc_from_p(np.where(cov_mask, pm, np.nan)), 4),
                "bpc_modele_non_couvert": round(C.bpc_from_p(np.where(~cov_mask, pm, np.nan)), 4),
                "meme_livre_que_train": name == "leak",
            }
            print(f"graine {seed} {name}: modele {row[name]['bpc_modele']:.3f} "
                  f"cache {row[name]['bpc_cache_train']:.3f} melange "
                  f"{row[name]['bpc_melange']:.3f} | self {row[name]['bpc_cache_self']:.3f} "
                  f"| couv {row[name]['couverture_5gram']:.2f}", flush=True)
        results[str(seed)] = row
    (OUT / "exp5_trap.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
