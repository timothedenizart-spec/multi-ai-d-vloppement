"""Statistiques de gradients exactes sans allocations inutiles.

Reproduit au bit pres grad_stats de phase1_train.py :
  norme = sqrt(somme en float64 des sommes float32 des carres par tenseur)
  elements_non_nuls = nombre d'elements != 0
  numel = nombre total d'elements
La version d'origine fait (g != 0).sum() (allocation booleenne) et
g.float().pow(2).sum() (allocation d'un carre) sur chaque tenseur.  Ici
count_nonzero et sum(g*g) donnent exactement les memes entiers et le meme
float32 avant conversion en float64 (verifie par test).
"""
from __future__ import annotations

import sys

import torch


def grad_stats_fast(params: list[torch.nn.Parameter]) -> dict:
    total_numel = 0
    nonzero = 0
    sq = 0.0
    n_with_grad = 0
    for p in params:
        total_numel += p.numel()
        if p.grad is None:
            continue
        n_with_grad += 1
        g = p.grad.detach()
        nonzero += int(torch.count_nonzero(g))
        sq += float(torch.sum(g * g))
    return {"numel": total_numel, "tenseurs_avec_grad": n_with_grad,
            "elements_non_nuls": nonzero, "norme": float(sq ** 0.5)}


def activer_stats():
    main = sys.modules.get("__main__")
    if main is not None and hasattr(main, "grad_stats") and hasattr(main, "make_optimizers"):
        cible = main
    else:
        import phase1_train as cible  # type: ignore
    orig = cible.grad_stats
    cible.grad_stats = grad_stats_fast

    def restaurer():
        cible.grad_stats = orig

    return restaurer
