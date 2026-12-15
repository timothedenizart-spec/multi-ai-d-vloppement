"""Tâche de décision, version 2 : comparaison de vraisemblance, sans tête entraînée.

Deux mesures construites sur du texte naturel :

1. `build_continuation_pairs` — deux continuations, une vraie et une fausse. Le modèle
   doit préférer la vraie (perte moyenne par token la plus basse). Hasard = 0,500.
2. `build_deferred_recall` — un mot-clé est donné au début du contexte ; 50 à 300
   tokens plus loin, le modèle doit retrouver ce mot parmi 4 candidats (1 cible +
   3 distracteurs tirés selon la fréquence du corpus). Hasard = 0,250.

Aucune tête n'est entraînée : seulement des passes avant. Les deux tâches dépendent de
l'état récurrent du modèle, donc elles testent la mémoire (courte et longue).
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import torch


@dataclass
class PairExample:
    ctx: list[int]
    true_cont: list[int]
    false_cont: list[int]


@dataclass
class RecallExample:
    ctx: list[int]          # contexte (mot-clé inclus au début)
    pos: int                # index dans ctx de la position à prédire
    candidates: list[int]   # 4 candidats, ordre mélangé
    target_idx: int         # position de la cible dans `candidates`


def _windows(tokens: torch.Tensor, length: int, stride: int) -> list[torch.Tensor]:
    return [tokens[i:i + length] for i in range(0, max(1, len(tokens) - length), stride)]


def build_continuation_pairs(tokens: torch.Tensor, n: int, seed: int,
                             ctx_len: int = 48, cont_len: int = 16) -> list[PairExample]:
    rng = random.Random(seed)
    wins = _windows(tokens, ctx_len + cont_len + 1, ctx_len)
    rng.shuffle(wins)
    wins = wins[: max(n + 1, 2)]
    out = []
    for i in range(min(n, len(wins) - 1)):
        a = wins[i]
        b = wins[(i + 1) % len(wins)]  # fenêtre distante → continuation fausse
        out.append(PairExample(ctx=a[:ctx_len].tolist(),
                               true_cont=a[ctx_len:ctx_len + cont_len].tolist(),
                               false_cont=b[ctx_len:ctx_len + cont_len].tolist()))
    return out


def build_deferred_recall(tokens: torch.Tensor, n: int, seed: int,
                          min_dist: int = 50, max_dist: int = 300,
                          max_ctx: int = 360) -> list[RecallExample]:
    rng = random.Random(seed)
    V = int(tokens.max()) + 1
    # distribution univariée grossière pour des distracteurs plausibles
    counts = torch.bincount(tokens[:200_000], minlength=V).float()
    common = torch.topk(counts, min(400, V)).indices.tolist()
    out = []
    for _ in range(n):
        start = rng.randint(0, max(1, len(tokens) - max_ctx - 2))
        seg = tokens[start:start + max_ctx].tolist()
        if len(seg) < min_dist + 4:
            continue
        dist = rng.randint(min_dist, min(max_dist, len(seg) - 2))
        kw = seg[0]
        pos = min(dist, len(seg) - 1)
        used = {kw}
        cands = [kw]
        while len(cands) < 4:
            c = rng.choice(common)
            if c not in used:
                used.add(c)
                cands.append(c)
        # mélange des positions de candidats : la cible n'est pas toujours en tête
        order = list(range(4))
        rng.shuffle(order)
        shuffled = [cands[i] for i in order]
        out.append(RecallExample(ctx=seg, pos=pos, candidates=shuffled,
                                 target_idx=order.index(0)))
    return out


@torch.no_grad()
def score_continuation(model, ex: PairExample, batch: int = 16) -> tuple[float, float]:
    """Perte moyenne par token de chaque continuation, conditionnée par le contexte."""
    rows = [(ex.ctx + ex.true_cont, len(ex.ctx), len(ex.true_cont)),
            (ex.ctx + ex.false_cont, len(ex.ctx), len(ex.false_cont))]
    L = max(len(r[0]) for r in rows)
    x = torch.zeros(len(rows), L, dtype=torch.long)
    for j, (ids, _, _) in enumerate(rows):
        x[j, :len(ids)] = torch.tensor(ids)
    logits = model(x)
    logp = torch.log_softmax(logits, dim=-1)
    losses = []
    for j, (ids, c0, cl) in enumerate(rows):
        tgt = torch.tensor(ids[c0:c0 + cl])
        lp = logp[j, c0 - 1:c0 - 1 + len(tgt)]
        losses.append(float(-lp[torch.arange(len(tgt)), tgt].mean()))
    return losses[0], losses[1]


@torch.no_grad()
def score_recall(model, ex: RecallExample) -> list[float]:
    """Perte du modèle sur chaque candidat à la position `pos` (cible et distracteurs)."""
    ids = ex.ctx[:ex.pos + 1]
    x = torch.tensor(ids).unsqueeze(0)
    logits = model(x)
    logp = torch.log_softmax(logits[0, ex.pos - 1], dim=-1)
    return [float(-logp[c]) for c in ex.candidates]
