"""Familles (b) décision et (c) robustesse — version 2, comparaison de vraisemblance.

Aucune tête n'est entraînée : on compare la perte du modèle sur des candidats.
Deux mesures, sur le texte NATUREL de validation (le test reste pour le rapport final) :

1. deux continuations (vraie / tirée d'une autre fenêtre) → exactitude ; hasard 0,500 ;
2. rappel différé : mot-clé donné au début, retrouvé parmi 4 candidats 50 à 300 tokens
   plus loin → exactitude ; hasard 0,250.

Robustesse : la mesure (1) est refaite avec bruit sur les tokens du contexte,
troncature du début, contexte court (24 tokens) et contexte long (96 tokens).

  python3 -m experiments.decision --arm read4 --seed 1234

Écrit results/decision_r2.csv et results/robustness_r2.csv.
"""

from __future__ import annotations

import argparse
import os
import random
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pulse_lnn.decision_task import (
    build_continuation_pairs,
    build_deferred_recall,
    score_continuation,
    score_recall,
)
from pulse_lnn.model import TinyLM, ModelConfig  # noqa: E402
from pulse_lnn.tokenizer import BPETokenizer  # noqa: E402
from pulse_lnn.utils import append_csv  # noqa: E402

N_PAIRS = 400
N_RECALL = 300


def run_pairs(model, pairs) -> tuple[float, float]:
    """(exactitude, perte moyenne de la vraie / de la fausse continuation)."""
    good, lt, lf = 0, 0.0, 0.0
    for ex in pairs:
        a, b = score_continuation(model, ex)
        lt += a
        lf += b
        good += int(a < b)
    n = len(pairs)
    return good / n, lt / n, lf / n


def run_recall(model, exs) -> float:
    good = 0
    for ex in exs:
        losses = score_recall(model, ex)
        good += int(min(range(4), key=lambda i: losses[i]) == ex.target_idx)
    return good / len(exs)


def perturb_contexts(pairs, kind: str, seed: int, V: int) -> list:
    rng = random.Random(seed)
    out = []
    for ex in pairs:
        ctx = list(ex.ctx)
        if kind == "noise15":
            ctx = [rng.randrange(V) if rng.random() < 0.15 else t for t in ctx]
        elif kind == "trunc30":
            ctx = ctx[int(round(0.30 * len(ctx))):]
        elif kind == "short":
            ctx = ctx[-24:]
        elif kind == "long":
            ctx = ctx * 2
        out.append(type(ex)(ctx=ctx, true_cont=ex.true_cont, false_cont=ex.false_cont))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--suffix", default="_r2", help="suffixe des CSV de sortie")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    data_dir = "data/corpus"
    tok = BPETokenizer.load(os.path.join(data_dir, "bpe.json"))
    ck = torch.load(f"results/ckpt/{args.arm}_s{args.seed}.pt", weights_only=False)
    model = TinyLM(ModelConfig(**ck["cfg"]))
    model.load_state_dict(ck["state"])
    model.eval()

    with open(os.path.join(data_dir, "val.txt"), encoding="utf-8") as f:
        val_tokens = torch.tensor(tok.encode(f.read()), dtype=torch.long)

    pairs = build_continuation_pairs(val_tokens, N_PAIRS, seed=500 + args.seed)
    recall = build_deferred_recall(val_tokens, N_RECALL, seed=600 + args.seed)

    acc, lt, lf = run_pairs(model, pairs)
    acc_recall = run_recall(model, recall)
    res = {"clean": acc}
    for kind in ("noise15", "trunc30", "short", "long"):
        res[kind] = run_pairs(model, perturb_contexts(pairs, kind, 7, tok.vocab_size))[0]

    degr = lambda a: round(100 * (acc - a) / acc, 2) if acc else 0.0
    append_csv(f"results/decision{args.suffix}.csv", {
        "arm": args.arm, "seed": args.seed,
        "params": sum(p.numel() for p in model.parameters()),
        "acc_pair": round(acc, 4), "fpr_pair": round(1 - acc, 4),
        "loss_true": round(lt, 4), "loss_false": round(lf, 4),
        "acc_recall4": round(acc_recall, 4), "chance_recall4": 0.25,
        "acc_pair_noise15": round(res["noise15"], 4),
        "acc_pair_trunc30": round(res["trunc30"], 4),
        "acc_pair_short": round(res["short"], 4),
        "acc_pair_long": round(res["long"], 4),
    })
    append_csv(f"results/robustness{args.suffix}.csv", {
        "arm": args.arm, "seed": args.seed, "acc_clean": round(acc, 4),
        "acc_noise15": round(res["noise15"], 4), "degr_noise15_pct": degr(res["noise15"]),
        "acc_trunc30": round(res["trunc30"], 4), "degr_trunc30_pct": degr(res["trunc30"]),
        "acc_ctx_short": round(res["short"], 4), "degr_ctx_short_pct": degr(res["short"]),
        "acc_ctx_long": round(res["long"], 4), "degr_ctx_long_pct": degr(res["long"]),
    })
    print(f"[{args.arm} s{args.seed}] pair acc {acc:.4f} recall4 {acc_recall:.4f} | "
          f"noise {res['noise15']:.4f} trunc {res['trunc30']:.4f} "
          f"short {res['short']:.4f} long {res['long']:.4f}", flush=True)


if __name__ == "__main__":
    main()
