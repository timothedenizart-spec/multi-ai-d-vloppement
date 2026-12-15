"""Étape 1 : sécuriser le gain de Titans sur 3 graines (socle vs Titans momentum).

Mesure : bpc validation (langue, 600 pas) et rappel associatif à d=100 et d=1000
(1200 pas), pour les graines 1337, 2025, 4242. Le gain ne compte que s'il dépasse
l'écart entre graines.

Usage : python -m bench.seeds   -> results/graines.csv
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bench.assoc import evaluate, train_arm  # noqa: E402
from bench.common import data, eval_bpc, train_lm, write_csv  # noqa: E402
from pulse.model import count_params  # noqa: E402

SEEDS = (1337, 2025, 4242)
ARMS = ("base", "titans")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang_steps", type=int, default=600)
    ap.add_argument("--assoc_steps", type=int, default=1200)
    ap.add_argument("--out", default="results/graines.csv")
    a = ap.parse_args()

    tr, va, te, nch = data(".")
    vocab = int(max(tr.max(), va.max(), te.max())) + 1
    rows = []
    for seed in SEEDS:
        for arm in ARMS:
            model, _, _ = train_lm(arm, tr, steps=a.lang_steps, seed=seed, vocab=vocab)
            bpc, _ = eval_bpc(model, va, nch)
            amodel, _, _ = train_arm(arm, a.assoc_steps, seed=seed)
            d100 = evaluate(amodel, 100)
            d1000 = evaluate(amodel, 1000)
            rows.append([seed, arm, count_params(model), round(bpc, 4),
                         round(d100, 4), round(d1000, 4)])
            print(f"graine {seed} {arm:7s} bpc_val={bpc:.4f} d100={d100:.3f} "
                  f"d1000={d1000:.3f}", flush=True)
    write_csv(a.out, ["graine", "bras", "params", "bpc_val", "acc_d100", "acc_d1000"], rows)

    # moyenne ± écart-type (ddof=1) et gain apparié par graine
    for metric, ix in (("bpc_val", 3), ("acc_d1000", 5), ("acc_d100", 4)):
        vals = {arm: [float(r[ix]) for r in rows if r[1] == arm] for arm in ARMS}
        diffs = [t - b for b, t in zip(vals["base"], vals["titans"])]
        m = lambda v: sum(v) / len(v)  # noqa: E731
        sd = lambda v: (sum((x - m(v)) ** 2 for x in v) / (len(v) - 1)) ** 0.5  # noqa: E731
        print(f"{metric}: base={m(vals['base']):.4f}±{sd(vals['base']):.4f} "
              f"titans={m(vals['titans']):.4f}±{sd(vals['titans']):.4f} "
              f"gain={m(diffs):+.4f}±{sd(diffs):.4f}", flush=True)


if __name__ == "__main__":
    main()
