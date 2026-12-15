"""Famille b) : bits par caractère (val/test) + rappel de contexte long.

Usage : python -m bench.lang [--steps 400]
"""
from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bench.common import data, eval_bpc, recall_report, train_lm, write_csv  # noqa: E402
from pulse.model import count_params  # noqa: E402

ARMS = ["base", "titans", "ttt", "both"]
BUCKETS = ((1, 16), (17, 49), (50, 120), (121, 10 ** 9))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--T", type=int, default=128)
    ap.add_argument("--B", type=int, default=16)
    ap.add_argument("--out", default="results/langue.csv")
    a = ap.parse_args()

    tr, va, te, nch = data(".")
    vocab = int(max(tr.max(), va.max(), te.max())) + 1
    rows, detail = [], {}
    for arm in ARMS:
        t0 = time.time()
        model, hist, train_s = train_lm(arm, tr, steps=a.steps, T=a.T, B=a.B,
                                        seed=a.seed, vocab=vocab)
        bpc_va, nll_va = eval_bpc(model, va, nch, T=a.T, B=a.B)
        bpc_te, _ = eval_bpc(model, te, nch, T=a.T, B=a.B)
        rec = recall_report(model, va, T=a.T, B=a.B, buckets=BUCKETS)
        r = [round(rec[b][0], 4) if rec[b][1] else "" for b in BUCKETS]
        cnt = [rec[b][1] for b in BUCKETS]
        rows.append([arm, count_params(model), a.steps, a.seed, a.T, a.B,
                     round(bpc_va, 4), round(bpc_te, 4)] + r + cnt +
                    [round(train_s, 1)])
        detail[arm] = (bpc_va, bpc_te, r, hist[-1][1] if hist else None)
        print(f"{arm:8s} params={count_params(model):7d} bpc_val={bpc_va:.4f} "
              f"bpc_test={bpc_te:.4f} rappel={r} n={cnt} ({train_s:.0f}s)", flush=True)
    write_csv(a.out, ["bras", "params", "pas", "graine", "T", "B", "bpc_val", "bpc_test",
                      "rappel_1_16", "rappel_17_49", "rappel_50_120", "rappel_121_plus",
                      "n_1_16", "n_17_49", "n_50_120", "n_121_plus", "secondes_train"],
              rows)


if __name__ == "__main__":
    main()
