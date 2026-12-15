"""Pièce 3, point 2 : balayage du taux de rejeu (5 %, 10 %, 25 %) sur Titans + rejeu.

Une graine (1337). La tâche A est apprise une fois ; les trois taux repartent
d'une copie identique (même checkpoint), donc seule la phase B change.

Mesure : chute de bpc sur A, bits/token et exactitude sur B, ms par pas de B,
taille du tampon.

Usage : python -m bench.replay_rate   -> results/replay_taux.csv
"""
from __future__ import annotations

import argparse
import copy
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bench.common import data, eval_bpc, write_csv  # noqa: E402
from bench.retention3 import eval_B, phase_B, train_A  # noqa: E402
from pulse.assoc_data import VOCAB as VOCAB_B  # noqa: E402
from pulse.model import build, count_params  # noqa: E402
from pulse.remedies import ReplayBuffer  # noqa: E402
from pulse.task_c import VOCAB_C  # noqa: E402
from pulse.train import set_seed  # noqa: E402

RATES = (0.05, 0.10, 0.25)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--out", default="results/replay_taux.csv")
    a = ap.parse_args()
    tr, va, te, nch = data(".")
    vocab = max(int(max(tr.max(), va.max(), te.max())) + 1, VOCAB_B, VOCAB_C)

    set_seed(a.seed)
    ref = build("titans", vocab)
    train_A(ref, tr, a.steps, seed=a.seed)
    bpc0, _ = eval_bpc(ref, va, nch)
    buf = ReplayBuffer(48, 128).fill(tr, __import__("numpy").random.default_rng(a.seed + 1))
    print(f"tampon : {len(buf)} fenêtres de {buf.T + 1} tokens, "
          f"{sum(w.nbytes for w in buf.data) / 1024:.1f} ko", flush=True)

    rows = []
    for w in RATES:
        model = copy.deepcopy(ref)
        ms = phase_B(model, a.steps, w, buf)
        bpc1, _ = eval_bpc(model, va, nch)
        acc, bits = eval_B(model)
        rows.append([w, a.steps, a.seed, count_params(model), round(bpc0, 4),
                     round(bpc1, 4), round(bpc1 - bpc0, 4), round(acc, 4),
                     round(bits, 4), round(ms * 1000, 1),
                     round(sum(x.nbytes for x in buf.data) / 1024, 1)])
        print(f"rejeu {int(w * 100):2d}%  chute={bpc1 - bpc0:+.4f} accB={acc:.3f} "
              f"bitsB={bits:.4f} {ms * 1000:.1f} ms/pas", flush=True)
    write_csv(a.out, ["taux", "pas", "graine", "params", "bpc_A_avant", "bpc_A_apres",
                      "chute_A", "acc_B", "bits_B", "ms_par_pas", "tampon_ko"], rows)


if __name__ == "__main__":
    main()
