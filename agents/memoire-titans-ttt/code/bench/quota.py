"""Pièce 4 : quota de rejeu fixe par tâche, suite A → B → C, 3 graines.

Bras :
  - ``rejeu10``     : référence, exactement la dose de la pièce 3
                      (3 séquences de A pendant B ; 2 de A + 2 de B pendant C) ;
  - ``quota``       : quota fixe, 3 séquences par tâche vue à chaque pas
                      (3 de A pendant B ; 3 de A + 3 de B pendant C) ;
  - ``quota_titans``: même quota, socle Titans.

Poids : perte = moyenne pondérée par le nombre de séquences.
  référence : 0,9 · L_courante + 0,05 · L_A + 0,05 · L_B (formule de la pièce 3) ;
  quota     : (32 · L_courante + 3 · L_A + 3 · L_B) / 38.

Usage : python -m bench.quota   -> results/quota.csv
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bench.common import data, eval_bpc, write_csv  # noqa: E402
from bench.retention3 import eval_B, eval_C, phase_B, phase_C, train_A  # noqa: E402
from pulse.assoc_data import VOCAB as VOCAB_B, make_batch  # noqa: E402
from pulse.model import build, count_params  # noqa: E402
from pulse.remedies import QuotaReplay, ReplayBuffer  # noqa: E402
from pulse.task_c import VOCAB_C, make_count_batch  # noqa: E402
from pulse.train import batch_from, set_seed  # noqa: E402

ARMS = {
    "rejeu10": ("base", "ref", 2),
    "quota": ("base", "quota", 3),
    "quota_titans": ("titans", "quota", 3),
}


def phase_C_policy(model, steps, mode, q, bufA, bufB, batch=32, lr=5e-3, seed=5151):
    """Phase C avec la politique de rejeu demandée (référence ou quota)."""
    model.train()
    gen = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    times = []
    for _ in range(steps):
        t0 = time.perf_counter()
        x, y, m = make_count_batch(gen, batch)
        xb, yb, mb = torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(m)
        logits, _ = model(xb)
        loss = F.cross_entropy(logits[mb], yb[mb])
        if mode == "ref":
            k = max(1, int(round(0.10 * batch / 2)))
            xa, ya = bufA.sample(k, gen)
            la, _ = model(xa)
            loss_a = F.cross_entropy(la.reshape(-1, la.shape[-1]), ya.reshape(-1))
            xc, yc, mc = bufB.sample(k, gen)
            lb, _ = model(torch.from_numpy(xc))
            loss_b = F.cross_entropy(lb[torch.from_numpy(mc)],
                                     torch.from_numpy(yc)[torch.from_numpy(mc)])
            loss = 0.9 * loss + 0.05 * loss_a + 0.05 * loss_b
        else:
            xa, ya = bufA.sample(q, gen)
            la, _ = model(xa)
            loss_a = F.cross_entropy(la.reshape(-1, la.shape[-1]), ya.reshape(-1))
            xc, yc, mc = bufB.sample(q, gen)
            lb, _ = model(torch.from_numpy(xc))
            loss_b = F.cross_entropy(lb[torch.from_numpy(mc)],
                                     torch.from_numpy(yc)[torch.from_numpy(mc)])
            loss = (batch * loss + q * loss_a + q * loss_b) / (batch + 2 * q)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        times.append(time.perf_counter() - t0)
    times.sort()
    return times[len(times) // 2]


def run_arm(arm: str, tr, va, nch, vocab: int, steps: int, seed: int):
    model_name, mode, q = ARMS[arm]
    set_seed(seed)
    model = build(model_name, vocab)
    t0 = time.time()
    train_A(model, tr, steps, seed=seed)
    bpc_A0, _ = eval_bpc(model, va, nch)

    bufA = ReplayBuffer(48, 128).fill(tr, np.random.default_rng(seed + 1))
    ko_A = sum(w.nbytes for w in bufA.data) / 1024
    ms_B = phase_B(model, steps, 0.10, bufA)
    bpc_A1, _ = eval_bpc(model, va, nch)
    accB1, bitsB1 = eval_B(model)

    bufB_source = QuotaReplay(48, 128).add_episodes("B", np.random.default_rng(seed + 2))
    bufB = bufB_source.ep["B"]
    ko_AB = (ko_A * 1024 + bufB.nbytes) / 1024
    ms_C = phase_C_policy(model, steps, mode, q, bufA, bufB)
    bpc_A2, _ = eval_bpc(model, va, nch)
    accB2, bitsB2 = eval_B(model)
    accC, bitsC = eval_C(model)
    secs = time.time() - t0
    print(f"graine {seed} {arm:13s} A {bpc_A0:.4f}->{bpc_A1:.4f}->{bpc_A2:.4f} | "
          f"B {accB1:.3f}->{accB2:.3f} ({bitsB1:.2f}->{bitsB2:.2f} bit) | "
          f"C {accC:.3f} | tampon {ko_A:.1f}->{ko_AB:.1f} ko | "
          f"{ms_B * 1000:.0f}/{ms_C * 1000:.0f} ms/pas | {secs:.0f}s", flush=True)
    return dict(arm=arm, seed=seed, params=count_params(model), a0=bpc_A0, a1=bpc_A1,
                a2=bpc_A2, b1=accB1, bit1=bitsB1, b2=accB2, bit2=bitsB2,
                c=accC, bitc=bitsC, ko_A=ko_A, ko_AB=ko_AB, ms_B=ms_B * 1000,
                ms_C=ms_C * 1000, secs=secs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1337, 2025, 4242])
    ap.add_argument("--out", default="results/quota.csv")
    a = ap.parse_args()
    tr, va, te, nch = data(".")
    vocab = max(int(max(tr.max(), va.max(), te.max())) + 1, VOCAB_B, VOCAB_C)
    rows = [run_arm(arm, tr, va, nch, vocab, a.steps, seed)
            for seed in a.seeds for arm in ARMS]
    write_csv(a.out, ["bras", "graine", "params", "bpc_A_avant", "bpc_A_apres_B",
                      "bpc_A_final", "acc_B_apres_B", "bits_B_apres_B", "acc_B_final",
                      "bits_B_final", "acc_C_final", "bits_C_final", "tampon_apres_A_ko",
                      "tampon_final_ko", "ms_par_pas_B", "ms_par_pas_C", "secondes"],
              [[r["arm"], r["seed"], r["params"], round(r["a0"], 4), round(r["a1"], 4),
                round(r["a2"], 4), round(r["b1"], 4), round(r["bit1"], 4),
                round(r["b2"], 4), round(r["bit2"], 4), round(r["c"], 4),
                round(r["bitc"], 4), round(r["ko_A"], 1), round(r["ko_AB"], 1),
                round(r["ms_B"], 1), round(r["ms_C"], 1), round(r["secs"], 1)]
               for r in rows])

    def stats(v):
        n = len(v)
        m = sum(v) / n
        sd = (sum((x - m) ** 2 for x in v) / (n - 1)) ** 0.5 if n > 1 else 0.0
        return m, sd

    print("\n--- synthèse (moyenne ± écart entre graines) ---", flush=True)
    for key, label in (("a2", "bpc A final"), ("b2", "exactitude B finale"),
                       ("bit2", "bits B finaux"), ("c", "exactitude C"),
                       ("b1", "exactitude B après B"), ("chuteA", "chute A après C"),
                       ("chuteB", "chute B (après B -> final)")):
        parts = []
        for arm in ARMS:
            v = []
            for r in rows:
                if r["arm"] != arm:
                    continue
                if key == "chuteA":
                    v.append(r["a2"] - r["a0"])
                elif key == "chuteB":
                    v.append(r["b2"] - r["b1"])
                else:
                    v.append(r[key])
            m, sd = stats(v)
            parts.append(f"{arm}={m:.4f}±{sd:.4f}")
        print(f"{label:28s} " + "  ".join(parts), flush=True)

    def val(arm, seed, key):
        r = next(x for x in rows if x["arm"] == arm and x["seed"] == seed)
        if key == "chuteB":
            return r["b2"] - r["b1"]
        return r[key]

    for key in ("b2", "chuteB"):
        ref = [val("rejeu10", s, key) for s in a.seeds]
        for arm in ("quota", "quota_titans"):
            v = [val(arm, s, key) for s in a.seeds]
            d = [x - y for x, y in zip(v, ref)]
            m, sd = stats(d)
            print(f"gain {arm:13s} sur {key:7s} = {m:+.4f} ± {sd:.4f}", flush=True)


if __name__ == "__main__":
    main()
