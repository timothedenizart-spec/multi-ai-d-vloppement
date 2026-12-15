"""Pièce 3 : rétention sur 3 graines et sur 3 tâches.

Suite A → B → C. Mesures :
  - chute de bpc sur A après B (point 1) puis après C (point 3) ;
  - bits/token et exactitude sur B après B puis après C ;
  - exactitude sur C.

Bras : socle (aucun remède), rejeu 10 % (socle + rejeu), Titans + rejeu 10 %.
Pendant une phase, le rejeu réinjecte 10 % du lot pris dans les tâches déjà vues
(A seul pendant B ; A et B pendant C, moitié-moitié).

Usage : python -m bench.retention3   -> results/retention3.csv
"""
from __future__ import annotations

import argparse
import copy
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bench.common import data, eval_bpc, write_csv  # noqa: E402
from pulse.assoc_data import VOCAB as VOCAB_B, make_batch, make_eval  # noqa: E402
from pulse.model import build, count_params  # noqa: E402
from pulse.remedies import AssocBuffer, ReplayBuffer  # noqa: E402
from pulse.task_c import VOCAB_C, make_count_batch, make_count_eval  # noqa: E402
from pulse.train import batch_from, set_seed  # noqa: E402

LN2 = math.log(2.0)


def train_A(model, tr, steps, T=128, B=16, lr=3e-3, seed=1337):
    model.train()
    gen = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    for _ in range(steps):
        x, y = batch_from(tr, B, T, gen)
        logits, _ = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()


def phase_B(model, steps, w, bufA, batch=32, lr=5e-3, seed=4242):
    model.train()
    gen = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    times = []
    for _ in range(steps):
        t0 = time.perf_counter()
        x, y, m, _ = make_batch(gen, batch, 8, 40)
        xb, yb, mb = torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(m)
        logits, _ = model(xb)
        loss = F.cross_entropy(logits[mb], yb[mb])
        if w > 0:
            xa, ya = bufA.sample(max(1, int(round(w * batch))), gen)
            la, _ = model(xa)
            loss_a = F.cross_entropy(la.reshape(-1, la.shape[-1]), ya.reshape(-1))
            loss = (1 - w) * loss + w * loss_a
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        times.append(time.perf_counter() - t0)
    times.sort()
    return times[len(times) // 2]


def phase_C(model, steps, w, bufA, bufB, batch=32, lr=5e-3, seed=5151):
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
        if w > 0:
            k = max(1, int(round(w * batch / 2)))
            xa, ya = bufA.sample(k, gen)
            la, _ = model(xa)
            loss_a = F.cross_entropy(la.reshape(-1, la.shape[-1]), ya.reshape(-1))
            xb2, yb2, mb2 = bufB.sample(k, gen)
            lb, _ = model(torch.from_numpy(xb2))
            loss_b = F.cross_entropy(lb[torch.from_numpy(mb2)], torch.from_numpy(yb2)[torch.from_numpy(mb2)])
            loss = (1 - w) * loss + 0.5 * w * loss_a + 0.5 * w * loss_b
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        times.append(time.perf_counter() - t0)
    times.sort()
    return times[len(times) // 2]


@torch.no_grad()
def eval_B(model, batch=32, seed=5):
    gen = np.random.default_rng(seed)
    model.eval()
    x, y, m, _ = make_eval(gen, 10, batch)
    logits, _ = model(torch.from_numpy(x))
    sel, tgt = logits[m], torch.from_numpy(y)[m]
    acc = float((sel.argmax(-1) == tgt).float().mean())
    bits = float(F.cross_entropy(sel, tgt)) / LN2
    return acc, bits


@torch.no_grad()
def eval_C(model, batch=64, seed=77):
    gen = np.random.default_rng(seed)
    model.eval()
    x, y, m = make_count_eval(gen, batch)
    logits, _ = model(torch.from_numpy(x))
    sel, tgt = logits[m], torch.from_numpy(y)[m]
    acc = float((sel.argmax(-1) == tgt).float().mean())
    bits = float(F.cross_entropy(sel, tgt)) / LN2
    return acc, bits


ARMS = {"base": ("base", 0.0), "rejeu10": ("base", 0.10), "titans_rejeu10": ("titans", 0.10)}


def run_arm(arm: str, tr, va, nch, vocab: int, steps: int, seed: int):
    model_name, w = ARMS[arm]
    set_seed(seed)
    model = build(model_name, vocab)
    t0 = time.time()
    train_A(model, tr, steps, seed=seed)
    bpc_A0, _ = eval_bpc(model, va, nch)
    bufA = ReplayBuffer(48, 128).fill(tr, np.random.default_rng(seed + 1))
    bufB = AssocBuffer(8).fill(np.random.default_rng(seed + 2))
    ms_B = phase_B(model, steps, w, bufA)
    bpc_A1, _ = eval_bpc(model, va, nch)
    accB1, bitsB1 = eval_B(model)
    ms_C = phase_C(model, steps, w, bufA, bufB)
    bpc_A2, _ = eval_bpc(model, va, nch)
    accB2, bitsB2 = eval_B(model)
    accC, bitsC = eval_C(model)
    secs = time.time() - t0
    print(f"graine {seed} {arm:15s} bpcA {bpc_A0:.4f} -> {bpc_A1:.4f} -> {bpc_A2:.4f} "
          f"| B acc {accB1:.3f}->{accB2:.3f} bits {bitsB1:.3f}->{bitsB2:.3f} "
          f"| C acc {accC:.3f} | {ms_B * 1000:.0f}/{ms_C * 1000:.0f} ms/step "
          f"{secs:.0f}s", flush=True)
    return dict(arm=arm, seed=seed, params=count_params(model), bpcA0=bpc_A0,
                bpcA1=bpc_A1, bpcA2=bpc_A2, accB1=accB1, bitsB1=bitsB1,
                accB2=accB2, bitsB2=bitsB2, accC=accC, bitsC=bitsC,
                ms_B=ms_B * 1000, ms_C=ms_C * 1000, secs=secs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1337, 2025, 4242])
    ap.add_argument("--out", default="results/retention3.csv")
    a = ap.parse_args()
    tr, va, te, nch = data(".")
    vocab = max(int(max(tr.max(), va.max(), te.max())) + 1, VOCAB_B, VOCAB_C)
    rows = []
    for seed in a.seeds:
        for arm in ARMS:
            rows.append(run_arm(arm, tr, va, nch, vocab, a.steps, seed))
    write_csv(a.out, ["bras", "graine", "params", "bpc_A_avant", "bpc_A_apres_B",
                      "bpc_A_apres_C", "acc_B_apres_B", "bits_B_apres_B",
                      "acc_B_apres_C", "bits_B_apres_C", "acc_C", "bits_C",
                      "ms_par_pas_B", "ms_par_pas_C", "secondes"],
              [[r["arm"], r["seed"], r["params"], round(r["bpcA0"], 4),
                round(r["bpcA1"], 4), round(r["bpcA2"], 4), round(r["accB1"], 4),
                round(r["bitsB1"], 4), round(r["accB2"], 4), round(r["bitsB2"], 4),
                round(r["accC"], 4), round(r["bitsC"], 4), round(r["ms_B"], 1),
                round(r["ms_C"], 1), round(r["secs"], 1)] for r in rows])

    # ---- synthèse
    def stats(vals):
        n = len(vals)
        m = sum(vals) / n
        sd = (sum((v - m) ** 2 for v in vals) / (n - 1)) ** 0.5 if n > 1 else 0.0
        return m, sd

    print("\n--- synthèse (moyenne ± écart entre graines) ---", flush=True)
    for key, label in (("chute_B", "chute A après B"), ("bitsB1", "bits/token B"),
                       ("chute_C", "chute A après C"), ("bitsB2", "bits/token B après C"),
                       ("accC", "exactitude C")):
        line = []
        for arm in ARMS:
            vals = []
            for r in rows:
                if r["arm"] != arm:
                    continue
                if key == "chute_B":
                    vals.append(r["bpcA1"] - r["bpcA0"])
                elif key == "chute_C":
                    vals.append(r["bpcA2"] - r["bpcA0"])
                else:
                    vals.append(r[key])
            m, sd = stats(vals)
            line.append(f"{arm}={m:.4f}±{sd:.4f}")
        print(f"{label:22s} " + "  ".join(line), flush=True)
    # gains appariés par graine
    for key in ("chute_B", "bitsB1", "chute_C", "bitsB2", "accC"):
        def val(arm, seed):
            r = next(x for x in rows if x["arm"] == arm and x["seed"] == seed)
            if key == "chute_B":
                return r["bpcA1"] - r["bpcA0"]
            if key == "chute_C":
                return r["bpcA2"] - r["bpcA0"]
            return r[key]
        base = [val("base", s) for s in a.seeds]
        for arm in ("rejeu10", "titans_rejeu10"):
            v = [val(arm, s) for s in a.seeds]
            d = [x - b for x, b in zip(v, base)]
            m, sd = stats(d)
            print(f"gain {arm:15s} sur {key:8s} = {m:+.4f} ± {sd:.4f}", flush=True)


if __name__ == "__main__":
    main()
