"""Étape 2 : remèdes à l'oubli catastrophique (tâche A = langue, tâche B = associatif).

Bras : socle, rejeu 10 %, EWC, Titans + rejeu.
Critère écrit : un remède est RETENU s'il réduit la chute de bpc sur A d'au moins
50 % sans dégrader B de plus de 0,10 bit/token.

Usage : python -m bench.remedies   -> results/remedes.csv (+ results/ewc_lambda.csv)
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
from pulse.assoc_data import VOCAB as ASSOC_VOCAB, make_batch, make_eval  # noqa: E402
from pulse.model import build, count_params  # noqa: E402
from pulse.remedies import (ReplayBuffer, ewc_penalty, fisher_diagonal,  # noqa: E402
                            snapshot)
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


def train_B(model, steps, mode="none", buffer=None, fisher=None, theta_star=None,
            lam=0.0, w=0.1, batch=32, lr=5e-3, seed=4242):
    model.train()
    gen = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    for _ in range(steps):
        x, y, m, _ = make_batch(gen, batch, 8, 40)
        xb, yb, mb = torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(m)
        logits, _ = model(xb)
        loss = F.cross_entropy(logits[mb], yb[mb])
        if mode == "replay":
            xa, ya = buffer.sample(max(1, int(round(w * batch))), gen)
            la, _ = model(xa)
            loss_a = F.cross_entropy(la.reshape(-1, la.shape[-1]), ya.reshape(-1))
            loss = (1 - w) * loss + w * loss_a
        elif mode == "ewc":
            loss = loss + ewc_penalty(model, theta_star, fisher, lam)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()


@torch.no_grad()
def eval_B(model, d=10, batch=32, seed=5):
    """Exactitude et coût en bits/token sur la tâche B (positions de réponse)."""
    gen = np.random.default_rng(seed)
    model.eval()
    x, y, m, _ = make_eval(gen, d, batch)
    logits, _ = model(torch.from_numpy(x))
    sel = logits[m]
    tgt = torch.from_numpy(y)[m]
    acc = float((sel.argmax(-1) == tgt).float().mean())
    loss = F.cross_entropy(sel, tgt)
    model.train()
    return acc, float(loss) / LN2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--ewc_steps", type=int, default=40)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--out", default="results/remedes.csv")
    a = ap.parse_args()

    tr, va, te, nch = data(".")
    vocab_lm = int(max(tr.max(), va.max(), te.max())) + 1
    vocab = max(vocab_lm, ASSOC_VOCAB)
    lam_grid = (1e3, 1e4, 1e5)

    # ---- socle : référence
    set_seed(a.seed)
    t0 = time.time()
    base = build("base", vocab)
    train_A(base, tr, a.steps, seed=a.seed)
    bpc0, _ = eval_bpc(base, va, nch)
    train_B(base, a.steps, "none")
    bpc1, _ = eval_bpc(base, va, nch)
    accB, bitsB = eval_B(base)
    rows = [["base", count_params(base), round(bpc0, 4), round(bpc1, 4),
             round(bpc1 - bpc0, 4), round(accB, 4), round(bitsB, 4), "", 0,
             round(time.time() - t0, 1)]]
    print(f"base             bpcA {bpc0:.4f}->{bpc1:.4f} chute={bpc1 - bpc0:+.4f} "
          f"accB={accB:.3f} bitsB={bitsB:.4f}", flush=True)
    chute_base = bpc1 - bpc0

    # ---- rejeu 10 %
    set_seed(a.seed)
    t0 = time.time()
    m_replay = build("base", vocab)
    train_A(m_replay, tr, a.steps, seed=a.seed)
    buf = ReplayBuffer(48, 128).fill(tr, np.random.default_rng(a.seed + 1))
    b0, _ = eval_bpc(m_replay, va, nch)
    train_B(m_replay, a.steps, "replay", buffer=buf)
    b1, _ = eval_bpc(m_replay, va, nch)
    accR, bitsR = eval_B(m_replay)
    rows.append(["rejeu10", count_params(m_replay), round(b0, 4), round(b1, 4),
                 round(b1 - b0, 4), round(accR, 4), round(bitsR, 4), "", 0,
                 round(time.time() - t0, 1)])
    print(f"rejeu10          bpcA {b0:.4f}->{b1:.4f} chute={b1 - b0:+.4f} "
          f"accB={accR:.3f} bitsB={bitsR:.4f}", flush=True)

    # ---- EWC : calibration de λ sur des copies courtes (40 pas de B)
    set_seed(a.seed)
    m_ewc = build("base", vocab)
    train_A(m_ewc, tr, a.steps, seed=a.seed)
    fisher = fisher_diagonal(m_ewc, tr, n_batches=8)
    theta_star = snapshot(m_ewc)
    cal = []
    for lam in lam_grid:
        m = copy.deepcopy(m_ewc)
        t1 = time.time()
        train_B(m, a.ewc_steps, "ewc", fisher=fisher, theta_star=theta_star, lam=lam)
        c0, c1 = eval_bpc(m_ewc, va, nch)[0], eval_bpc(m, va, nch)[0]
        ac, bc = eval_B(m)
        cal.append([lam, a.ewc_steps, round(c1 - c0, 4), round(ac, 4), round(bc, 4)])
        print(f"EWC λ={lam:g} sur {a.ewc_steps} pas : chute={c1 - c0:+.4f} "
              f"accB={ac:.3f} bitsB={bc:.4f} ({time.time() - t1:.0f}s)", flush=True)
    write_csv("results/ewc_lambda.csv",
              ["lambda", "pas", "chute_A", "acc_B", "bits_B"], cal)
    # choix : plus petite chute, à condition de ne pas dégrader B de plus de 0,10
    ok = [c for c in cal if c[4] <= bitsB + 0.10]
    lam_best = min(ok or cal, key=lambda c: c[2])[0]
    print(f"λ retenu = {lam_best:g}", flush=True)

    t0 = time.time()
    set_seed(a.seed)
    m_ewc2 = build("base", vocab)
    train_A(m_ewc2, tr, a.steps, seed=a.seed)
    f2 = fisher_diagonal(m_ewc2, tr, n_batches=8)
    s2 = snapshot(m_ewc2)
    e0, _ = eval_bpc(m_ewc2, va, nch)
    train_B(m_ewc2, a.steps, "ewc", fisher=f2, theta_star=s2, lam=lam_best)
    e1, _ = eval_bpc(m_ewc2, va, nch)
    accE, bitsE = eval_B(m_ewc2)
    rows.append(["ewc", count_params(m_ewc2), round(e0, 4), round(e1, 4),
                 round(e1 - e0, 4), round(accE, 4), round(bitsE, 4), lam_best, 0,
                 round(time.time() - t0, 1)])
    print(f"ewc λ={lam_best:g}    bpcA {e0:.4f}->{e1:.4f} chute={e1 - e0:+.4f} "
          f"accB={accE:.3f} bitsB={bitsE:.4f}", flush=True)

    # ---- Titans + rejeu
    set_seed(a.seed)
    t0 = time.time()
    m_tr = build("titans", vocab)
    train_A(m_tr, tr, a.steps, seed=a.seed)
    buf2 = ReplayBuffer(48, 128).fill(tr, np.random.default_rng(a.seed + 1))
    r0, _ = eval_bpc(m_tr, va, nch)
    train_B(m_tr, a.steps, "replay", buffer=buf2)
    r1, _ = eval_bpc(m_tr, va, nch)
    accT, bitsT = eval_B(m_tr)
    rows.append(["titans_rejeu", count_params(m_tr), round(r0, 4), round(r1, 4),
                 round(r1 - r0, 4), round(accT, 4), round(bitsT, 4), "", 0,
                 round(time.time() - t0, 1)])
    print(f"titans+rejeu     bpcA {r0:.4f}->{r1:.4f} chute={r1 - r0:+.4f} "
          f"accB={accT:.3f} bitsB={bitsT:.4f}", flush=True)

    write_csv(a.out, ["bras", "params", "bpc_A_avant", "bpc_A_apres", "chute_A",
                      "acc_B", "bits_B", "lambda_ewc", "n_graine", "secondes"], rows)

    print("\n--- verdict selon le critère écrit ---", flush=True)
    for r in rows[1:]:
        red = (chute_base - r[4]) / chute_base if chute_base > 0 else float("nan")
        dlt = r[6] - bitsB
        retenu = (red >= 0.5) and (dlt <= 0.10)
        print(f"{r[0]:14s} réduction de l'oubli={red * 100:5.1f}% "
              f"deltaB={dlt:+.4f} bit/token  -> {'RETENU' if retenu else 'rejeté'}",
              flush=True)


if __name__ == "__main__":
    main()
