#!/usr/bin/env python3
"""Experience 1 — cache de n-grammes non appris branche sur un GRU octet.

Question : a budget de calcul egal, combien de bpc le cache apporte-t-il, et
combien de temps CPU economise-t-il pour atteindre 2,50 puis 2,30 bpc ?

  bras "modele"      : GRU octet 103 424 parametres, entrainement par gradient
  bras "cache"       : n-grammes d'octets d'ordre 2..5, comptes sur TRAIN, zero gradient
  bras "modele+cache": melange P = lam*P_modele + (1-lam)*P_cache
  bras "cache_td"    : cache mis a jour avec le flux de test (variante "triche",
                       mesuree a part pour l'experience 5)

lam et l'ordre sont choisis sur TUNE (20 000 car., autre passage du meme livre que
TRAIN), jamais sur les textes de test.
"""
import argparse
import json
import pathlib
import time

import numpy as np
import torch
import torch.nn as nn

import common as C

ROOT = pathlib.Path(__file__).resolve().parent
SPLITS = ROOT / "splits"
RUNS = ROOT / "runs"
ORDERS = (2, 3, 4, 5)
LAMS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.97, 0.99, 1.0)
FAST = ("tune", "val", "shift")
SLOW = ("leak", "unseen")


def load(name):
    return np.frombuffer((SPLITS / f"{name}.txt").read_bytes(), dtype=np.uint8)


def cache_probs():
    """Probabilites du cache pour chaque texte : identiques pour toutes les graines."""
    path = RUNS / "cache_probs.npz"
    sets = {k: load(k) for k in ("train", "tune", "val", "shift", "leak", "unseen")}
    if path.exists():
        z = np.load(path)
        pc = {s: {o: z[f"{s}_{o}"] for o in ORDERS} for s in sets if s != "train"}
        pd = {s: z[f"td_{s}"] for s in sets if s != "train"}
        return sets, pc, pd
    t0 = time.time()
    cache = C.NGramCache(sets["train"], max_order=5)
    print(f"cache 5 ordres construit en {time.time()-t0:.2f} s")
    pc, pd, out = {}, {}, {}
    for s in ("tune", "val", "shift", "leak", "unseen"):
        pc[s] = {}
        for o in ORDERS:
            pc[s][o] = cache.prob_targets(sets[s], o)
            out[f"{s}_{o}"] = pc[s][o].astype(np.float32)
        t0 = time.time()
        pd[s] = np.exp(C.transductive_logp(sets[s], cache, order=4))
        out[f"td_{s}"] = pd[s].astype(np.float32)
        print(f"  {s}: ordre 5 bpc cache={-np.log2(pc[s][5]).mean():.4f} "
              f"transductif={-np.log2(pd[s]).mean():.4f} ({time.time()-t0:.1f} s)")
    np.savez_compressed(path, **out)
    return sets, pc, pd


def interp(curve, t, key):
    """Valeur d'une courbe (liste de dicts avec 't') au temps t, lineaire."""
    pts = [(r["t"], r[key]) for r in curve if key in r]
    if not pts:
        return None
    if t <= pts[0][0]:
        return pts[0][1]
    for (t0, v0), (t1, v1) in zip(pts, pts[1:]):
        if t0 <= t <= t1:
            f = (t - t0) / max(1e-9, t1 - t0)
            return v0 + f * (v1 - v0)
    return pts[-1][1]


def time_to(curve, key, thr):
    pts = [(r["t"], r[key]) for r in curve if key in r and not isinstance(r[key], str)]
    for i, (t, v) in enumerate(pts):
        if v <= thr:
            if i == 0:
                return round(t, 1)
            t0, v0 = pts[i - 1]
            if v0 <= thr:
                return round(t0, 1)
            f = (v0 - thr) / max(1e-9, v0 - v)
            return round(t0 + f * (t - t0), 1)
    return None


def run(seed, minutes, cfg, sets, pc, pd, mode="gru", overwrite=False):
    run_tag = f"seed{seed}"
    csv_path = RUNS / f"{run_tag}_curve.csv"
    if csv_path.exists() and not overwrite:
        print(f"{run_tag}: deja fait, ignore")
        return
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = C.ByteGRU(cfg["emb"], cfg["hid"])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"])
    train = torch.from_numpy(sets["train"].astype(np.int64))
    budget = minutes * 60.0
    seq, batch = cfg["seq"], cfg["batch"]
    rows, curve, step, chars = [], [], 0, 0
    t0 = time.time()
    next_eval = 0.0
    slow_done = 0

    def evaluate(el, full):
        pm = {s: C.eval_probs(model, sets[s]) for s in FAST}
        for s in FAST + (SLOW if full else ()):
            if s not in pm:
                pm[s] = C.eval_probs(model, sets[s])
        out = {"t": round(el, 1), "step": step, "chars": chars,
               "lr": lr, "train_bpc": float(loss.item() / np.log(2))}
        for s, p in pm.items():
            out[f"bpc_{s}"] = round(C.bpc_from_p(p), 4)
        # choix (ordre, lam) sur TUNE
        best = None
        for o in ORDERS:
            for lam in LAMS:
                v = C.bpc_blend(pm["tune"], pc["tune"][o], lam)
                if best is None or v < best[0]:
                    best = (v, o, lam)
        _, o_best, lam_best = best
        out["order_best"], out["lam_best"] = o_best, lam_best
        out["bpc_tune_cache"] = round(C.bpc_from_p(pc["tune"][o_best]), 4)
        for s in pm:
            rows.append(dict(seed=seed, t=out["t"], step=step, set=s, arm="modele",
                             order=0, lam=1.0, bpc=out[f"bpc_{s}"]))
            out[f"bpc_{s}_blend"] = round(C.bpc_blend(pm[s], pc[s][o_best], lam_best), 4)
            rows.append(dict(seed=seed, t=out["t"], step=step, set=s, arm="modele+cache",
                             order=o_best, lam=lam_best, bpc=out[f"bpc_{s}_blend"]))
            out[f"bpc_{s}_td"] = round(C.bpc_blend(pm[s], pd[s], lam_best), 4)
            rows.append(dict(seed=seed, t=out["t"], step=step, set=s, arm="modele+cache_td",
                             order=4, lam=lam_best, bpc=out[f"bpc_{s}_td"]))
            if full:  # grille complete, pour l'oracle et les tableaux
                for o in ORDERS:
                    for lam in (0.0, 0.2, 0.4, 0.6, 0.8, 0.95):
                        rows.append(dict(seed=seed, t=out["t"], step=step, set=s,
                                         arm=f"grille_o{o}", order=o, lam=lam,
                                         bpc=round(C.bpc_blend(pm[s], pc[s][o], lam), 4)))
        curve.append(out)
        return out

    lr = cfg["lr"]
    loss = None
    while True:
        el = time.time() - t0
        if el >= budget:
            break
        frac = min(1.0, el / budget)
        lr = cfg["lr"] * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * frac)))
        for g in opt.param_groups:
            g["lr"] = lr
        idx = torch.randint(0, len(train) - seq - 2, (batch,))
        x = torch.stack([train[i:i + seq] for i in idx])
        y = torch.stack([train[i + 1:i + seq + 1] for i in idx])
        logits, _ = model(x)
        loss = nn.functional.cross_entropy(logits.reshape(-1, 256), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        chars += batch * seq
        el = time.time() - t0
        if el >= next_eval:
            full = (slow_done < 3 and el >= (0 if slow_done == 0 else budget * (0.5 if slow_done == 1 else 0.95)))
            row = evaluate(el, full)
            if full:
                slow_done += 1
            print(f"  t={row['t']:6.1f}s step={step:6d} train={row['train_bpc']:.3f} "
                  f"val={row['bpc_val']:.4f} (+cache {row['bpc_val_blend']:.4f}, "
                  f"o{row['order_best']} lam={row['lam_best']})", flush=True)
            next_eval = el + cfg["eval_every"]
    evaluate(time.time() - t0, True)

    import csv
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    el_total = time.time() - t0
    torch.save(model.state_dict(), RUNS / f"{run_tag}.pt")
    summ = {
        "seed": seed, "minutes": minutes, "params": model.n_params(), "steps": step,
        "chars": chars, "chars_per_s": round(chars / el_total, 1), "eval_every_s": cfg["eval_every"],
        "bpc_at": {}, "t_to": {}, "lam": [(r["t"], r["order_best"], r["lam_best"]) for r in curve],
    }
    for s in ("tune", "val", "shift", "leak", "unseen"):
        summ["bpc_at"][s] = {}
        for tq in (60, 180, 600):
            if tq > minutes * 60:
                continue
            summ["bpc_at"][s][tq] = {
                "modele": round(interp(curve, tq, f"bpc_{s}"), 4),
                "modele+cache": round(interp(curve, tq, f"bpc_{s}_blend"), 4),
                "modele+cache_td": round(interp(curve, tq, f"bpc_{s}_td"), 4),
            }
    for thr in (2.50, 2.30):
        summ["t_to"][thr] = {
            "modele": time_to(curve, "bpc_val", thr),
            "modele+cache": time_to(curve, "bpc_val_blend", thr),
            "modele+cache_td": time_to(curve, "bpc_val_td", thr),
        }
    (RUNS / f"{run_tag}_summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ["t_to"], indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--minutes", type=float, default=10.0)
    ap.add_argument("--eval-every", type=float, default=10.0)
    ap.add_argument("--emb", type=int, default=32)
    ap.add_argument("--hid", type=int, default=128)
    ap.add_argument("--seq", type=int, default=64)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    RUNS.mkdir(exist_ok=True)
    cfg = dict(emb=args.emb, hid=args.hid, seq=args.seq, batch=args.batch,
               lr=args.lr, eval_every=args.eval_every)
    sets, pc, pd = cache_probs()
    for s in [int(x) for x in args.seeds.split(",")]:
        print(f"=== graine {s} ===", flush=True)
        run(s, args.minutes, cfg, sets, pc, pd, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
