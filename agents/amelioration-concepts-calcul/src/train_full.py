"""Protocole complet v7 (ordre B) pour NAB et le contrôle base384, avec lissage 0,05.

- Socle `base_s{seed}.pt` (2800 pas) dégelé pendant la phase conjointe :
  600 pas conjoints, lots 3601..4200, lr socle 1,5e-3, lr pont 3e-3 (socle + pont).
- Puis 800 pas gelés, lots 2801..3600, socle gelé, lr pont 3e-3.
- AdamW wd 0,01, clip 1,0, batch 8, séquence 128, 1 thread.
- Perte d'entraînement CE avec label_smoothing=0,05 ; pour NAB : + 0,01 * L_aux.
- Évaluation en CE non lissée sur wiki_ext et wiki_large (batch 16).
- Garde mémoire 5,80 Go, garde temps par run (défaut 1500 s ; arrêt si dépassement).
Aucun poids n'est écrit dans le dépôt.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from common import (
    AGENT_DIR, MemoryGuard, evaluate_phrases_batched, load_base, load_inputs, load_wiki_rows,
    peak_rss_gib, resolve_work_root, save_json,
)
from models import PulseBridge
from pulse.tokenizer import token_batch

LR_BASE = 1.5e-3
LR_BRIDGE = 3e-3
JOINT_STEPS = 600
FROZEN_STEPS = 800
START_BATCH_JOINT = 3600
START_BATCH_FROZEN = 2800
WEIGHT_DECAY = 0.01
CLIP = 1.0
BATCH_SIZE = 8
SEQ_LEN = 128


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=("base384", "nab"), required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--aux-weight", type=float, default=0.01)
    ap.add_argument("--max-seconds", type=float, default=1500.0)
    ap.add_argument("--work-root", default=None)
    ap.add_argument("--out-dir", default=str(AGENT_DIR / "mesures"))
    args = ap.parse_args()

    torch.set_num_threads(1)
    seed = args.seed
    tag = f"full_{args.arm}_s{seed}"
    work_root = resolve_work_root(args.work_root)
    guard = MemoryGuard(tag).start()
    started = time.monotonic()

    base = load_base(work_root, seed)
    model = PulseBridge(base, arm=args.arm)
    tok, data = load_inputs(work_root)
    rows_ext = load_wiki_rows("wiki_ext.csv")
    rows_large = load_wiki_rows("wiki_large.csv")

    params = model.param_counts()
    is_nab = (args.arm == "nab")
    load_counts = torch.zeros(512, dtype=torch.long) if is_nab else None
    aux_sum = 0.0
    aux_n = 0

    phases = [("joint", START_BATCH_JOINT, JOINT_STEPS, True, LR_BASE, LR_BRIDGE),
              ("frozen", START_BATCH_FROZEN, FROZEN_STEPS, False, 0.0, LR_BRIDGE)]
    stages = {}
    for phase, start_batch, n_steps, train_base, lr_base, lr_bridge in phases:
        for p in model.base.parameters():
            p.requires_grad = bool(train_base)
        for p in model.bridge_params():
            p.requires_grad = True
        pg = []
        if train_base:
            pg.append({"params": list(model.base.parameters()), "lr": lr_base})
        pg.append({"params": model.bridge_params(), "lr": lr_bridge})
        opt = torch.optim.AdamW(pg, weight_decay=WEIGHT_DECAY)
        model.train()
        tp = time.monotonic()
        last_loss = float("nan")
        last_ce = float("nan")
        for step in range(1, n_steps + 1):
            if time.monotonic() - started > args.max_seconds:
                print(f"[{tag}] abandon {phase} {step}/{n_steps}: garde de temps "
                      f"({time.monotonic()-started:.0f}s > {args.max_seconds:.0f}s)", flush=True)
                return 43
            x, y, _ = token_batch(data, BATCH_SIZE, SEQ_LEN, start_batch + step, seed=seed)
            opt.zero_grad(set_to_none=True)
            out = model(x)
            logits = out["logits"]
            ce_ns = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
            ce_ls = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1),
                                    label_smoothing=args.label_smoothing)
            if is_nab:
                loss = ce_ls + args.aux_weight * out["aux"]
            else:
                loss = ce_ls
            loss.backward()
            trainable = [p for p in model.parameters() if p.requires_grad]
            gnorm = float(torch.nn.utils.clip_grad_norm_(trainable, CLIP))
            opt.step()
            last_loss = float(loss.detach())
            last_ce = float(ce_ns.detach())
            if is_nab:
                with torch.no_grad():
                    idx = model.last_idx()
                    load_counts += torch.bincount(idx.reshape(-1), minlength=512)
                    aux_sum += float(out["aux"].detach())
                    aux_n += 1
            if step == 1 or step % 100 == 0 or step == n_steps:
                print(f"[{tag} {phase}] {step}/{n_steps} ce {last_ce:.4f} loss {last_loss:.4f} "
                      f"g {gnorm:.3f} elapsed {time.monotonic()-started:.0f}s", flush=True)
        stages[phase] = {
            "steps": n_steps, "start_batch": start_batch + 1,
            "end_batch": start_batch + n_steps,
            "train_seconds": time.monotonic() - tp,
            "seconds_per_step": (time.monotonic() - tp) / n_steps,
            "last_loss": last_loss, "last_ce_nonsmooth": last_ce,
        }

    if time.monotonic() - started > args.max_seconds:
        print(f"[{tag}] abandon avant éval: garde de temps", flush=True)
        return 43
    eval_t0 = time.monotonic()
    model.eval()
    with torch.no_grad():
        r_ext = evaluate_phrases_batched(model, tok, rows_ext, batch_size=16)
        r_large = evaluate_phrases_batched(model, tok, rows_large, batch_size=16)
    eval_seconds = time.monotonic() - eval_t0
    total_seconds = time.monotonic() - started

    out = {
        "arm": args.arm, "seed": seed, "protocol_name": "v7 ordre B",
        "protocol": {
            "joint": {"steps": JOINT_STEPS, "batches": [3601, 4200],
                      "lr_socle": LR_BASE, "lr_bridge": LR_BRIDGE, "socle_degèle": True},
            "frozen": {"steps": FROZEN_STEPS, "batches": [2801, 3600],
                       "lr_bridge": LR_BRIDGE, "socle_degèle": False},
            "adamw_weight_decay": WEIGHT_DECAY, "clip": CLIP,
            "batch_size": BATCH_SIZE, "seq_len": SEQ_LEN, "threads": 1,
            "label_smoothing_train": args.label_smoothing,
            "aux_weight_nab": args.aux_weight if is_nab else None,
            "eval_loss": "CE non lissée",
            "base": f"base_s{seed}.pt (2800 pas)",
            "benches": "wiki_ext (232 phrases, 10800 jetons), wiki_large (116, 4611)",
        },
        "params": params,
        "macs_per_token": {
            "bridge_macs": 36864 if args.arm == "nab" else 36864,
            "total_macs_per_token": 634819.5,
            "ratio_vs_v7_macs": 1.0,
        },
        "stages": stages,
        "eval": {
            "wiki_ext": {"bpc": r_ext["test_bpc"], "tokens": r_ext["test_tokens"],
                         "phrases": r_ext["test_phrases"]},
            "wiki_large": {"bpc": r_large["test_bpc"], "tokens": r_large["test_tokens"],
                           "phrases": r_large["test_phrases"]},
        },
        "gates": model.gates_info(),
        "q_variants": {"label_smoothing": args.label_smoothing,
                       "aux_weight": args.aux_weight if is_nab else None},
        "totals": {
            "train_seconds": sum(s["train_seconds"] for s in stages.values()),
            "eval_seconds": eval_seconds,
            "seconds": total_seconds,
            "peak_rss_gib": max(guard.stop(), peak_rss_gib()),
            "time_guard_limit_s": args.max_seconds,
            "wall_guard_ok": total_seconds <= args.max_seconds,
        },
    }
    if is_nab:
        total_sel = load_counts.sum().clamp_min(1).float()
        load_frac = load_counts.float() / total_sel
        nz = load_frac[load_frac > 0]
        entropy = float(-(nz * nz.log()).sum() / math.log(512)) if nz.numel() else 0.0
        dead = int((load_counts == 0).sum())
        out["router"] = {
            "n_neurons": 512, "dead_neurons": dead,
            "dead_fraction": dead / 512.0,
            "load_entropy_norm": entropy,
            "load_min": float(load_frac.min()), "load_max": float(load_frac.max()),
            "aux_mean": aux_sum / max(aux_n, 1),
            "selections_total": int(load_counts.sum()),
        }
    out_path = Path(args.out_dir) / f"full_{args.arm}_s{seed}.json"
    save_json(out_path, out)
    print(f"[{tag}] FINAL wiki_ext {r_ext['test_bpc']:.6f} wiki_large {r_large['test_bpc']:.6f} "
          f"params {params} train {out['totals']['train_seconds']:.1f}s "
          f"total {total_seconds:.1f}s rss {out['totals']['peak_rss_gib']:.3f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
