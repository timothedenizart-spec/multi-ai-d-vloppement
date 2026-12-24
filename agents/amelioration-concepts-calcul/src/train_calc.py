"""Entraînement apparié d'un bras (socle gelé, 400 pas, 1 thread, lissage 0,05 par défaut).

Protocole (identique invention-couche-calcul / v7 / sprint-ponts, avec lissage par défaut) :
  - socle base_s{seed}.pt (2800 pas) gelé ;
  - 400 pas, lots 2801..3200, batch 8, séquence 128, lr pont 3e-3, AdamW wd 0.01, clip 1.0 ;
  - perte d'entraînement CE avec label_smoothing=0.05 (ls005), évaluation CE non lissée ;
  - bancs indépendants Wiki : wiki_ext (232 phrases, 10 800 jetons), wiki_large (116, 4 611).
Aucun poids n'est écrit dans le dépôt. Garde mémoire 5,80 Go, garde temps < 5 min.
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
    peak_rss_gib, resolve_work_root, save_json, sursaut_selection_diagnostic,
)
from models import PulseBridge
from pulse.tokenizer import token_batch

START_BATCH = 2800
FROZEN_STEPS = 400
LR_BRIDGE = 3e-3

# Même RNG d'init que le contrôle : on construit le pont après avoir chargé le socle.
# L'ordre de construction du pont est fixé par build_bridge (identique à l'original).


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--steps", type=int, default=FROZEN_STEPS)
    ap.add_argument("--lr", type=float, default=LR_BRIDGE)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--aux-weight", type=float, default=0.01)
    ap.add_argument("--readdress-every", type=int, default=100)
    ap.add_argument("--work-root", default=None)
    ap.add_argument("--out-dir", default=str(AGENT_DIR / "mesures"))
    ap.add_argument("--tag-prefix", default="")
    ap.add_argument("--no-eval", action="store_true")
    args = ap.parse_args()

    torch.set_num_threads(1)
    seed = args.seed
    work_root = resolve_work_root(args.work_root)
    tag = f"{args.tag_prefix}{args.arm}_s{seed}"
    guard = MemoryGuard(tag).start()
    started = time.monotonic()

    base = load_base(work_root, seed)
    model = PulseBridge(base, arm=args.arm)
    model.eval()
    for p in model.base.parameters():
        p.requires_grad = False
    for p in model.bridge_params():
        p.requires_grad = True

    tok, data = load_inputs(work_root)
    train_start = time.monotonic()
    opt = torch.optim.AdamW([{"params": model.bridge_params(), "lr": args.lr}],
                            weight_decay=0.01)

    params = model.param_counts()
    is_nab_like = model.kind in ("nab", "nab_block", "vital")
    is_hybrid = model.kind == "hybrid"
    load_counts = None
    if is_nab_like:
        n_neurons = getattr(model.bridge, "n_neurons", 512)
        load_counts = torch.zeros(n_neurons, dtype=torch.long)
    elif is_hybrid:
        n_neurons = model.bridge.nab.n_neurons
        load_counts = torch.zeros(n_neurons, dtype=torch.long)

    model.train()
    first_loss = first_ce = None
    aux_sum = 0.0
    aux_n = 0
    last = {}
    window_counts = None
    readdress_events = []
    if model.kind == "vital":
        window_counts = torch.zeros(model.bridge.n_neurons, dtype=torch.long)

    for step in range(1, args.steps + 1):
        if time.monotonic() - started > 265.0:
            print(f"[{tag}] abandon: garde de temps interne atteinte ({time.monotonic()-started:.0f}s)",
                  flush=True)
            return 43
        x, y, _ = token_batch(data, 8, 128, START_BATCH + step, seed=seed)
        opt.zero_grad(set_to_none=True)
        out = model(x)
        logits = out["logits"]
        ce_ns = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        if args.label_smoothing > 0:
            ce_train = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1),
                                       label_smoothing=args.label_smoothing)
        else:
            ce_train = ce_ns
        if model.kind == "sursaut":
            loss = ce_train + model.bridge.lambda_pred * out["aux"]
        elif is_nab_like or is_hybrid:
            loss = ce_train + args.aux_weight * out["aux"]
        else:
            loss = ce_train
        loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(model.bridge_params(), 1.0))
        opt.step()
        if first_loss is None:
            first_loss = float(loss.detach())
            first_ce = float(ce_ns.detach())
        idx = model.last_idx()
        if load_counts is not None and idx is not None:
            with torch.no_grad():
                idx_flat = idx.reshape(-1)
                if model.kind == "nab_block":
                    # charge par bloc arrondi : neurones comptés via idx (128 par jeton)
                    counts = torch.bincount(idx_flat, minlength=n_neurons)
                    load_counts += counts
                    if window_counts is not None:
                        window_counts += counts
                elif is_hybrid:
                    load_counts += torch.bincount(idx_flat, minlength=n_neurons)
                else:
                    counts = torch.bincount(idx_flat, minlength=n_neurons)
                    load_counts += counts
                    if window_counts is not None:
                        window_counts += counts
                if model.kind in ("sursaut",):
                    pass
                aux_sum += float(out["aux"].detach()) if "aux" in out else 0.0
                aux_n += 1
        # Ré-adressage VITAL tous les N pas (neurones jamais sélectionnés dans la fenêtre).
        if model.kind == "vital" and args.readdress_every > 0 and step % args.readdress_every == 0:
            dormant = window_counts == 0
            n_done = model.bridge.readdress(dormant, model.bridge.last_z, out["ce_tokens"]
                                            if "ce_tokens" in out else
                                            F.cross_entropy(
                                                logits.reshape(-1, logits.shape[-1]),
                                                y.reshape(-1), reduction="none"))
            readdress_events.append({"step": step, "dormant": int(dormant.sum()),
                                     "readdressed": int(n_done)})
            window_counts.zero_()
        if step <= 2 or step % 100 == 0 or step == args.steps:
            msg = f"[{tag}] {step}/{args.steps} ce {float(ce_ns.detach()):.4f} loss {float(loss.detach()):.4f} g {gnorm:.3f}"
            print(msg, flush=True)
            last = {"step": step, "ce_norm": float(ce_ns.detach()),
                    "loss_train": float(loss.detach()), "grad_norm": gnorm}

    wall_train = time.monotonic() - train_start

    # Pour VITAL, last_z est enregistré par le module pendant le forward.
    if time.monotonic() - started > 275.0:
        print(f"[{tag}] abandon avant éval: garde de temps interne", flush=True)
        return 43

    eval_start = time.monotonic()
    model.eval()
    eval_out = {}
    diag = {}
    with torch.no_grad():
        rows_ext = load_wiki_rows("wiki_ext.csv")
        rows_large = load_wiki_rows("wiki_large.csv")
        if not args.no_eval:
            r_ext = evaluate_phrases_batched(model, tok, rows_ext, batch_size=16)
            r_large = evaluate_phrases_batched(model, tok, rows_large, batch_size=16)
            eval_out = {
                "wiki_ext": {"bpc": r_ext["test_bpc"], "tokens": r_ext["test_tokens"],
                             "phrases": r_ext["test_phrases"]},
                "wiki_large": {"bpc": r_large["test_bpc"], "tokens": r_large["test_tokens"],
                               "phrases": r_large["test_phrases"]},
            }
    if model.kind == "sursaut":
        diag["sursaut_selection_wiki_ext"] = sursaut_selection_diagnostic(model, tok, rows_ext)
    wall_eval = time.monotonic() - eval_start

    metrics = {
        "arm": args.arm, "seed": seed,
        "protocol": {
            "base": f"base_s{seed}.pt (2800 pas, gelé)",
            "phase": "frozen bridge only",
            "start_batch": START_BATCH, "steps": args.steps,
            "lr_bridge": args.lr, "weight_decay": 0.01, "clip": 1.0,
            "batch_size": 8, "seq_len": 128, "threads": 1,
            "label_smoothing_train": args.label_smoothing,
            "eval_loss": "CE non lissée",
            "benches": "wiki_ext (232 phrases, 10800 jetons), wiki_large (116, 4611)",
            "machine_time_note": "temps muraux indicatifs, machine partagée ; chrono dédié dans chrono.json",
        },
        "params": params,
        "first_step_loss": first_loss,
        "first_step_ce_norm": first_ce,
        "eval": eval_out,
        "gates": model.gates_info(),
        "q_variants": {
            "aux_weight": args.aux_weight, "label_smoothing": args.label_smoothing,
            "readdress_every": args.readdress_every if model.kind == "vital" else None,
        },
        "totals": {
            "peak_rss_gib": max(guard.stop(), peak_rss_gib()),
            "wall_train_s": wall_train, "wall_eval_s": wall_eval,
            "wall_total_s": time.monotonic() - started,
            "wall_guard_5min_ok": (time.monotonic() - started) <= 300.0,
        },
        "last_step": last,
    }
    if model.kind == "vital":
        metrics["readdress_events"] = readdress_events
    if is_nab_like or is_hybrid:
        total_sel = load_counts.sum().clamp_min(1).float()
        load_frac = load_counts.float() / total_sel
        nz = load_frac[load_frac > 0]
        entropy = float(-(nz * nz.log()).sum() / math.log(n_neurons)) if nz.numel() else 0.0
        dead = int((load_counts == 0).sum())
        metrics["router"] = {
            "n_neurons": n_neurons,
            "dead_neurons": dead,
            "dead_fraction": dead / float(n_neurons),
            "load_entropy_norm": entropy,
            "load_min": float(load_frac.min()),
            "load_max": float(load_frac.max()),
            "aux_mean": aux_sum / max(aux_n, 1),
            "selections_total": int(load_counts.sum()),
        }
    if diag:
        metrics["diagnostics"] = diag

    out_path = Path(args.out_dir) / f"proto_{args.tag_prefix}{args.arm}_s{seed}.json"
    save_json(out_path, metrics)
    if args.no_eval:
        print(f"[{tag}] FINAL (sans éval) loss {first_loss:.4f} rss {metrics['totals']['peak_rss_gib']:.3f} "
              f"wall {metrics['totals']['wall_total_s']:.1f}s", flush=True)
    else:
        print(f"[{tag}] FINAL ce_first {first_ce:.4f} wiki_ext {eval_out['wiki_ext']['bpc']:.6f} "
              f"wiki_large {eval_out['wiki_large']['bpc']:.6f} params {params} "
              f"rss {metrics['totals']['peak_rss_gib']:.3f} wall {metrics['totals']['wall_total_s']:.1f}s",
              flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
