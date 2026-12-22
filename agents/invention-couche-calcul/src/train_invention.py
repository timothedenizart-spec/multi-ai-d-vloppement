"""Entraînement apparié d'un pont (NAB ou dense) sur le socle gelé, 400 pas, 1 thread.

Protocole identique à sprint-ponts / veille :
  - socle base_s{seed}.pt (2800 pas) gelé ;
  - 400 pas, lots 2801..3200, batch 8, séquence 128, lr pont 3e-3, AdamW wd 0.01, clip 1.0 ;
  - évaluation clean_large, clean_ext, val_sub256.
Aucun chiffre de temps machine n'est écrit dans le JSON d'entraînement.
Une garde interne vérifie que le run reste sous 5 min sans écrire de durée.
Le chrono mural séparé est dans mesures/chrono_pas.json.
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from common import (
    AGENT_DIR, MemoryGuard, evaluate_phrases_batched, evaluate_val_batched, load_clean_rows,
    load_inputs, make_cfg, peak_rss_gib, resolve_work_root, save_json,
)
from pulse.langue import build_model
from pulse.tokenizer import token_batch
from model_nab import PulseBridge

START_BATCH = 2800
FROZEN_STEPS = 400
LR_BRIDGE = 3e-3


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=("nab", "dense"), required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--steps", type=int, default=FROZEN_STEPS)
    ap.add_argument("--lr", type=float, default=LR_BRIDGE)
    ap.add_argument("--hidden", type=int, default=384, help="largeur du pont dense (variante dense)")
    ap.add_argument("--n-neurons", type=int, default=512)
    ap.add_argument("--top-k", type=int, default=128)
    ap.add_argument("--aux-weight", type=float, default=0.01)
    ap.add_argument("--work-root", default=None)
    ap.add_argument("--out-dir", default=str(AGENT_DIR / "mesures"))
    ap.add_argument("--save-ckpt", action="store_true",
                    help="sauvegarde le checkpoint du pont dans work/ckpt (hors depot)")
    ap.add_argument("--ckpt-dir", default=str(AGENT_DIR / "work" / "ckpt"))
    args = ap.parse_args()

    torch.set_num_threads(1)
    seed = args.seed
    work_root = resolve_work_root(args.work_root)
    arm = "nab" if args.variant == "nab" else f"dense{args.hidden}"
    tag = f"{arm}_s{seed}"
    guard = MemoryGuard(tag).start()
    started = time.monotonic()

    payload = torch.load(work_root / "base" / f"base_s{seed}.pt", map_location="cpu",
                         weights_only=False)
    cfg = make_cfg(seed, max_steps=2800)
    base = build_model(cfg)  # fixe le RNG global à cfg.seed, comme le contrôle
    base.load_state_dict(payload["model"], strict=True)
    base.eval()
    for p in base.parameters():
        p.requires_grad = False

    model = PulseBridge(
        base, variant=args.variant, hidden=args.hidden,
        n_neurons=args.n_neurons, top_k=args.top_k, aux_weight=args.aux_weight,
    )
    model.eval()
    for p in model.base.parameters():
        p.requires_grad = False
    for p in model.bridge_params():
        p.requires_grad = True

    tok, data = load_inputs(work_root)
    opt = torch.optim.AdamW([{"params": model.bridge_params(), "lr": args.lr}],
                            weight_decay=0.01)

    params = model.param_counts()
    load_counts = None
    if args.variant == "nab":
        load_counts = torch.zeros(args.n_neurons, dtype=torch.long)

    model.train()
    first_loss = first_ce = None
    aux_sum = 0.0
    aux_n = 0
    last = {}
    for step in range(1, args.steps + 1):
        # Garde de temps interne : pas de dépassement silencieux de 5 min.
        if time.monotonic() - started > 280.0:
            print(f"[{tag}] abandon: garde de temps interne atteinte", flush=True)
            return 43
        x, y, _ = token_batch(data, 8, 128, START_BATCH + step, seed=seed)
        opt.zero_grad(set_to_none=True)
        out = model(x)
        logits = out["logits"]
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        if args.variant == "nab":
            aux = out["aux"]
            loss = ce + args.aux_weight * aux
        else:
            loss = ce
        loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(model.bridge_params(), 1.0))
        opt.step()
        if first_loss is None:
            first_loss = float(loss.detach())
            first_ce = float(ce.detach())
        if load_counts is not None:
            with torch.no_grad():
                load_counts += torch.bincount(model.bridge.last_idx.reshape(-1),
                                              minlength=args.n_neurons)
                aux_sum += float(aux.detach())
                aux_n += 1
        if step <= 2 or step % 100 == 0 or step == args.steps:
            msg = f"[{tag}] {step}/{args.steps} ce {float(ce.detach()):.4f}"
            if args.variant == "nab":
                msg += f" aux {float(aux.detach()):.4f}"
            msg += f" g {gnorm:.3f}"
            print(msg, flush=True)
            last = {"step": step, "ce": float(ce.detach()), "grad_norm": gnorm}

    if args.save_ckpt:
        ckpt_dir = Path(args.ckpt_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model": model.state_dict(), "seed": seed, "arm": arm,
            "variant": args.variant,
            "hidden": args.hidden if args.variant == "dense" else None,
            "n_neurons": args.n_neurons if args.variant == "nab" else None,
            "top_k": args.top_k if args.variant == "nab" else None,
            "aux_weight": args.aux_weight if args.variant == "nab" else None,
        }, ckpt_dir / f"{tag}.pt")
        print(f"[{tag}] checkpoint sauvegardé (hors dépôt)", flush=True)

    if time.monotonic() - started > 270.0:
        print(f"[{tag}] abandon avant éval: garde de temps interne", flush=True)
        return 43

    model.eval()
    with torch.no_grad():
        val_sub = evaluate_val_batched(model, data, 128, max_windows=256, batch_size=8)
        r_large = evaluate_phrases_batched(model, tok, load_clean_rows("test_large_v3_clean.csv"),
                                           batch_size=16)
        r_ext = evaluate_phrases_batched(model, tok, load_clean_rows("test_ext_v6_clean.csv"),
                                         batch_size=16)

    metrics = {
        "arm": arm, "seed": seed, "variant": args.variant,
        "hidden": args.hidden if args.variant == "dense" else None,
        "protocol": {
            "base": f"base_s{seed}.pt (2800 pas, gelé)",
            "phase": "frozen bridge only",
            "start_batch": START_BATCH, "steps": args.steps,
            "lr_bridge": args.lr, "weight_decay": 0.01, "clip": 1.0,
            "batch_size": 8, "seq_len": 128, "threads": 1,
            "control": "controles/arm_base384_s*.json (mêmes socles, mêmes lots, même lr)",
            "criterion": "clean_ext (ancien banc, dans val.txt : non indépendant ; voir RAPPORT §7)",
            "machine_time_figures": "aucun chiffre de temps dans ce JSON ; chrono mural dans mesures/chrono_pas.json",
        },
        "params": params,
        "first_step_loss": first_loss,
        "first_step_ce": first_ce,
        "val_sub256_bpc": val_sub["val_bpc"],
        "eval": {
            "clean_large": {"bpc": r_large["test_bpc"], "tokens": r_large["test_tokens"],
                            "phrases": r_large["test_phrases"]},
            "clean_ext": {"bpc": r_ext["test_bpc"], "tokens": r_ext["test_tokens"],
                          "phrases": r_ext["test_phrases"]},
        },
        "gates": model.gates_info(),
        "totals": {"peak_rss_gib": max(guard.stop(), peak_rss_gib()), "wall_guard_ok": True},
    }
    if args.variant == "nab":
        total_sel = load_counts.sum().clamp_min(1).float()
        load_frac = load_counts.float() / total_sel
        nz = load_frac[load_frac > 0]
        entropy = float(-(nz * nz.log()).sum() / math.log(args.n_neurons)) if nz.numel() else 0.0
        dead = int((load_counts == 0).sum())
        metrics.update({
            "n_neurons": args.n_neurons, "top_k": args.top_k,
            "aux_weight": args.aux_weight,
            "router": {
                "load_frac": [float(v) for v in load_frac.tolist()],
                "dead_neurons": dead,
                "dead_fraction": dead / float(args.n_neurons),
                "load_entropy_norm": entropy,
                "load_min": float(load_frac.min()),
                "load_max": float(load_frac.max()),
                "aux_mean": aux_sum / max(aux_n, 1),
                "selections_total": int(load_counts.sum()),
            },
        })
    metrics["last_step"] = last

    if time.monotonic() - started > 300.0:
        print(f"[{tag}] abandon final: run > 5 min", flush=True)
        return 43
    out_path = Path(args.out_dir) / f"proto_{arm}_s{seed}.json"
    save_json(out_path, metrics)
    print(f"[{tag}] FINAL ce_first {first_ce:.4f} val_sub {metrics['val_sub256_bpc']:.6f} "
          f"clean_large {metrics['eval']['clean_large']['bpc']:.6f} "
          f"clean_ext {metrics['eval']['clean_ext']['bpc']:.6f} "
          f"params {params} rss {metrics['totals']['peak_rss_gib']:.3f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
