"""Entraînement apparié d'un pont sur le socle v7 gelé (400 pas, 1 thread).

Protocole (identique au protocole apparié de confirmation-v7 / invention-couche-calcul) :
  - socle base_s{seed}.pt (2800 pas) gelé ;
  - 400 pas, lots 2801..3200, batch 8, séquence 128, lr pont 3e-3,
    AdamW wd 0.01, clip 1.0 ;
  - lissage des étiquettes 0,05 (réglage v7 par défaut ls005), éval non lissée ;
  - bancs indépendants wiki_ext (232 phrases, 10 800 jetons, critère) et
    wiki_large (116 phrases, 4 611 jetons).

Bras :
  ctrl     : pont dense v7 (contrôle apparié).
  bourgeon : même pont ; tous les --rebirth-every pas, à partir de --rebirth-start,
             --rebirth-k neurones cachés de plus faible utilité sont élagués et renaissent
             alignés sur la direction du gradient résiduel (0 paramètre, 0 MAC ajoutés).
  anti     : même pont ; perte = CE lissée + --lam * marge contrastive sur la propre
             erreur top-1 du modèle (0 paramètre, ~0 MAC ajouté).

Aucun poids n'est écrit dans le dépôt. Garde mémoire 5,80 Go, garde interne 5 min/run.
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from common import (
    AGENT_DIR, MemoryGuard, evaluate_phrases_batched, load_bench_rows, load_inputs,
    make_cfg, peak_rss_gib, resolve_work_root, save_json, verify_benches,
)
from pulse.langue import build_model as build_pulse_model
from pulse.tokenizer import token_batch
from models_arch import BRIDGE_HIDDEN, PulseArch, anti_loss, consolide_credit, rebirth_neurons

START_BATCH = 2800
FROZEN_STEPS = 400
LR_BRIDGE = 3e-3
WEIGHT_DECAY = 0.01
CLIP = 1.0
BATCH_SIZE = 8
SEQ_LEN = 128
METRICS = ("wiki_ext", "wiki_large")


def make_arm_model(work_root: Path, seed: int, arm: str) -> PulseArch:
    payload = torch.load(work_root / "base" / f"base_s{seed}.pt", map_location="cpu",
                         weights_only=False)
    cfg = make_cfg(seed, max_steps=2800)
    base = build_pulse_model(cfg)  # fixe le RNG global à cfg.seed, comme le contrôle v7
    base.load_state_dict(payload["model"], strict=True)
    base.eval()
    for p in base.parameters():
        p.requires_grad = False
    model = PulseArch(base, arm=arm)
    model.eval()
    for p in model.base.parameters():
        p.requires_grad = False
    for p in model.bridge_params():
        p.requires_grad = True
    return model


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=("ctrl", "bourgeon", "anti", "consolide"), required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--steps", type=int, default=FROZEN_STEPS)
    ap.add_argument("--lr", type=float, default=LR_BRIDGE)
    ap.add_argument("--rebirth-every", type=int, default=100)
    ap.add_argument("--rebirth-start", type=int, default=100)
    ap.add_argument("--rebirth-k", type=int, default=12)
    ap.add_argument("--lam", type=float, default=0.1)
    ap.add_argument("--margin", type=float, default=0.5)
    ap.add_argument("--work-root", default=None)
    ap.add_argument("--out-dir", default=str(AGENT_DIR / "mesures"))
    ap.add_argument("--force-rebirth", action="store_true",
                    help="bourgeon : renaître même si aucun neurone n'est mort")
    ap.add_argument("--save-ckpt", action="store_true")
    ap.add_argument("--ckpt-dir", default=str(AGENT_DIR / "work" / "ckpt"))
    args = ap.parse_args()

    torch.set_num_threads(1)
    seed = args.seed
    tag = f"{args.arm}_s{seed}"
    guard = MemoryGuard(tag).start()
    started = time.monotonic()
    work_root = resolve_work_root(args.work_root)
    bench_sha = verify_benches()
    if time.monotonic() - started > 30:
        return 43

    model = make_arm_model(work_root, seed, args.arm)
    if args.arm == "bourgeon":
        model.mlp.track_grad = True
    else:
        model.mlp.track_grad = False
    model.mlp.use_consolide = (args.arm == "consolide")
    if args.arm == "consolide":
        model.mlp.prev_out.copy_(model.mlp.out.weight.detach())
    tok, data = load_inputs(work_root)
    rows = {m: load_bench_rows(f"{m}.csv") for m in METRICS}
    for m, n in (("wiki_ext", 232), ("wiki_large", 116)):
        assert len(rows[m]) == n, (m, len(rows[m]))

    opt = torch.optim.AdamW([{"params": model.bridge_params(), "lr": args.lr}],
                            weight_decay=WEIGHT_DECAY)
    params = model.param_counts()
    macs = model.macs_per_token()

    model.train()
    first_loss = first_ce = None
    last = {}
    losses = []
    anti_stats_sum = {"ce": 0.0, "hinge_mean": 0.0, "active_fraction": 0.0,
                      "wrong_is_argmax_fraction": 0.0}
    anti_n = 0
    cons_sum = {"u_mean": 0.0, "u_abs_mean": 0.0, "m_std": 0.0, "m_min": 0.0, "m_max": 0.0}
    cons_n = 0
    rebirths = []
    utility_trace = []

    for step in range(1, args.steps + 1):
        if time.monotonic() - started > 280.0:
            print(f"[{tag}] abandon: garde de temps interne atteinte", flush=True)
            return 43
        x, y, _ = token_batch(data, BATCH_SIZE, SEQ_LEN, START_BATCH + step, seed=seed)
        opt.zero_grad(set_to_none=True)
        model.mlp._last_hn = None
        logits = model(x)["logits"]
        if args.arm == "anti":
            loss, astats = anti_loss(logits, y, model.label_smoothing,
                                     margin=args.margin, lam=args.lam)
            ce_val = astats["ce"]
            for k in anti_stats_sum:
                anti_stats_sum[k] += astats[k]
            anti_n += 1
        else:
            flat_logits = logits.reshape(-1, logits.shape[-1])
            flat_y = y.reshape(-1)
            loss = F.cross_entropy(flat_logits, flat_y,
                                   label_smoothing=model.label_smoothing)
            ce_val = float(loss.detach())
        loss.backward()

        if args.arm == "bourgeon" and step >= args.rebirth_start \
                and step % args.rebirth_every == 0 and step < args.steps:
            hn_grad = None
            if model.mlp._last_hn is not None and model.mlp._last_hn.grad is not None:
                hn_grad = model.mlp._last_hn.grad
            info = rebirth_neurons(model.mlp, opt, args.rebirth_k, hn_grad)
            info["step"] = step
            rebirths.append(info)

        gnorm = float(torch.nn.utils.clip_grad_norm_(model.bridge_params(), CLIP))
        if args.arm == "consolide":
            cstats = consolide_credit(model.mlp)
            for k in cons_sum:
                cons_sum[k] += cstats.get(k, 0.0)
            cons_n += 1
            old_inp = model.mlp.inp.weight.detach().clone()
            old_bias = model.mlp.inp.bias.detach().clone()
            old_out = model.mlp.out.weight.detach().clone()
            opt.step()
            m = model.mlp.meta_m
            with torch.no_grad():
                model.mlp.inp.weight.copy_(old_inp + m.unsqueeze(1) * (model.mlp.inp.weight - old_inp))
                model.mlp.inp.bias.copy_(old_bias + m * (model.mlp.inp.bias - old_bias))
                model.mlp.out.weight.copy_(old_out + m.unsqueeze(0) * (model.mlp.out.weight - old_out))
                model.mlp.prev_out.copy_(old_out)
        else:
            opt.step()
        losses.append(float(loss.detach()))
        if first_loss is None:
            first_loss = float(loss.detach())
            first_ce = float(ce_val)
        last = {"step": step, "loss": float(loss.detach()), "ce": float(ce_val),
                "grad_norm": gnorm}
        if args.arm == "bourgeon" and (step in (1, 100, 200, 300, args.steps)):
            utility_trace.append({
                "step": step, "u_min": float(model.mlp.utility.min()),
                "u_median": float(model.mlp.utility.median()),
                "u_max": float(model.mlp.utility.max()),
            })
        if step <= 2 or step % 100 == 0 or step == args.steps:
            print(f"[{tag}] {step}/{args.steps} loss {float(loss.detach()):.4f} "
                  f"ce {float(ce_val):.4f} g {gnorm:.3f} "
                  f"{time.monotonic()-started:.1f}s rss {guard.peak:.3f}", flush=True)

    if args.save_ckpt:
        ckpt_dir = Path(args.ckpt_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save({"model": model.state_dict(), "seed": seed, "arm": args.arm,
                    "hidden": BRIDGE_HIDDEN, "steps": args.steps}, ckpt_dir / f"{tag}.pt")
        print(f"[{tag}] checkpoint sauvegardé (hors dépôt)", flush=True)

    if time.monotonic() - started > 270.0:
        print(f"[{tag}] abandon avant éval: garde de temps interne", flush=True)
        return 43

    model.eval()
    ev = {}
    with torch.no_grad():
        for m in METRICS:
            r = evaluate_phrases_batched(model, tok, rows[m], batch_size=16)
            ev[m] = {"bpc": r["test_bpc"], "tokens": r["test_tokens"],
                     "phrases": r["test_phrases"]}
    eval_seconds = time.monotonic() - started

    out = {
        "arm": args.arm, "seed": seed, "variant": args.arm,
        "protocol": {
            "base": f"base_s{seed}.pt (2800 pas, gelé)",
            "phase": "frozen bridge only",
            "start_batch": START_BATCH, "steps": args.steps,
            "lr_bridge": args.lr, "weight_decay": WEIGHT_DECAY, "clip": CLIP,
            "batch_size": BATCH_SIZE, "seq_len": SEQ_LEN, "threads": 1,
            "label_smoothing": model.label_smoothing,
        },
        "hyper": {
            "rebirth_every": args.rebirth_every if args.arm == "bourgeon" else None,
            "rebirth_start": args.rebirth_start if args.arm == "bourgeon" else None,
            "rebirth_k": args.rebirth_k if args.arm == "bourgeon" else None,
            "lam": args.lam if args.arm == "anti" else None,
            "margin": args.margin if args.arm == "anti" else None,
            "eta_m": 0.002 if args.arm == "consolide" else None,
            "kappa": 2.0 if args.arm == "consolide" else None,
        },
        "params": params,
        "macs_per_token": macs,
        "bench_sha": bench_sha,
        "first_step_loss": first_loss, "first_step_ce": first_ce,
        "first10_loss_mean": sum(losses[:10]) / min(10, len(losses)),
        "last50_loss_mean": sum(losses[-50:]) / min(50, len(losses)),
        "last_step": last,
        "eval": ev,
        "gates": model.gates_info(),
        "rebirths": rebirths,
        "utility_trace": utility_trace,
        "anti_stats": ({k: v / max(anti_n, 1) for k, v in anti_stats_sum.items()}
                       if args.arm == "anti" else None),
        "consolide_stats": ({
            **{k: v / max(cons_n, 1) for k, v in cons_sum.items()},
            "m_final_std": float(model.mlp.meta_m.std()),
            "m_final_min": float(model.mlp.meta_m.min()),
            "m_final_max": float(model.mlp.meta_m.max()),
            "frac_below_095": float((model.mlp.meta_m < 0.95).float().mean()),
            "frac_above_105": float((model.mlp.meta_m > 1.05).float().mean()),
        } if args.arm == "consolide" else None),
        "totals": {
            "peak_rss_gib": max(guard.stop(), peak_rss_gib()),
            "wall_seconds": time.monotonic() - started,
            "wall_guard_ok_300s": (time.monotonic() - started) <= 300.0,
        },
    }
    if time.monotonic() - started > 300.0:
        print(f"[{tag}] abandon final: run > 5 min", flush=True)
        return 43
    out_path = Path(args.out_dir) / f"{args.arm}_s{seed}.json"
    save_json(out_path, out)
    print(f"[{tag}] FINAL ce_first {first_ce:.4f} "
          f"wiki_ext {ev['wiki_ext']['bpc']:.6f} "
          f"wiki_large {ev['wiki_large']['bpc']:.6f} "
          f"params {params['total']} rss {out['totals']['peak_rss_gib']:.3f} "
          f"wall {out['totals']['wall_seconds']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
