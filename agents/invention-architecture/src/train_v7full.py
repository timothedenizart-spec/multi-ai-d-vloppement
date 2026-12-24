"""Protocole complet v7 par phases (ordre B) pour le bras ANTI et le contrôle.

- Phase `joint` : 600 pas conjoints, lots 3601..4200, lr socle 1,5e-3, lr pont 3e-3,
  socle dégelé + pont entraînés ensemble.
- Phase `frozen` : 800 pas gelés, lots 2801..3600, socle figé, lr pont 3e-3.
- AdamW wd 0,01, clip 1,0, batch 8, séquence 128, 1 thread, lissage 0,05,
  évaluation CE non lissée sur wiki_ext / wiki_large (batch 16).
- Chaque phase est un processus distinct (< 5 min) ; l'état du modèle est sauvé hors
  dépôt dans work/ckpt après la phase jointe, ce qui permet de reprendre la phase gelée
  sans changer le protocole (l'optimiseur est recréé au changement de phase dans le
  protocole v7 d'origine).
- lblocage : par défaut contrôle (CE lissée seule) ou bras anti (CE lissée +
  lam * marge contrastive sur l'erreur top-1 propre).

Aucun poids n'est écrit dans le dépôt. Garde mémoire 5,80 Go.
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from common import (
    AGENT_DIR, MemoryGuard, evaluate_phrases_batched, load_bench_rows, load_inputs,
    make_cfg, peak_rss_gib, resolve_work_root, save_json, load_json, verify_benches,
)
from pulse.langue import build_model as build_pulse_model
from pulse.tokenizer import token_batch
from models_arch import BRIDGE_HIDDEN, PulseArch, anti_loss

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
METRICS = ("wiki_ext", "wiki_large")


def make_model(work_root: Path, seed: int, arm: str) -> PulseArch:
    payload = torch.load(work_root / "base" / f"base_s{seed}.pt", map_location="cpu",
                         weights_only=False)
    cfg = make_cfg(seed, max_steps=2800)
    base = build_pulse_model(cfg)
    base.load_state_dict(payload["model"], strict=True)
    base.eval()
    for p in base.parameters():
        p.requires_grad = False
    model = PulseArch(base, arm=("anti" if arm == "anti" else "ctrl"))
    model.eval()
    return model


def run_phase(model: PulseArch, opt: torch.optim.Optimizer, data, seed: int, phase: str,
              n_steps: int, start_batch: int, args, guard, t_phase0: float) -> dict:
    tp = time.time()
    last_loss = float("nan")
    last_ce = float("nan")
    anti_sum = {"ce": 0.0, "hinge_mean": 0.0, "active_fraction": 0.0,
                "wrong_is_argmax_fraction": 0.0}
    anti_n = 0
    losses = []
    for step in range(1, n_steps + 1):
        x, y, _ = token_batch(data, BATCH_SIZE, SEQ_LEN, start_batch + step, seed=seed)
        opt.zero_grad(set_to_none=True)
        model.mlp._last_hn = None
        logits = model(x)["logits"]
        if args.arm == "anti":
            loss, astats = anti_loss(logits, y, model.label_smoothing,
                                     margin=args.margin, lam=args.lam)
            ce_val = astats["ce"]
            for k in anti_sum:
                anti_sum[k] += astats[k]
            anti_n += 1
        else:
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                   y.reshape(-1), label_smoothing=model.label_smoothing)
            ce_val = float(loss.detach())
        loss.backward()
        trainable = [p for p in model.parameters() if p.requires_grad]
        gnorm = float(torch.nn.utils.clip_grad_norm_(trainable, CLIP))
        opt.step()
        losses.append(float(loss.detach()))
        last_loss = float(loss.detach())
        last_ce = float(ce_val)
        if step <= 2 or step % 100 == 0 or step == n_steps:
            print(f"[{args.arm}_s{seed} {phase}] {step}/{n_steps} loss {last_loss:.4f} "
                  f"ce {last_ce:.4f} g {gnorm:.3f} {time.time()-tp:.1f}s "
                  f"rss {guard.peak:.3f}", flush=True)
    info = {
        "steps": n_steps, "start_batch": start_batch,
        "train_seconds": time.time() - tp,
        "seconds_per_step": (time.time() - tp) / n_steps,
        "last_loss": last_loss, "last_ce": last_ce,
        "first10_loss_mean": sum(losses[:10]) / min(10, len(losses)),
        "last50_loss_mean": sum(losses[-50:]) / min(50, len(losses)),
    }
    if args.arm == "anti":
        info["anti_stats"] = {k: v / max(anti_n, 1) for k, v in anti_sum.items()}
    return info


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=("ctrl", "anti"), required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--phase", choices=("joint", "frozen", "both"), default="both")
    ap.add_argument("--label", default=None,
                    help="préfixe de sortie (défaut: arm ; pour un balayage: ex. anti_lam005_m050)")
    ap.add_argument("--lam", type=float, default=0.1)
    ap.add_argument("--margin", type=float, default=0.5)
    ap.add_argument("--work-root", default=None)
    ap.add_argument("--out-dir", default=str(AGENT_DIR / "mesures"))
    ap.add_argument("--ckpt-dir", default=str(AGENT_DIR / "work" / "ckpt"))
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()

    torch.set_num_threads(1)
    seed = args.seed
    label = args.label or args.arm
    tag = f"{label}_s{seed}"
    guard = MemoryGuard(tag).start()
    started = time.monotonic()
    work_root = resolve_work_root(args.work_root)
    bench_sha = verify_benches()
    if time.monotonic() - started > 60:
        return 43

    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    joint_ckpt = ckpt_dir / f"v7full_{tag}_joint.pt"
    model = make_model(work_root, seed, args.arm)
    tok, data = load_inputs(work_root)
    rows = {m: load_bench_rows(f"{m}.csv") for m in METRICS}

    stage_log = {}
    phases = []
    if args.phase in ("joint", "both"):
        phases.append(("joint", START_BATCH_JOINT, JOINT_STEPS, True))
    if args.phase in ("frozen", "both"):
        phases.append(("frozen", START_BATCH_FROZEN, FROZEN_STEPS, False))

    # Reprise de la phase gelée depuis le checkpoint joint.
    if args.phase == "frozen" and not args.no_resume and joint_ckpt.exists():
        payload = torch.load(joint_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(payload["model"], strict=True)
        stage_log["joint"] = payload["joint_info"]
        print(f"[{tag}] reprise état joint depuis {joint_ckpt.name}", flush=True)

    for phase, start_batch, n_steps, train_base in phases:
        for p in model.base.parameters():
            p.requires_grad = bool(train_base)
        for p in model.bridge_params():
            p.requires_grad = True
        pg = []
        if train_base:
            pg.append({"params": [p for p in model.base.parameters()], "lr": LR_BASE})
        pg.append({"params": model.bridge_params(), "lr": LR_BRIDGE})
        opt = torch.optim.AdamW(pg, weight_decay=WEIGHT_DECAY)
        model.train()
        info = run_phase(model, opt, data, seed, phase, n_steps, start_batch,
                         args, guard, started)
        stage_log[phase] = info
        if phase == "joint":
            torch.save({
                "model": model.state_dict(), "joint_info": info,
                "seed": seed, "arm": args.arm, "label": label,
                "lam": args.lam, "margin": args.margin,
            }, joint_ckpt)
            print(f"[{tag}] état joint sauvé (hors dépôt)", flush=True)

    # La phase frozen suffit à produire le JSON final ; --phase joint s'arrête après le checkpoint.
    if args.phase == "joint":
        out = {
            "arm": args.arm, "label": label, "seed": seed, "phase_only": "joint",
            "lam": args.lam if args.arm == "anti" else None,
            "margin": args.margin if args.arm == "anti" else None,
            "joint": stage_log.get("joint"),
            "totals": {"peak_rss_gib": max(guard.stop(), peak_rss_gib()),
                       "wall_seconds": time.monotonic() - started,
                       "wall_guard_ok_300s": (time.monotonic() - started) <= 300.0},
        }
        save_json(Path(args.out_dir) / f"v7full_{tag}_jointonly.json", out)
        print(f"[{tag}] FIN phase joint {stage_log['joint']['train_seconds']:.1f}s "
              f"rss {out['totals']['peak_rss_gib']:.3f}", flush=True)
        return 0

    # État final sauvé hors dépôt pour les évaluations de validation (val/E1/calibration).
    final_ckpt = ckpt_dir / f"v7full_{tag}_final.pt"
    torch.save({
        "model": model.state_dict(), "seed": seed, "arm": args.arm, "label": label,
        "lam": args.lam, "margin": args.margin,
        "stages": stage_log,
    }, final_ckpt)
    print(f"[{tag}] état final sauvé (hors dépôt) {final_ckpt.name}", flush=True)

    model.eval()
    ev = {}
    with torch.no_grad():
        for m in METRICS:
            r = evaluate_phrases_batched(model, tok, rows[m], batch_size=16)
            ev[m] = {"bpc": r["test_bpc"], "tokens": r["test_tokens"],
                     "phrases": r["test_phrases"]}
    eval_monotonic = time.monotonic() - started
    out = {
        "arm": args.arm, "label": label, "seed": seed,
        "protocol": {
            "name": "v7 ordre B",
            "joint": {"steps": JOINT_STEPS, "batches": [3601, 4200],
                      "lr_socle": LR_BASE, "lr_bridge": LR_BRIDGE, "socle_gele": False},
            "frozen": {"steps": FROZEN_STEPS, "batches": [2801, 3600],
                       "lr_bridge": LR_BRIDGE, "socle_gele": True},
            "adamw_weight_decay": WEIGHT_DECAY, "clip": CLIP,
            "batch_size": BATCH_SIZE, "seq_len": SEQ_LEN, "threads": 1,
            "label_smoothing": model.label_smoothing,
            "base": f"base_s{seed}.pt (2800 pas)",
        },
        "hyper": {
            "lam": args.lam if args.arm == "anti" else None,
            "margin": args.margin if args.arm == "anti" else None,
        },
        "params": model.param_counts(),
        "macs_per_token": {
            **model.macs_per_token(),
            "total_macs_per_token_v7": 634_819.5,
            "anti_extra_ops_est": 1100 if args.arm == "anti" else 0,
            "ratio_vs_v7": 1.0017 if args.arm == "anti" else 1.0,
        },
        "bench_sha": bench_sha,
        "stages": stage_log,
        "eval": ev,
        "eval_seconds_approx": eval_monotonic - (sum(s["train_seconds"] for s in stage_log.values())
                                                 if stage_log else 0.0),
        "totals": {
            "peak_rss_gib": max(guard.stop(), peak_rss_gib()),
            "wall_seconds": time.monotonic() - started,
            "wall_guard_ok_300s": (time.monotonic() - started) <= 300.0,
        },
    }
    out_path = Path(args.out_dir) / f"v7full_{tag}.json"
    save_json(out_path, out)
    print(f"[{tag}] FINAL ce_first {stage_log.get('frozen', stage_log.get('joint', {})).get('last_ce', float('nan')):.4f} "
          f"wiki_ext {ev['wiki_ext']['bpc']:.6f} wiki_large {ev['wiki_large']['bpc']:.6f} "
          f"params {out['params']['total']} "
          f"train_s {sum(s['train_seconds'] for s in stage_log.values()):.1f} "
          f"rss {out['totals']['peak_rss_gib']:.3f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
