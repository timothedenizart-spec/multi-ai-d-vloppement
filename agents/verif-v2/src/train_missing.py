"""Réentraîne un bras v6 manquant (même code, graines, budget) avec reprise sur disque.

Reproduit exactement la boucle de train_v6.run_one (agents/assemblage-v6/src/train_v6.py) :
- même construction du modèle (build_model(make_cfg(seed, max_steps=2800)), chargement
  du socle work/base/base_s{seed}.pt, puis PulseV6(base, seed=seed, variant=arm)) ;
- ordre B : joint 600 pas (batchs 3601..4200, lr socle 1.5e-3 / ponts 3e-3) puis
  gelé 800 pas (batchs 2801..3600, socle figé, lr ponts 3e-3) ;
- AdamW wd 0.01 recréé par phase, clip 1.0 global sur les paramètres entraînables ;
- perte CE_LM + 1.0*CE_key si le bras a une clé, sinon CE_LM ;
- sortie : work/full/v6_{arm}_s{seed}.pt (même format), mesures dans
  agents/verif-v2/mesures/retrain/ (jamais dans agents/assemblage-v6/mesures).

Reprise : état complet (poids, optimiseur, phase, pas) sauvé toutes les 50 pas dans
work/retrain/{arm}_s{seed}_resume.pt. Relancer la même commande reprend au pas suivant.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[3]
V6 = REPO / "agents" / "assemblage-v6"
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(V6 / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent / "shims"))
os.chdir(V6)

from common import (  # noqa: E402
    MemoryGuard, load_inputs, load_task_labels, make_cfg, peak_rss_gib, save_json,
)
from pulse.langue import build_model  # noqa: E402
from pulse.tokenizer import token_batch  # noqa: E402
from v6_model import PulseV6  # noqa: E402

AUX_WEIGHT = 1.0
LR_BASE = 1.5e-3
LR_BRIDGE = 3e-3
JOINT_STEPS = 600
FROZEN_STEPS = 800
SAVE_EVERY = 50


def phases_for(arm: str):
    ph = [("joint", 3600, JOINT_STEPS, True)]
    if arm != "ctrl":
        ph.append(("frozen", 2800, FROZEN_STEPS, False))
    return ph


def make_opt(model: PulseV6, train_base: bool):
    pg = []
    if train_base:
        pg.append({"params": model.base_params(), "lr": LR_BASE})
    if model.bridge_params():
        pg.append({"params": model.bridge_params(), "lr": LR_BRIDGE})
    return torch.optim.AdamW(pg, weight_decay=0.01)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--save-every", type=int, default=SAVE_EVERY)
    args = ap.parse_args()
    torch.set_num_threads(1)
    arm, seed = args.arm, args.seed
    final_ckpt = V6 / "work" / "full" / f"v6_{arm}_s{seed}.pt"
    metrics_path = HERE / "mesures" / "retrain" / f"arm_{arm}_s{seed}.json"
    if final_ckpt.exists() and metrics_path.exists():
        print(f"[train] skip existing {arm} s{seed}", flush=True)
        return 0
    resume_path = V6 / "work" / "retrain" / f"{arm}_s{seed}_resume.pt"
    resume_path.parent.mkdir(parents=True, exist_ok=True)
    log_path = V6 / "work" / "logs" / f"v2_retrain_{arm}_s{seed}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_fh = log_path.open("a", encoding="utf-8")

    def log(msg: str):
        print(msg, flush=True)
        log_fh.write(msg + "\n")
        log_fh.flush()

    guard = MemoryGuard(f"v2_train_{arm}_s{seed}").start()
    tok, data = load_inputs()
    task_labels = load_task_labels()
    base_payload = torch.load(V6 / "work" / "base" / f"base_s{seed}.pt",
                              map_location="cpu", weights_only=False)
    cfg = make_cfg(seed, max_steps=2800)
    base = build_model(cfg)
    base.load_state_dict(base_payload["model"], strict=True)
    base.eval()
    model = PulseV6(base, seed=seed, variant=arm)
    model.eval()

    phases = phases_for(arm)
    saved = torch.load(resume_path, map_location="cpu", weights_only=False) if resume_path.exists() else None
    start_phase = 0
    start_step = 1
    opt_state = None
    if saved is not None:
        model.load_state_dict(saved["model"], strict=True)
        start_phase = int(saved["phase_idx"])
        start_step = int(saved["step_done"]) + 1
        opt_state = saved.get("opt")
        log(f"[train {arm} s{seed}] reprise phase {phases[start_phase][0]} pas {start_step} "
            f"(sauvegarde {time.strftime('%H:%M:%S')})")

    t0 = time.time()
    phase_info = {}
    for pi in range(start_phase, len(phases)):
        phase, start_batch, n_steps, train_base = phases[pi]
        for p in model.base.parameters():
            p.requires_grad = bool(train_base)
        for p in model.bridge_params():
            p.requires_grad = True
        opt = make_opt(model, train_base)
        first = start_step if pi == start_phase else 1
        if pi == start_phase and opt_state is not None:
            opt.load_state_dict(opt_state)
        model.train()
        tp0 = time.time()
        steps_done_before = (first - 1)
        for step in range(first, n_steps + 1):
            x, y, _ = token_batch(data, 8, 128, start_batch + step, seed=seed)
            opt.zero_grad(set_to_none=True)
            out = model(x, return_internals=True)
            lm = F.cross_entropy(out["logits"].reshape(-1, out["logits"].shape[-1]),
                                 y.reshape(-1))
            if model.key is not None:
                tgt = task_labels[y]
                key_ce = F.cross_entropy(out["key_task_logits"].reshape(-1, 10), tgt.reshape(-1))
                loss = lm + AUX_WEIGHT * key_ce
            else:
                key_ce = torch.zeros((), dtype=lm.dtype)
                loss = lm
            loss.backward()
            trainable = [p for p in model.parameters() if p.requires_grad]
            gnorm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0))
            opt.step()
            if step % 20 == 0 or step == n_steps or step == first:
                el = time.time() - tp0
                sp = el / max(1, step - steps_done_before)
                log(f"[train {arm} s{seed} {phase}] {step}/{n_steps} lm {float(lm.detach()):.4f} "
                    f"key {float(key_ce.detach()):.4f} g {gnorm:.3f} {sp:.2f}s/pas "
                    f"reste {(n_steps - step) * sp / 60:.1f} min rss {guard.peak:.3f}")
            if step % args.save_every == 0 or step == n_steps:
                torch.save({
                    "model": model.state_dict(), "opt": opt.state_dict(),
                    "phase_idx": pi, "step_done": step, "arm": arm, "seed": seed,
                    "saved_at": time.time(),
                }, resume_path)
        phase_info[phase] = {"seconds": time.time() - tp0, "steps": n_steps}
        start_step = 1
        opt_state = None

    model.eval()
    payload = {"model": model.state_dict(), "seed": seed, "cfg": cfg.to_dict(),
               "variant": arm, "stage": "B_final"}
    torch.save(payload, final_ckpt)
    metrics = {
        "arm": arm, "seed": seed, "variant": arm,
        "params": model.param_groups_counts(),
        "loss": "CE_LM" if model.key is None else f"CE_LM + {AUX_WEIGHT} * CE_key",
        "lr": {"socle_joint": LR_BASE, "ponts": LR_BRIDGE},
        "order": "B : joint 600 (3601..4200) puis frozen 800 (2801..3600)",
        "phases": phase_info,
        "gates": model.gates_info(),
        "seconds_total": time.time() - t0,
        "peak_rss_gib": guard.stop(),
        "peak_rss_gib_proc": peak_rss_gib(),
        "note": "réentraînement verif-v2, même code/boucle/graines/budget que train_v6.py",
    }
    save_json(metrics_path, metrics)
    log(f"[train {arm} s{seed}] FINI {metrics['seconds_total']:.1f}s rss {metrics['peak_rss_gib']:.3f}")
    log_fh.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
