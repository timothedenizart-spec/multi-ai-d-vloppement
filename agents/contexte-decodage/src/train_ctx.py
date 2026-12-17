"""Entraînement des trois bras (ordre B, budget égal) — contexte-décodage.

Arms :
- ctrl : socle P.U.L.S.E. seul, 600 pas conjoints (batchs 3601..4200, lr 1,5e-3, CE_LM).
- ref  : référence v6 retenue = MLP dense 48->384->48 seul (sans clé ni mémoire) :
         600 pas conjoints (lr socle 1,5e-3, MLP 3e-3) + 800 pas MLP seul (socle gelé,
         lr 3e-3, batchs 2801..3600).
- mtp  : socle + tête MTP récurrente (depth 3, hidden 96, 14 448 p) :
         600 pas conjoints (lr socle 1,5e-3, tête 3e-3, perte CE_LM + 0,3 * CE_MTP)
         + 800 pas tête seule (socle gelé, lr 3e-3, perte CE_MTP, batchs 2801..3600).

Chaque lancement mono-bras est reprenable (checkpoint work/ckpt/{arm}_s{seed}.pt tous les
100 pas) ; l'orchestrateur lance au plus --max-procs processus enfants (1 thread chacun,
garde mémoire 5,80 Gio par processus).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from common import (
    ROOT, MemoryGuard, evaluate_val_batched, load_inputs, load_test_ext_rows,
    load_test_large_rows, load_test_rows, make_cfg, peak_rss_gib, rss_gib, save_json,
)
from pulse.langue import build_model
from pulse.tokenizer import token_batch
from ctx_model import PulseMTP, PulseRef
from eval_ctx import evaluate_all

LR_BASE = 1.5e-3
LR_HEAD = 3e-3
WEIGHT_DECAY = 0.01
GRAD_CLIP = 1.0
JOINT_STEPS = 600
FROZEN_STEPS = 800
JOINT_START_BATCH = 3600
FROZEN_START_BATCH = 2800
MTP_LAMBDA = 0.3
MTP_DEPTH = 3
MTP_HIDDEN = 96
REF_HIDDEN = 384


def build_arm(arm: str, seed: int, smoke: bool = False) -> torch.nn.Module:
    payload = torch.load(ROOT / "work" / "base" / f"base_s{seed}.pt", map_location="cpu",
                         weights_only=False)
    cfg = make_cfg(seed, max_steps=2800)
    base = build_model(cfg)
    base.load_state_dict(payload["model"], strict=True)
    if arm == "ctrl":
        return base
    if arm == "ref":
        torch.manual_seed(seed * 1000 + 77)
        return PulseRef(base, seed=seed, hidden=REF_HIDDEN)
    if arm in ("mtp", "mtp_detach"):
        torch.manual_seed(seed * 1000 + 55)
        return PulseMTP(base, depth=2 if smoke else MTP_DEPTH, hidden=MTP_HIDDEN)
    raise ValueError(f"unknown arm {arm!r}")


def param_groups(model, arm: str, train_base: bool) -> list[dict]:
    pg = []
    if arm == "ctrl":
        if train_base:
            pg.append({"params": list(model.parameters()), "lr": LR_BASE})
        return pg
    if train_base:
        pg.append({"params": list(model.base.parameters()), "lr": LR_BASE})
    if arm == "ref":
        pg.append({"params": model.bridge_params(), "lr": LR_HEAD})
    else:
        pg.append({"params": model.head_params(), "lr": LR_HEAD})
    return pg


def trainable_params(model, arm: str, train_base: bool) -> list[torch.nn.Parameter]:
    out = []
    if train_base or arm == "ctrl":
        out.extend(list(model.parameters()))
    elif arm == "ref":
        out.extend(model.bridge_params())
    else:
        out.extend(model.head_params())
    return [p for p in out if p.requires_grad]


def atomic_torch_save(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def run_single(arm: str, seed: int, smoke: bool = False) -> int:
    torch.set_num_threads(1)
    t0 = time.time()
    out_dir = ROOT / "work" / "full"
    ckpt_dir = ROOT / "work" / "ckpt"
    log_dir = ROOT / "work" / "logs"
    for d in (out_dir, ckpt_dir, log_dir):
        d.mkdir(parents=True, exist_ok=True)
    tag = f"{arm}_s{seed}"
    log_path = log_dir / f"{tag}.jsonl"
    guard = MemoryGuard(f"ctx_{tag}").start()
    tok, data = load_inputs()
    rows40 = load_test_rows()
    rows_large = load_test_large_rows()
    rows_ext = load_test_ext_rows()
    model = build_arm(arm, seed, smoke=smoke)
    if hasattr(model, "base"):
        counts = model.param_counts()
    else:
        n = int(sum(p.numel() for p in model.parameters()))
        counts = {"base": n, "head": 0, "bridge": 0, "total": n}

    joint_steps = 3 if smoke else JOINT_STEPS
    frozen_steps = 2 if smoke else FROZEN_STEPS
    if arm == "ctrl":
        phases = [("joint", JOINT_START_BATCH, joint_steps, True)]
    else:
        phases = [("joint", JOINT_START_BATCH, joint_steps, True),
                  ("frozen", FROZEN_START_BATCH, frozen_steps, False)]
    ckpt_path = ckpt_dir / f"{tag}.pt"
    start_pidx, start_step = 0, 0
    saved_opt = None
    if ckpt_path.exists():
        saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if saved.get("arm") == arm and saved.get("seed") == seed:
            model.load_state_dict(saved["state"], strict=True)
            start_pidx = int(saved.get("pidx", 0))
            start_step = int(saved.get("step_done", 0))
            saved_opt = saved.get("opt")
            print(f"[{tag}] reprise pidx={start_pidx} step_done={start_step}", flush=True)
    metrics = {
        "arm": arm, "seed": seed, "params": counts,
        "order": "B : joint 600 (3601..4200) puis tete/MLP seul 800 (2801..3600)"
                 if arm != "ctrl" else "socle seul 600 (3601..4200)",
        "lr": {"socle": LR_BASE, "tete_ou_mlp": LR_HEAD if arm != "ctrl" else None},
        "loss": {"ctrl": "CE_LM", "ref": "CE_LM",
                 "mtp": f"CE_LM + {MTP_LAMBDA}*CE_MTP (joint), CE_MTP (gele)",
                 "mtp_detach": f"CE_LM + {MTP_LAMBDA}*CE_MTP_detache (joint), CE_MTP (gele)"}[arm],
        "mtp_lambda": MTP_LAMBDA if arm in ("mtp", "mtp_detach") else None,
        "mtp_depth": MTP_DEPTH if arm in ("mtp", "mtp_detach") else None,
        "ref_hidden": REF_HIDDEN if arm == "ref" else None,
        "stages": {}, "log": str(log_path), "ckpt": str(ckpt_path),
    }
    with log_path.open("a", encoding="utf-8") as fh:
        if start_pidx == 0 and start_step == 0:
            fh.write(json.dumps({"event": "start", "arm": arm, "seed": seed,
                                 "params": counts, "smoke": smoke}) + "\n")
        for pidx in range(start_pidx, len(phases)):
            phase, start_batch, n_steps, train_base = phases[pidx]
            for p in model.parameters():
                p.requires_grad = False
            if arm == "ctrl":
                for p in model.parameters():
                    p.requires_grad = True
            else:
                for p in model.base.parameters():
                    p.requires_grad = bool(train_base)
                target = model.bridge_params() if arm == "ref" else model.head_params()
                for p in target:
                    p.requires_grad = True
            pg = param_groups(model, arm, train_base)
            opt = torch.optim.AdamW(pg, weight_decay=WEIGHT_DECAY)
            step_from = start_step if pidx == start_pidx else 0
            if step_from > 0 and saved_opt is not None:
                opt.load_state_dict(saved_opt)
                saved_opt = None
            tp0 = time.time()
            model.train()
            for step in range(step_from + 1, n_steps + 1):
                x, y, _ = token_batch(data, 8, 128, start_batch + step, seed=seed)
                opt.zero_grad(set_to_none=True)
                if arm in ("mtp", "mtp_detach") and not train_base:
                    with torch.no_grad():
                        base_out = model.base(x, return_aux=True)
                        hidden = base_out["hidden"]
                        aux_logits = base_out["aux_logits"]
                    mtp_loss, _ = model.mtp_loss(hidden, y, aux_logits)
                    lm_loss = torch.zeros((), dtype=mtp_loss.dtype)
                    loss = mtp_loss
                else:
                    out = model(x, return_internals=True) if arm in ("mtp", "mtp_detach") else model(x)
                    logits = out["logits"]
                    lm_loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                              y.reshape(-1))
                    if arm == "mtp":
                        mtp_loss, _ = model.mtp_loss(out["hidden"], y, out["aux_logits"])
                        loss = lm_loss + MTP_LAMBDA * mtp_loss
                    elif arm == "mtp_detach":
                        mtp_loss, _ = model.mtp_loss_detached(out["hidden"], y, out["aux_logits"])
                        loss = lm_loss + MTP_LAMBDA * mtp_loss
                    else:
                        mtp_loss = torch.zeros((), dtype=lm_loss.dtype)
                        loss = lm_loss
                loss.backward()
                trainable = trainable_params(model, arm, train_base)
                gnorm = float(torch.nn.utils.clip_grad_norm_(trainable, GRAD_CLIP))
                opt.step()
                if step <= 3 or step % 100 == 0 or step == n_steps:
                    row = {
                        "event": "step", "phase": phase, "step": step, "n_steps": n_steps,
                        "batch": start_batch + step,
                        "lm_loss": float(lm_loss.detach()),
                        "mtp_loss": float(mtp_loss.detach()) if arm in ("mtp", "mtp_detach") else None,
                        "loss": float(loss.detach()), "grad_norm": gnorm,
                        "elapsed_s": time.time() - t0, "phase_s": time.time() - tp0,
                        "rss_gib": guard.peak,
                    }
                    fh.write(json.dumps(row) + "\n")
                    fh.flush()
                    print(f"[{tag} {phase}] {step}/{n_steps} loss {row['loss']:.4f} "
                          f"lm {row['lm_loss']:.4f} mtp {row['mtp_loss']} "
                          f"g {gnorm:.3f} {row['elapsed_s']:.1f}s", flush=True)
                if step % 100 == 0 or step == n_steps:
                    if step < n_steps:
                        atomic_torch_save({
                            "arm": arm, "seed": seed, "pidx": pidx, "step_done": step,
                            "state": model.state_dict(), "opt": opt.state_dict(),
                        }, ckpt_path)
            metrics["stages"][phase] = {
                "train_seconds": time.time() - tp0,
                "steps": n_steps, "start_batch": start_batch,
                "train_base": train_base,
                "final_lm_loss": float(lm_loss.detach()),
                "final_mtp_loss": float(mtp_loss.detach()) if arm in ("mtp", "mtp_detach") else None,
            }
            atomic_torch_save({
                "arm": arm, "seed": seed, "pidx": pidx + 1, "step_done": 0,
                "state": model.state_dict(), "opt": None,
            }, ckpt_path)
            start_step = 0
            saved_opt = None

    # Évaluations finales (complètes sauf smoke)
    model.eval()
    max_windows = 32 if smoke else None
    max_phrases = 4 if smoke else None
    ev = evaluate_all(model, tok, data, rows40, rows_large, rows_ext,
                      max_windows=max_windows, max_phrases=max_phrases)
    metrics["final"] = {
        "val_full_bpc": ev["val_full"]["bpc"], "val_full_top1": ev["val_full"]["top1"],
        "val_full_tokens": ev["val_full"]["tokens"],
        "val_sub256_bpc": ev["val_sub256"]["bpc"], "val_sub256_top1": ev["val_sub256"]["top1"],
        "test40_bpc": ev["test40"]["bpc"], "test40_top1": ev["test40"]["top1"],
        "test_large_bpc": ev["test_large"]["bpc"], "test_large_top1": ev["test_large"]["top1"],
        "test_large_tokens": ev["test_large"]["tokens"],
        "test_large_phrases": ev["test_large"]["phrases"],
        "test_ext_bpc": ev["test_ext"]["bpc"], "test_ext_top1": ev["test_ext"]["top1"],
        "test_ext_tokens": ev["test_ext"]["tokens"],
        "test_ext_phrases": ev["test_ext"]["phrases"],
    }
    peak = guard.stop()
    metrics["totals"] = {
        "seconds": time.time() - t0, "peak_rss_gib": max(peak, peak_rss_gib()),
        "peak_rss_gib_proc": peak_rss_gib(), "smoke": smoke,
        "threads": 1, "torch": torch.__version__,
    }
    if smoke:
        save_json(ROOT / "work" / f"smoke_{tag}.json", metrics)
    else:
        torch.save({"state": model.state_dict(), "arm": arm, "seed": seed,
                    "depth": MTP_DEPTH if arm in ("mtp", "mtp_detach") else None,
                    "cfg": make_cfg(seed, max_steps=2800).to_dict(),
                    "params": counts}, out_dir / f"{tag}.pt")
        save_json(ROOT / "mesures" / f"arm_{tag}.json", metrics)
    print(f"[{tag}] FINAL val_full {metrics['final']['val_full_bpc']:.6f} "
          f"test40 {metrics['final']['test40_bpc']:.6f} "
          f"large {metrics['final']['test_large_bpc']:.6f} "
          f"ext {metrics['final']['test_ext_bpc']:.6f} "
          f"top1 {metrics['final']['val_full_top1']:.4f} "
          f"rss {metrics['totals']['peak_rss_gib']:.3f} "
          f"{metrics['totals']['seconds']:.1f}s", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--single", action="store_true")
    ap.add_argument("--arm", default="ctrl")
    ap.add_argument("--arms", default="ctrl,ref,mtp")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--max-procs", type=int, default=2)
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.single:
        return run_single(args.arm, args.seed, smoke=args.smoke)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    pending = []
    for seed in seeds:
        for arm in arms:
            out_json = ROOT / "mesures" / f"arm_{arm}_s{seed}.json"
            if args.skip_existing and out_json.exists():
                print(f"[orch] skip existing {arm} s{seed}", flush=True)
                continue
            pending.append((arm, seed))
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    log_dir = ROOT / "work" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    running = []
    rc = 0
    while pending or running:
        while pending and len(running) < max(1, args.max_procs):
            arm, seed = pending.pop(0)
            cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "--single",
                   "--arm", arm, "--seed", str(seed)]
            if args.smoke:
                cmd.append("--smoke")
            logf = (log_dir / f"{arm}_s{seed}.out.log").open("a", encoding="utf-8")
            p = subprocess.Popen(cmd, cwd=str(ROOT), stdout=logf, stderr=subprocess.STDOUT,
                                 env=env)
            running.append((arm, seed, p, logf))
            print(f"[orch] start {arm} s{seed} (actifs {len(running)}, attente {len(pending)})",
                  flush=True)
        time.sleep(0.5)
        for item in list(running):
            arm, seed, p, logf = item
            code = p.poll()
            if code is not None:
                logf.close()
                running.remove(item)
                print(f"[orch] fin {arm} s{seed} code={code}", flush=True)
                if code != 0:
                    rc = max(rc, code or 1)
    print(f"[orch] TERMINE rc={rc}", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
