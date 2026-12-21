"""Prototype de mesure — auto-distillation « born-again » sur le pont dense 384.

But : premier signal mesuré pour la proposition n°5 (auto-distillation progressive).
Protocole apparié au contrôle `arm_base384_s0` (sprint-ponts) :
  - socle gelé base_s0.pt ; pont DenseBridgeMLP 384 (init graine 0), 400 pas,
    lots 2801..3200, batch 8, seq 128, lr 3e-3, AdamW wd 0.01, clip 1.0, 1 thread ;
  - enseignant gelé = checkpoint `work/full/sprint_base384_s0.pt` (contrôle entraîné
    400 pas sur les mêmes lots, même architecture, même init) ;
  - élève = pont neuf (même init que le contrôle), perte
      CE(logits_élève, y) + lambda * T^2 * KL(softmax(logits_enseignant/T) || softmax(logits_élève/T))
    avec T = 2.0, lambda = 1.0 ; le forward enseignant est fait sous torch.no_grad().
Contrôle : valeurs commitées `arm_base384_s0.json` (clean_large 1.896100, clean_ext 2.054498,
val_sub256 1.926893). Un seul bras, une seule graine : signal exploratoire.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import psutil
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
AGENT_DIR = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from proto_attn import PulseAttn, resolve_sprint_root  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--hidden", type=int, default=384)
    ap.add_argument("--temp", type=float, default=2.0)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--sprint-root", default=None)
    args = ap.parse_args()
    sprint_root = resolve_sprint_root(args.sprint_root)
    src = sprint_root / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    from common import (
        MemoryGuard, evaluate_phrases_batched, evaluate_val_batched, load_inputs,
        make_cfg, peak_rss_gib, save_json,
    )
    from pulse.langue import build_model
    from pulse.tokenizer import token_batch

    torch.set_num_threads(1)
    seed, steps = args.seed, args.steps
    tag = f"proto_distill_s{seed}"
    guard = MemoryGuard(tag).start()
    t0 = time.time()

    payload = torch.load(sprint_root / "work" / "base" / f"base_s{seed}.pt", map_location="cpu",
                         weights_only=False)
    cfg = make_cfg(seed, max_steps=2800)

    def frozen_base():
        b = build_model(cfg)
        b.load_state_dict(payload["model"], strict=True)
        b.eval()
        for p in b.parameters():
            p.requires_grad = False
        return b

    teacher = PulseAttn(frozen_base(), variant="base384", hidden=args.hidden, seed=seed)
    ck = torch.load(sprint_root / "work" / "full" / f"sprint_base384_s{seed}.pt",
                    map_location="cpu", weights_only=False)
    teacher.load_state_dict(ck["model"], strict=True)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    base = frozen_base()
    model = PulseAttn(base, variant="base384", hidden=args.hidden, seed=seed)
    for p in model.base.parameters():
        p.requires_grad = False
    for p in model.bridge_params():
        p.requires_grad = True

    tok, data = load_inputs()
    opt = torch.optim.AdamW([{"params": model.bridge_params(), "lr": args.lr}], weight_decay=0.01)
    work_logs = AGENT_DIR / "work" / "logs"
    work_logs.mkdir(parents=True, exist_ok=True)
    log_fh = (work_logs / f"{tag}.jsonl").open("w", encoding="utf-8")

    model.train()
    train_t0 = time.time()
    first_loss = None
    last = {}
    for step in range(1, steps + 1):
        x, y, _ = token_batch(data, 8, 128, 2800 + step, seed=seed)
        opt.zero_grad(set_to_none=True)
        logits = model(x)["logits"]
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        with torch.no_grad():
            tl = teacher(x)["logits"]
            p_t = F.softmax(tl / args.temp, dim=-1).reshape(-1, tl.shape[-1])
        # hors no_grad : le gradient de KL doit remonter dans l'élève
        log_p_s = F.log_softmax(logits / args.temp, dim=-1).reshape(-1, logits.shape[-1])
        kl = F.kl_div(log_p_s, p_t, reduction="batchmean") * (args.temp ** 2)
        if not kl.requires_grad:
            raise RuntimeError("KL sans gradient : le terme de distillation serait ignoré")
        loss = ce + args.lam * kl
        loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(model.bridge_params(), 1.0))
        opt.step()
        if first_loss is None:
            first_loss = float(loss.detach())
        if step <= 2 or step % 100 == 0 or step == steps:
            row = {"tag": tag, "step": step, "batch": 2800 + step, "loss": float(loss.detach()),
                   "ce": float(ce.detach()), "kl": float(kl.detach()), "grad_norm": gnorm,
                   "elapsed_s": time.time() - train_t0, "rss_gib": guard.peak}
            log_fh.write(json.dumps(row) + "\n")
            log_fh.flush()
            print(f"[{tag}] {step}/{steps} ce {row['ce']:.4f} kl {row['kl']:.4f} g {gnorm:.3f} "
                  f"{row['elapsed_s']:.1f}s rss {guard.peak:.3f}", flush=True)
        last = row
    train_seconds = time.time() - train_t0

    eval_t0 = time.time()
    model.eval()
    with torch.no_grad():
        val_sub = evaluate_val_batched(model, data, 128, max_windows=256, batch_size=8)
        rows_clean_large = list(csv.DictReader(
            (sprint_root / "work" / "clean" / "test_large_v3_clean.csv").open(encoding="utf-8")))
        rows_clean_ext = list(csv.DictReader(
            (sprint_root / "work" / "clean" / "test_ext_v6_clean.csv").open(encoding="utf-8")))
        ev = {}
        for name, rows in (("clean_large", rows_clean_large), ("clean_ext", rows_clean_ext)):
            r = evaluate_phrases_batched(model, tok, rows, batch_size=16)
            ev[name] = {"bpc": r["test_bpc"], "tokens": r["test_tokens"], "phrases": r["test_phrases"]}
    metrics = {
        "arm": "distill", "seed": seed, "hidden": args.hidden,
        "protocol": {
            "base": f"base_s{seed}.pt (2800 pas)", "phase": "frozen bridge only",
            "start_batch": 2800, "steps": steps, "lr_bridge": args.lr,
            "weight_decay": 0.01, "clip": 1.0, "batch_size": 8, "seq_len": 128, "threads": 1,
            "teacher": f"sprint_base384_s{seed}.pt (contrôle, gelé)",
            "temperature": args.temp, "lambda_kl": args.lam,
            "control": "sprint-ponts/agents/sprint-ponts/mesures/arm_base384_s*.json",
            "criterion": "banc propre externe (232 phrases, 10 818 jetons)",
            "note": "mêmes socles, mêmes lots 2801..3200, mêmes pas, même lr ; "
                    "ajout d'une perte KL vers le contrôle entraîné (born-again)",
        },
        "params": model.param_counts(),
        "first_step_loss": first_loss,
        "train_seconds": train_seconds,
        "val_sub256_bpc": val_sub["val_bpc"],
        "eval": ev,
        "last_step": last,
        "eval_seconds": time.time() - eval_t0,
        "totals": {"seconds": time.time() - t0, "peak_rss_gib": max(guard.stop(), peak_rss_gib())},
    }
    out_dir = AGENT_DIR / "mesures"
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(out_dir / f"proto_distill_s{seed}.json", metrics)
    torch.save({"model": model.state_dict(), "seed": seed},
               AGENT_DIR / "work" / f"{tag}.pt")
    log_fh.close()
    print(f"[{tag}] FINAL val_sub256 {metrics['val_sub256_bpc']:.6f} "
          f"clean_large {ev['clean_large']['bpc']:.6f} clean_ext {ev['clean_ext']['bpc']:.6f} "
          f"train {train_seconds:.1f}s total {metrics['totals']['seconds']:.1f}s "
          f"rss {metrics['totals']['peak_rss_gib']:.3f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
