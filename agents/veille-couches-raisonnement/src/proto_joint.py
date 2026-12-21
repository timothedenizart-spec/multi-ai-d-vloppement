"""Prototype de mesure — entraînement conjoint socle + pont (contrôle vs attention).

Question : le résultat nul de l'attention en socle gelé change-t-il quand le socle
est dégelé et entraîné avec le pont ?
  - socle base_s{seed}.pt dégelé + pont DenseBridgeMLP 384 (contrôle `base384`)
    ou pont + CausalAttnBridge 9 312 p (bras `attn`), même init MLP, même init attention
    que proto_attn.py ;
  - deux groupes de paramètres : socle lr 1e-3, pont (+ attention) lr 3e-3 ; AdamW wd 0.01,
    clip 1.0 sur tous les paramètres entraînables, 1 thread ;
  - mêmes lots 2801.., batch 8, seq 128 ; 2 graines ; durée d'un run bornée ≤ 5 min
    (--steps choisi pour cela).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
AGENT_DIR = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from proto_attn import PulseAttn, resolve_sprint_root  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="attn", choices=["attn", "base384"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--lr-socle", type=float, default=1e-3)
    ap.add_argument("--lr-bridge", type=float, default=3e-3)
    ap.add_argument("--hidden", type=int, default=384)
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
    seed, steps, variant = args.seed, args.steps, args.variant
    tag = f"proto_joint_{variant}_s{seed}"
    guard = MemoryGuard(tag).start()
    t0 = time.time()
    payload = torch.load(sprint_root / "work" / "base" / f"base_s{seed}.pt", map_location="cpu",
                         weights_only=False)
    cfg = make_cfg(seed, max_steps=2800)
    base = build_model(cfg)
    base.load_state_dict(payload["model"], strict=True)
    model = PulseAttn(base, variant=variant, hidden=args.hidden, seed=seed)
    for p in model.parameters():
        p.requires_grad = True
    bridge_ids = {id(p) for p in model.bridge_params()}
    socle_params = [p for p in model.parameters() if id(p) not in bridge_ids]
    bridge_params = [p for p in model.bridge_params() if p.requires_grad]
    all_params = socle_params + bridge_params

    tok, data = load_inputs()
    opt = torch.optim.AdamW([
        {"params": socle_params, "lr": args.lr_socle},
        {"params": bridge_params, "lr": args.lr_bridge},
    ], weight_decay=0.01)
    logs = AGENT_DIR / "work" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    log_fh = (logs / f"{tag}.jsonl").open("w", encoding="utf-8")

    model.train()
    train_t0 = time.time()
    first_loss = None
    last = {}
    for step in range(1, steps + 1):
        x, y, _ = token_batch(data, 8, 128, 2800 + step, seed=seed)
        opt.zero_grad(set_to_none=True)
        logits = model(x)["logits"]
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(all_params, 1.0))
        opt.step()
        if first_loss is None:
            first_loss = float(loss.detach())
        if step <= 2 or step % 50 == 0 or step == steps:
            row = {"tag": tag, "step": step, "batch": 2800 + step,
                   "lm_loss": float(loss.detach()), "grad_norm": gnorm,
                   "elapsed_s": time.time() - train_t0, "rss_gib": guard.peak}
            log_fh.write(json.dumps(row) + "\n")
            log_fh.flush()
            print(f"[{tag}] {step}/{steps} lm {row['lm_loss']:.4f} g {gnorm:.3f} "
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
        "arm": f"joint_{variant}", "variant": variant, "seed": seed, "hidden": args.hidden,
        "protocol": {
            "base": f"base_s{seed}.pt (2800 pas), dégelé", "phase": "joint (socle + pont)",
            "start_batch": 2800, "steps": steps,
            "lr_socle": args.lr_socle, "lr_bridge": args.lr_bridge,
            "weight_decay": 0.01, "clip": 1.0, "batch_size": 8, "seq_len": 128, "threads": 1,
            "control": f"proto_joint_base384_s{seed}.json (mêmes pas, même lr socle et pont)",
            "criterion": "banc propre externe (232 phrases, 10 818 jetons)",
            "note": "contrôle et bras partagent socle dégelé + pont dense 384 ; seul ajout du bras attn : "
                    "CausalAttnBridge 2 têtes RoPE (9 312 p) ; nouveau départ depuis base_s{seed}.pt",
        },
        "params": model.param_counts(),
        "first_step_loss": first_loss,
        "train_seconds": train_seconds,
        "val_sub256_bpc": val_sub["val_bpc"],
        "eval": ev,
        "gates": model.gates_info(),
        "last_step": last,
        "eval_seconds": time.time() - eval_t0,
        "totals": {"seconds": time.time() - t0, "peak_rss_gib": max(guard.stop(), peak_rss_gib())},
    }
    out_dir = AGENT_DIR / "mesures"
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(out_dir / f"proto_joint_{variant}_s{seed}.json", metrics)
    torch.save({"model": model.state_dict(), "seed": seed, "variant": variant},
               AGENT_DIR / "work" / f"{tag}.pt")
    log_fh.close()
    print(f"[{tag}] FINAL val_sub256 {metrics['val_sub256_bpc']:.6f} "
          f"clean_large {ev['clean_large']['bpc']:.6f} clean_ext {ev['clean_ext']['bpc']:.6f} "
          f"train {train_seconds:.1f}s total {metrics['totals']['seconds']:.1f}s "
          f"rss {metrics['totals']['peak_rss_gib']:.3f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
