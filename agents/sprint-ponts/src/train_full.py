"""Validation sur le protocole complet v7 (ordre B) d'une variante du sprint ponts.

Identique a train_v7.py pour le bras d_mlp384 (socle base_s{seed}.pt, conjoint 600 pas
batchs 3601..4200 lr socle 1,5e-3 / ponts 3e-3, puis gelé 800 pas batchs 2801..3600 socle
figé lr ponts 3e-3, AdamW wd 0.01, clip 1.0, CE_LM seule, 1 thread, garde 5,80 Gio).
Évaluations finales : val_full, val_sub256, test40, ancien large/ext, banc propre large/ext.
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from common import (
    ROOT, MemoryGuard, evaluate_phrases_batched, evaluate_val_batched, load_inputs,
    make_cfg, peak_rss_gib, save_json,
)
from pulse.langue import build_model
from pulse.tokenizer import token_batch
from sprint_model import PulseSprint

LR_BASE = 1.5e-3
LR_BRIDGE = 3e-3
JOINT_STEPS = 600
FROZEN_STEPS = 800


def load_rows(path: Path) -> list[dict]:
    return list(csv.DictReader(path.open(encoding="utf-8")))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seed", type=int, required=True)
    args = ap.parse_args()
    torch.set_num_threads(1)
    tag = f"full_{args.arm}_s{args.seed}"
    guard = MemoryGuard(tag).start()
    t0 = time.time()
    payload = torch.load(ROOT / "work" / "base" / f"base_s{args.seed}.pt", map_location="cpu",
                         weights_only=False)
    cfg = make_cfg(args.seed, max_steps=2800)
    base = build_model(cfg)
    base.load_state_dict(payload["model"], strict=True)
    base.eval()
    model = PulseSprint(base, variant=args.arm)
    model.eval()
    tok, data = load_inputs()
    log_path = ROOT / "work" / "logs"
    log_path.mkdir(parents=True, exist_ok=True)
    log_fh = (log_path / f"sprint_{tag}.jsonl").open("w", encoding="utf-8")
    stages = {}
    for phase, start_batch, n_steps, train_base in (
        ("joint", 3600, JOINT_STEPS, True),
        ("frozen", 2800, FROZEN_STEPS, False),
    ):
        for p in model.base.parameters():
            p.requires_grad = bool(train_base)
        for p in model.bridge_params():
            p.requires_grad = True
        pg = []
        if train_base:
            pg.append({"params": list(model.base.parameters()), "lr": LR_BASE})
        pg.append({"params": model.bridge_params(), "lr": LR_BRIDGE})
        opt = torch.optim.AdamW(pg, weight_decay=0.01)
        model.train()
        pt0 = time.time()
        for step in range(1, n_steps + 1):
            x, y, _ = token_batch(data, 8, 128, start_batch + step, seed=args.seed)
            opt.zero_grad(set_to_none=True)
            logits = model(x)["logits"]
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
            loss.backward()
            trainable = [p for p in model.parameters() if p.requires_grad]
            gnorm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0))
            opt.step()
            if step <= 2 or step % 100 == 0 or step == n_steps:
                row = {"tag": tag, "phase": phase, "step": step, "batch": start_batch + step,
                       "lm_loss": float(loss.detach()), "grad_norm": gnorm,
                       "elapsed_s": time.time() - pt0, "rss_gib": guard.peak}
                log_fh.write(__import__("json").dumps(row) + "\n")
                log_fh.flush()
                print(f"[{tag} {phase}] {step}/{n_steps} lm {row['lm_loss']:.4f} "
                      f"g {gnorm:.3f} {row['elapsed_s']:.1f}s rss {guard.peak:.3f}", flush=True)
        stages[phase] = {"seconds": time.time() - pt0}
    model.eval()
    ev_t0 = time.time()
    val_full = evaluate_val_batched(model, data, 128, max_windows=None, batch_size=32)
    val_sub = evaluate_val_batched(model, data, 128, max_windows=256, batch_size=8)
    rows40 = load_rows(ROOT / "assets" / "e10_test_phrases.csv")
    rows_large = load_rows(ROOT / "assets" / "test_large_v3.csv")
    rows_ext = load_rows(ROOT / "work" / "test_ext_v6.csv")
    rows_clean_large = load_rows(ROOT / "work" / "clean" / "test_large_v3_clean.csv")
    rows_clean_ext = load_rows(ROOT / "work" / "clean" / "test_ext_v6_clean.csv")
    res = {
        "arm": args.arm, "seed": args.seed, "variant": args.arm,
        "params": model.param_counts(),
        "protocol": "ordre B v7 complet : joint 600 (3601..4200) puis gelé 800 (2801..3600), "
                    "socle base_s%d, CE_LM, lr socle 1.5e-3 / ponts 3e-3, 1 thread" % args.seed,
        "stages": stages,
        "final": {
            "val_bpc_full": val_full["val_bpc"],
            "val_bpc_sub256": val_sub["val_bpc"],
            "test_bpc_e10": evaluate_phrases_batched(model, tok, rows40, batch_size=16)["test_bpc"],
            "test_bpc_large": evaluate_phrases_batched(model, tok, rows_large, batch_size=16)["test_bpc"],
            "test_bpc_ext": evaluate_phrases_batched(model, tok, rows_ext, batch_size=16)["test_bpc"],
            "clean_bpc_large": evaluate_phrases_batched(model, tok, rows_clean_large, batch_size=16)["test_bpc"],
            "clean_bpc_ext": evaluate_phrases_batched(model, tok, rows_clean_ext, batch_size=16)["test_bpc"],
            "gates": model.gates_info(),
        },
        "eval_seconds": time.time() - ev_t0,
        "totals": {"seconds": time.time() - t0, "peak_rss_gib": guard.stop(),
                   "peak_rss_gib_proc": peak_rss_gib()},
    }
    save_json(ROOT / "mesures" / f"full_{args.arm}_s{args.seed}.json", res)
    torch.save({"model": model.state_dict(), "seed": args.seed, "variant": args.arm},
               ROOT / "work" / "full" / f"sprint_{tag}.pt")
    log_fh.close()
    f = res["final"]
    print(f"[{tag}] FINAL val_full {f['val_bpc_full']:.6f} val_sub {f['val_bpc_sub256']:.6f} "
          f"old_large {f['test_bpc_large']:.6f} old_ext {f['test_bpc_ext']:.6f} "
          f"clean_large {f['clean_bpc_large']:.6f} clean_ext {f['clean_bpc_ext']:.6f} "
          f"total {res['totals']['seconds']:.1f}s eval {res['eval_seconds']:.1f}s "
          f"rss {res['totals']['peak_rss_gib']:.3f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
