"""Entraîne un bras (ctrl, ref_v6, axone, ablations) sur une graine, ordre B.

Ordre B (identique v6) : conjoint 600 pas (lots 3601..4200, lr socle 1.5e-3, ponts 3e-3),
puis ponts seuls 800 pas (lots 2801..3600, socle figé, lr ponts 3e-3).
Contrôle ctrl : socle seul 600 pas (lots 3601..4200), aucun pont.
Les tables éparses AXONE sont mises à jour par AdamW paresseux sur les seules lignes
actives du lot (les autres lignes ne bougent pas), avec clamps AXONE gain [0.2,2.5],
biais [-1,1], synapses [-6,6].
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from common import (
    ROOT, WORK, MemoryGuard, evaluate_phrases_batched, evaluate_val_batched, load_inputs,
    load_test_ext_rows, load_test_large_rows, load_test_rows, make_cfg, peak_rss_gib, save_json,
)
from axone_layer import AxoneConfig, sampled_softmax_loss
from axone_prescan import scan_main_addresses
from models import PulseAxone, PulseCtrl, PulseRefV6
from pulse.langue import build_model
from pulse.tokenizer import token_batch

AUX_WEIGHT_DEFAULT = 0.1
LR_BASE = 1.5e-3
LR_BRIDGE = 3e-3
JOINT_STEPS = 600
FROZEN_STEPS = 800
AXONE_VARIANTS = {"axone", "axone_noroute", "axone_noexp", "axone_nomain", "axone_noaux",
                  "axone_ng2", "axone_noroutenoexp"}


class LazyAdamW:
    """AdamW paresseux : ne met à jour que les lignes touchées du lot (micro-neurones épars)."""

    def __init__(self, param: torch.nn.Parameter, lr: float, wd: float = 0.01,
                 beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        self.param = param
        self.lr = lr
        self.wd = wd
        self.b1, self.b2, self.eps = beta1, beta2, eps
        self.m = torch.zeros_like(param.data)
        self.v = torch.zeros_like(param.data)
        self.t = 0

    @torch.no_grad()
    def step(self, rows: torch.Tensor | None) -> None:
        if rows is None or rows.numel() == 0 or self.param.grad is None:
            return
        rows = torch.unique(rows.long())
        self.t += 1
        g = self.param.grad[rows]
        m = self.m[rows]
        v = self.v[rows]
        m.mul_(self.b1).add_(g, alpha=1 - self.b1)
        v.mul_(self.b2).addcmul_(g, g, value=1 - self.b2)
        self.m[rows] = m
        self.v[rows] = v
        bc1 = 1 - self.b1 ** self.t
        bc2 = 1 - self.b2 ** self.t
        mhat = m / bc1
        vhat = v / bc2
        p = self.param.data[rows]
        p.addcdiv_(mhat, (vhat.sqrt() + self.eps), value=-self.lr)
        p.add_(p, alpha=-self.lr * self.wd)
        # clamps AXONE (gain, biais, synapses)
        p[:, 0].clamp_(0.2, 2.5)
        p[:, 1].clamp_(-1.0, 1.0)
        if p.shape[1] > 2:
            p[:, 2:].clamp_(-6.0, 6.0)
        self.param.data[rows] = p


def build_arm(arm: str, base: torch.nn.Module, seed: int, data):
    if arm == "ctrl":
        return PulseCtrl(base), {}
    if arm == "ref_v6":
        return PulseRefV6(base, hidden=384, seed=seed), {}
    if arm not in AXONE_VARIANTS:
        raise ValueError(f"unknown arm {arm}")
    cfg = AxoneConfig(aux_weight=AUX_WEIGHT_DEFAULT)
    if arm == "axone_ng2":
        cfg.max_ngram = 2
    if arm == "axone_noaux":
        cfg.use_aux = False
        cfg.aux_weight = 0.0
    addrs = scan_main_addresses(seed, cfg, data)
    model = PulseAxone(base, seed=seed, cfg=cfg, main_addrs=addrs, variant=arm)
    return model, cfg.to_dict()


def routing_diagnostics(model, data, seed: int, n_batches: int = 8) -> dict:
    if not isinstance(model, PulseAxone):
        return {}
    model.eval()
    agg = {"cos_top": 0.0, "base_top": 0.0, "fallback_rate": 0.0, "uncertain_rate": 0.0,
           "n_active_experts": 0.0, "family_hist": [0] * 5, "top_expert_hist": [0] * 72, "batches": 0}
    with torch.no_grad():
        for b in range(n_batches):
            x, y, _ = token_batch(data, 8, 128, 600_000 + b, seed=seed + 4242)
            out = model(x, collect_stats=True)
            r = out.get("routing") or {}
            if not r:
                continue
            agg["cos_top"] += r["cos_top"]
            agg["base_top"] += r["base_top"]
            agg["fallback_rate"] += r["fallback_rate"]
            agg["uncertain_rate"] += r["uncertain_rate"]
            agg["n_active_experts"] += r["n_active_experts"]
            for i in range(5):
                agg["family_hist"][i] += r["family_hist"][i]
            for i in range(72):
                agg["top_expert_hist"][i] += r["top_expert_hist"][i]
            agg["batches"] += 1
    model.train()
    if agg["batches"]:
        for k in ("cos_top", "base_top", "fallback_rate", "uncertain_rate", "n_active_experts"):
            agg[k] /= agg["batches"]
        tot = max(1, sum(agg["family_hist"]))
        agg["family_share"] = [v / tot for v in agg["family_hist"]]
        th = agg["top_expert_hist"]
        used = sum(1 for v in th if v > 0)
        probs = [v / tot for v in th if v > 0]
        agg["experts_used_top1"] = used
        agg["top1_expert_entropy"] = float(-sum(p * math.log(p + 1e-12) for p in probs))
    agg.pop("top_expert_hist", None)
    agg.pop("batches", None)
    return agg


def run(arm: str, seed: int, args) -> int:
    torch.set_num_threads(1)
    tag = f"{arm}_s{seed}"
    guard = MemoryGuard(f"axone_{tag}").start()
    metrics_dir = ROOT / "mesures"
    out_json = metrics_dir / f"arm_{tag}.json"
    if args.skip_existing and out_json.exists():
        print(f"[train] skip {tag}", flush=True)
        guard.stop()
        return 0
    log_dir = WORK / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_fh = (log_dir / f"train_{tag}.jsonl").open("w", encoding="utf-8")
    t0 = time.time()
    tok, data = load_inputs()
    payload = torch.load(WORK / "base" / f"base_s{seed}.pt", map_location="cpu", weights_only=False)
    cfg = make_cfg(seed, max_steps=2800)
    base = build_model(cfg)
    base.load_state_dict(payload["model"], strict=True)
    base.eval()
    model, axone_cfg = build_arm(arm, base, seed, data)
    model.eval()
    joint_steps = 2 if args.smoke else JOINT_STEPS
    frozen_steps = 2 if args.smoke else FROZEN_STEPS
    metrics = {
        "arm": arm, "seed": seed, "variant": arm, "device": "cpu", "threads": 1,
        "order": "B : conjoint 600 (3601..4200) puis gelé 800 (2801..3600)" if arm != "ctrl"
                 else "contrôle : socle seul 600 (3601..4200), aucun pont",
        "lr": {"socle_joint": LR_BASE, "ponts": LR_BRIDGE},
        "params": model.param_groups_counts(),
        "axone_config": axone_cfg,
        "stages": {},
        "log_every": 100,
    }
    if args.smoke:
        metrics["smoke"] = {"joint_steps": joint_steps, "frozen_steps": frozen_steps}
    phases = [("joint", 3600, joint_steps, True)]
    if arm != "ctrl":
        phases.append(("frozen", 2800, frozen_steps, False))
    for phase, start_batch, n_steps, train_base in phases:
        for p in model.base.parameters():
            p.requires_grad = bool(train_base)
        for p in model.parameters():
            if any(p is q for q in model.base.parameters()):
                continue
            p.requires_grad = True
        dense = []
        if train_base:
            dense.append({"params": list(model.base.parameters()), "lr": LR_BASE})
        if arm == "ctrl":
            bridge_dense = []
        elif arm == "ref_v6":
            bridge_dense = list(model.mlp.parameters())
        else:
            bridge_dense = model.dense_bridge_params()
        if bridge_dense:
            dense.append({"params": bridge_dense, "lr": LR_BRIDGE})
        opt = torch.optim.AdamW(dense, weight_decay=0.01)
        lazy = []
        if isinstance(model, PulseAxone):
            for tbl in model.sparse_tables():
                lazy.append(LazyAdamW(tbl, lr=LR_BRIDGE, wd=0.01))
            aux_weight = model.cfg.aux_weight if (model.cfg.use_aux and arm != "axone_noaux") else 0.0
        else:
            aux_weight = 0.0
        model.train()
        phase_t0 = time.time()
        running_lm = 0.0
        running_aux = 0.0
        for step in range(1, n_steps + 1):
            x, y, _ = token_batch(data, 8, 128, start_batch + step, seed=seed)
            opt.zero_grad(set_to_none=True)
            out = model(x, return_internals=(isinstance(model, PulseAxone)))
            lm = F.cross_entropy(out["logits"].reshape(-1, out["logits"].shape[-1]), y.reshape(-1))
            aux_val = 0.0
            loss = lm
            if aux_weight > 0.0 and out.get("aux_logits") is not None:
                gen = torch.Generator().manual_seed(seed * 100003 + start_batch + step)
                aux = sampled_softmax_loss(out["aux_logits"], y, generator=gen)
                loss = lm + aux_weight * aux
                aux_val = float(aux.detach())
            loss.backward()
            if dense:
                torch.nn.utils.clip_grad_norm_([p for g in dense for p in g["params"]], 1.0)
            opt.step()
            if isinstance(model, PulseAxone):
                lazy[0].step(model.bridge.last_main_rows)
                if len(lazy) > 1:
                    lazy[1].step(model.bridge.last_expert_rows)
            running_lm += float(lm.detach())
            running_aux += aux_val
            if step % 100 == 0 or step <= 2 or step == n_steps:
                row = {
                    "tag": tag, "phase": phase, "step": step, "batch": start_batch + step,
                    "lm_loss": float(lm.detach()), "aux_loss": aux_val,
                    "grad_lm_avg100": running_lm / min(step, 100),
                    "aux_avg100": running_aux / min(step, 100),
                    "elapsed_s": time.time() - phase_t0, "rss_gib": guard.peak,
                }
                if step % 100 == 0:
                    running_lm = 0.0
                    running_aux = 0.0
                log_fh.write(json.dumps(row) + "\n")
                log_fh.flush()
                print(f"[{tag} {phase}] {step}/{n_steps} lm {row['lm_loss']:.4f} "
                      f"aux {aux_val:.3f} {row['elapsed_s']:.1f}s rss {row['rss_gib']:.3f}",
                      flush=True)
        metrics["stages"][phase] = {
            "steps": n_steps, "train_seconds": time.time() - phase_t0,
            "gates": model.gates_info() if hasattr(model, "gates_info") else {},
        }
    # évaluations finales
    te0 = time.time()
    rows40 = load_test_rows()
    rows_large = load_test_large_rows()
    rows_ext = load_test_ext_rows()
    if args.smoke:
        rows40, rows_large, rows_ext = rows40[:4], rows_large[:4], rows_ext[:4]
    val_full = evaluate_val_batched(model, data, 128, max_windows=(64 if args.smoke else None), batch_size=32)
    val_sub = evaluate_val_batched(model, data, 128, max_windows=(64 if args.smoke else 256), batch_size=8)
    t40 = evaluate_phrases_batched(model, tok, rows40, batch_size=16)
    tlarge = evaluate_phrases_batched(model, tok, rows_large, batch_size=16)
    text = evaluate_phrases_batched(model, tok, rows_ext, batch_size=16)
    routing = routing_diagnostics(model, data, seed, n_batches=(1 if args.smoke else 8))
    eval_seconds = time.time() - te0
    metrics["final"] = {
        "val_bpc_full": val_full["val_bpc"],
        "val_bpc_sub256": val_sub["val_bpc"],
        "val_top1_full": val_full["val_top1"],
        "test_bpc_e10": t40["test_bpc"], "test_top1_e10": t40["top1"] if "top1" in t40 else t40["test_top1"],
        "test_bpc_large": tlarge["test_bpc"], "test_top1_large": tlarge["test_top1"],
        "test_large_tokens": tlarge["test_tokens"], "test_large_phrases": tlarge["test_phrases"],
        "test_bpc_ext": text["test_bpc"], "test_top1_ext": text["test_top1"],
        "test_ext_tokens": text["test_tokens"], "test_ext_phrases": text["test_phrases"],
        "test_ext_chars": text["test_chars"],
        "routing": routing,
        "gates": model.gates_info() if hasattr(model, "gates_info") else {},
    }
    metrics["totals"] = {
        "seconds": time.time() - t0, "eval_seconds": eval_seconds,
        "peak_rss_gib": guard.stop(), "peak_rss_gib_proc": peak_rss_gib(),
    }
    # sauvegarde du modèle (work/full non commité)
    full_dir = WORK / "full"
    full_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "seed": seed, "variant": arm,
                "cfg": cfg.to_dict(), "axone_config": axone_cfg},
               full_dir / f"{arm}_s{seed}.pt")
    save_json(out_json, metrics)
    log_fh.close()
    print(f"[{tag}] FINAL val_full {val_full['val_bpc']:.6f} test40 {t40['test_bpc']:.6f} "
          f"large {tlarge['test_bpc']:.6f} ext {text['test_bpc']:.6f} "
          f"params {metrics['params'].get('total')} "
          f"{metrics['totals']['seconds']:.1f}s rss {metrics['totals']['peak_rss_gib']:.3f}",
          flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    return run(args.arm, args.seed, args)


if __name__ == "__main__":
    raise SystemExit(main())
