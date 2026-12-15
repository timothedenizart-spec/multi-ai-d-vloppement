"""Entraînement v3 : 5 graines, 2 ordres, lr séparés socle/ponts, cible de tâche directe.

Ordre A : ponts seuls 800 pas (socle figé, batches 2801..3600), puis conjoint 600 pas
          (socle + ponts, batches 3601..4200).
Ordre B : conjoint 600 pas d'abord (batches 3601..4200), puis ponts seuls 800 pas
          (batches 2801..3600).
Les lr sont séparés : socle 1.5e-3 en conjoint, ponts 3e-3 dans les deux phases.
Perte : CE LM + 1.0 * (CE tâche clé + CE tâche routeur) sur la classe de fréquence cible
(assets/task_labels_v3.json), pas y%10.
val_full suivi tous les 100 pas dans chaque phase.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import (
    ROOT, MemoryGuard, evaluate_test_phrases, evaluate_phrases_batched, evaluate_val_batched, load_inputs,
    load_json, load_task_labels, load_test_large_rows, load_test_rows, make_cfg,
    peak_rss_gib, save_json,
)
from pulse.langue import build_model
from pulse.tokenizer import token_batch
from swarm_v2 import ensure_static
from v3_model import PulseV3


def make_fixed_val_set(data, n_windows: int = 32, seq_len: int = 128):
    ids = data.val_ids
    nw = ids.numel() // (seq_len + 1)
    starts = [int(i * nw / n_windows) * (seq_len + 1) for i in range(n_windows)]
    xs = torch.stack([ids[s : s + seq_len] for s in starts])
    ys = torch.stack([ids[s + 1 : s + seq_len + 1] for s in starts])
    return xs, ys


def route_numpy(h: np.ndarray, proj: np.ndarray, static):
    from swarm_v2 import ACTIVE_LAYERS, WIDTH
    q = h.astype(np.float32) @ proj.astype(np.float32, copy=False)
    q = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-8)
    signs = q > 0
    bits = (1 << np.arange(8, dtype=np.int64))
    code_hi = (signs[:, :8] * bits).sum(axis=1)
    code_lo = (signs[:, 8:16] * bits).sum(axis=1)
    bucket = ((code_hi * 256 + code_lo) * ACTIVE_LAYERS) >> 16
    cand = static.tables[bucket.astype(np.int64), code_lo.astype(np.int64)].astype(np.int64)
    g50 = bucket[:, None].astype(np.int64) * WIDTH + cand
    proto = static.proto[g50]
    prox = np.einsum("ni,nki->nk", q, proto)
    return cand, g50, prox


@torch.no_grad()
def collect_base_hidden(base: nn.Module, data, seed: int, n_batches: int = 32):
    base.eval()
    hs, ys = [], []
    for b in range(n_batches):
        x, y, _ = token_batch(data, 8, 128, 500_000 + b, seed=seed + 777)
        h = base.emb(x)
        h = h + base.memory(h)
        hs.append(h.reshape(-1, base.d_model).numpy().copy())
        ys.append(y.reshape(-1).numpy().copy())
    return np.concatenate(hs, axis=0), np.concatenate(ys, axis=0)


def calibrate_counters(base, spec, static, data, seed: int, task_labels: torch.Tensor,
                       exploration: float = 0.1):
    from swarm_v2 import ACTIVE_N, NEIGHBORS
    h, targets = collect_base_hidden(base, data, seed)
    proj = spec.q.weight.detach().numpy().T.copy()
    cand, g50, prox = route_numpy(h, proj, static)
    n_count = np.zeros(ACTIVE_N, dtype=np.uint16)
    s_count = np.zeros(ACTIVE_N, dtype=np.uint16)
    rng = np.random.default_rng(seed + 31337)
    tgt_tasks = task_labels[torch.from_numpy(targets)].numpy().astype(np.uint8)
    total = rewards = 0
    for i in range(len(h)):
        if rng.random() < exploration:
            pick = int(rng.integers(0, NEIGHBORS))
        else:
            gg = g50[i]
            p = (s_count[gg].astype(np.float32) + 1.0) / (n_count[gg].astype(np.float32) + 2.0)
            p = p + 1e-4 * prox[i]
            pick = int(np.argmax(p))
        gid = int(g50[i, pick])
        ok = int((gid % 10) == int(tgt_tasks[i]))
        n_count[gid] = min(int(n_count[gid]) + 1, 65535)
        s_count[gid] = min(int(s_count[gid]) + ok, 65535)
        total += 1
        rewards += ok
    return n_count, s_count, {
        "signals": total, "train_reward_rate": rewards / max(total, 1),
        "visited_neurons": int((n_count > 0).sum()),
        "n_bytes": int(n_count.nbytes), "s_bytes": int(s_count.nbytes),
        "target_definition": "décile de fréquence cible (pas y%10)",
    }


@torch.no_grad()
def eval_selection(model: PulseV3, xsel: torch.Tensor, ysel: torch.Tensor,
                   task_labels: torch.Tensor, *, base_hidden: bool = False,
                   mode: str | None = None) -> dict:
    model.eval()
    if base_hidden:
        h = model.base.emb(xsel)
        h = h + model.base.memory(h)
        tp = h.new_full((*h.shape[:2], 10), 0.1)
    else:
        h, tp, _ = model.features_pre_specialist(xsel)
    if model.spec is None:
        return {}
    md = mode or model.router_mode
    stats = model.spec.selection_stats(h, tp, task_labels[ysel], mode=md)
    stats["signals"] = int(ysel.numel())
    model.train()
    return stats


def grad_groups(model: PulseV3) -> dict[str, list[nn.Parameter]]:
    if not model.with_bridges:
        return {"socle": list(model.base.parameters())}
    spec = model.spec
    gain_names = {"gain_table"}
    spec_gain = [p for n, p in spec.named_parameters() if n in gain_names]
    spec_core = [p for n, p in spec.named_parameters() if n not in gain_names]
    return {
        "socle": list(model.base.parameters()),
        "key": list(model.key.parameters()),
        "memory": list(model.memory.parameters()),
        "mlp": list(model.mlp.parameters()),
        "spec_core": spec_core,
        "spec_gain": spec_gain,
    }


def grad_norm_dict(groups: dict[str, list[nn.Parameter]]) -> dict:
    out = {}
    for name, params in groups.items():
        sq = 0.0
        nz = 0
        for p in params:
            if p.grad is not None:
                sq += float(p.grad.detach().pow(2).sum())
                nz += int((p.grad.detach() != 0).sum())
        out[name] = {"grad_norm": math.sqrt(sq), "nonzero_grad_elems": nz}
    return out


def make_optimizer(model: PulseV3, train_base: bool, train_bridges: bool,
                   lr_base: float, lr_bridge: float) -> torch.optim.Optimizer:
    for p in model.base.parameters():
        p.requires_grad = bool(train_base)
    for p in model.bridge_params():
        p.requires_grad = bool(train_bridges)
    groups = []
    if train_base:
        groups.append({"params": model.base_params(), "lr": lr_base})
    if train_bridges:
        groups.append({"params": model.bridge_params(), "lr": lr_bridge})
    return torch.optim.AdamW(groups, weight_decay=0.01)


def train_phase(model: PulseV3, opt, data, seed: int, task_labels: torch.Tensor,
                start_batch: int, n_steps: int, phase: str, eval_every: int,
                aux_weight: float, guard: MemoryGuard, groups, log_fh, tag: str):
    model.train()
    t0 = time.time()
    grad_events = {}
    curve = []
    for step in range(1, n_steps + 1):
        x, y, _ = token_batch(data, 8, 128, start_batch + step, seed=seed)
        tgt = task_labels[y]
        opt.zero_grad(set_to_none=True)
        out = model(x, return_internals=True)
        logits = out["logits"]
        lm_loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        key_ce = F.cross_entropy(out["key_task_logits"].reshape(-1, 10), tgt.reshape(-1))
        route_ce = F.cross_entropy(out["route_task_logits"].reshape(-1, 10), tgt.reshape(-1))
        loss = lm_loss + aux_weight * (key_ce + route_ce)
        loss.backward()
        if step in (1, 2, 10, 50, 100, 200, 300, 400, 500, 600, 700, 800, 1000, 1200, 1400):
            grad_events[f"step_{step}"] = grad_norm_dict(groups)
        trainable = [p for p in model.parameters() if p.requires_grad]
        gnorm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0))
        opt.step()
        if step <= 2 or step % 50 == 0 or step == n_steps:
            row = {
                "tag": tag, "phase": phase, "step": step, "batch": start_batch + step,
                "lm_loss": float(lm_loss.detach()), "key_ce": float(key_ce.detach()),
                "route_ce": float(route_ce.detach()), "loss": float(loss.detach()),
                "grad_norm": gnorm, "elapsed_s": time.time() - t0, "rss_gib": guard.peak,
            }
            log_fh.write(json.dumps(row) + "\n")
            log_fh.flush()
            print(f"[{tag} {phase} s{seed}] {step}/{n_steps} lm {row['lm_loss']:.4f} "
                  f"key {row['key_ce']:.4f} route {row['route_ce']:.4f} g {gnorm:.3f} "
                  f"{row['elapsed_s']:.1f}s", flush=True)
        if eval_every > 0 and step % eval_every == 0:
            val_full = evaluate_val_batched(model, data, 128, max_windows=None, batch_size=32)
            entry = {"phase": phase, "step": step, "batch": start_batch + step,
                     "val_bpc_full": val_full["val_bpc"],
                     "lm_loss": float(lm_loss.detach()),
                     "key_ce": float(key_ce.detach()), "route_ce": float(route_ce.detach())}
            curve.append(entry)
            log_fh.write(json.dumps(entry) + "\n")
            log_fh.flush()
            print(f"[{tag} {phase} s{seed}] step {step} val_full {val_full['val_bpc']:.6f} "
                  f"{time.time()-t0:.1f}s", flush=True)
    return {"seconds": time.time() - t0, "grad_events": grad_events, "val_full_curve": curve}


def eval_stage(model: PulseV3, tok, data, rows40, rows_large, task_labels,
               xs_sel, ys_sel, include_val_full: bool = True) -> dict:
    val_sub = evaluate_val_batched(model, data, 128, max_windows=256, batch_size=8)
    test40 = evaluate_phrases_batched(model, tok, rows40, batch_size=16)
    test_large = evaluate_phrases_batched(model, tok, rows_large, batch_size=16)
    sel = eval_selection(model, xs_sel, ys_sel, task_labels)
    out = {
        "val_bpc_sub256": val_sub["val_bpc"],
        "test_bpc_e10": test40["test_bpc"],
        "test_bpc_large": test_large["test_bpc"],
        "selection": sel,
        "gates": model.gates_info(),
    }
    if include_val_full:
        out["val_bpc_full"] = evaluate_val_batched(model, data, 128, max_windows=None, batch_size=32)["val_bpc"]
    return out


def run_one_seed(seed: int, args, tok, data, rows40, rows_large, task_labels, xs_sel, ys_sel, static):
    torch.set_num_threads(args.threads)
    guard = MemoryGuard(f"train_v3_s{seed}").start()
    out_dir = ROOT / "work" / "full"
    out_dir.mkdir(parents=True, exist_ok=True)
    (ROOT / "work" / "logs").mkdir(parents=True, exist_ok=True)
    log_path = ROOT / "work" / "logs" / f"v3_s{seed}_{args.tag}.jsonl"
    log_fh = log_path.open("w", encoding="utf-8")
    t_seed = time.time()
    base_path = ROOT / "work" / "base" / f"base_s{seed}.pt"
    base_payload = torch.load(base_path, map_location="cpu", weights_only=False)
    cfg = make_cfg(seed, max_steps=int(base_payload.get("step", 2800)))
    base0 = build_model(cfg)
    base0.load_state_dict(base_payload["model"], strict=True)
    base0.eval()

    # Modèle de référence pour la calibration et la sélection de base (avant tout pont).
    model0 = PulseV3(base0, static, seed=seed, with_bridges=True)
    model0.eval()
    with torch.no_grad():
        xchk, ychk, _ = token_batch(data, 4, 128, 1, seed=seed)
        diff = (model0(xchk)["logits"] - base0(xchk)["logits"]).abs().max().item()
    n_count, s_count, cal = calibrate_counters(base0, model0.spec, static, data, seed, task_labels)
    model0.spec.set_counters(n_count, s_count)
    np.savez(out_dir / f"v3_counters_s{seed}.npz", n=n_count, s=s_count)
    base_m = load_json(ROOT / "work" / "base" / f"base_s{seed}_metrics.json")
    base_stage = {
        "val_bpc_sub256": evaluate_val_batched(model0.base, data, 128, max_windows=256, batch_size=8)["val_bpc"],
        "val_bpc_full": base_m.get("val_bpc_full"),
        "test_bpc_e10": evaluate_phrases_batched(model0.base, tok, rows40, batch_size=16)["test_bpc"],
        "test_bpc_large": evaluate_phrases_batched(model0.base, tok, rows_large, batch_size=16)["test_bpc"],
        "selection": eval_selection(model0, xs_sel, ys_sel, task_labels, base_hidden=True, mode="learned"),
        "seconds": base_m.get("elapsed_s"),
        "peak_rss_gib": base_m.get("peak_rss_gib"),
    }
    print(f"[v3 s{seed}] base val_full {base_stage['val_bpc_full']:.6f} test40 {base_stage['test_bpc_e10']:.6f} "
          f"test_large {base_stage['test_bpc_large']:.6f} sel {base_stage['selection'].get('selection_acc', 0):.4f}", flush=True)
    metrics = {
        "seed": seed, "vocab": 1024, "tag": args.tag,
        "init_logit_diff_with_nonzero_spec_gate": diff,
        "params": model0.param_groups_counts(),
        "calibration": cal,
        "target_task": "décile de fréquence du jeton cible (pas y%10)",
        "loss": f"CE_LM + {args.aux_weight} * (CE_key_task + CE_route_task)",
        "lr": {"socle_joint": args.lr_base, "ponts": args.lr_bridge},
        "phases": {"frozen_steps": args.frozen_steps, "joint_steps": args.joint_steps,
                   "frozen_batches": [2801, 2800 + args.frozen_steps],
                   "joint_batches": [3601, 3600 + args.joint_steps]},
        "order_of_additions": [
            "h = base.emb(x); h = h + base.memory(h)",
            "h += key_bridge(h) (résidu + task_probs + key_task_logits)",
            "h += memory_bridge(h) (Titans momentum)",
            "h += specialist_bridge(h, task_probs) (routeur 50 voisins, attention douce 50, gain 350x10, porte init 0.1)",
            "h += bridge_mlp(h) (LayerNorm -> 48->96->48 GELU)",
            "CTM -> refine -> branches -> adapter -> norm -> head; aucune correction de logits",
        ],
        "base": base_stage,
        "orders": {},
    }

    for order in [o.strip() for o in args.orders.split(",") if o.strip()]:
        base = build_model(cfg)
        base.load_state_dict(base_payload["model"], strict=True)
        model = PulseV3(base, static, seed=seed, with_bridges=True)
        model.spec.set_counters(n_count, s_count)
        model.eval()
        groups = grad_groups(model)
        order_res = {}
        if order == "A":
            phases = [("frozen", 2800, args.frozen_steps, False, True),
                      ("joint", 3600, args.joint_steps, True, True)]
        elif order == "B":
            phases = [("joint", 3600, args.joint_steps, True, True),
                      ("frozen", 2800, args.frozen_steps, False, True)]
        else:
            raise ValueError(order)
        for phase, start_batch, n_steps, train_base, train_bridges in phases:
            opt = make_optimizer(model, train_base, train_bridges, args.lr_base, args.lr_bridge)
            info = train_phase(model, opt, data, seed, task_labels, start_batch, n_steps,
                               phase, args.eval_every, args.aux_weight, guard, groups, log_fh,
                               tag=f"{order}_s{seed}")
            stage = eval_stage(model, tok, data, rows40, rows_large, task_labels, xs_sel, ys_sel,
                               include_val_full=(args.eval_every > 0))
            stage["train_seconds"] = info["seconds"]
            stage["grad_events"] = info["grad_events"]
            stage["val_full_curve"] = info["val_full_curve"]
            stage_name = f"{order}_{phase}"
            order_res[stage_name] = stage
            ckpt_path = out_dir / f"v3_{order}_{phase}_s{seed}.pt"
            torch.save({"model": model.state_dict(), "seed": seed, "cfg": cfg.to_dict(),
                        "stage": stage_name, "step": n_steps}, ckpt_path)
            print(f"[v3 s{seed}] {stage_name} val_sub {stage['val_bpc_sub256']:.6f} "
                  f"val_full {stage.get('val_bpc_full', float('nan')):.6f} test40 {stage['test_bpc_e10']:.6f} "
                  f"test_large {stage['test_bpc_large']:.6f} "
                  f"sel {stage['selection'].get('selection_acc', 0):.4f}", flush=True)
            metrics["orders"][f"{order}"] = order_res
            metrics["orders"][f"{order}_partial"] = True
            save_json(ROOT / "mesures" / f"v3_seed{seed}.json" if args.tag == "main"
                      else ROOT / "mesures" / f"v3_{args.tag}_seed{seed}.json", metrics)
        metrics["orders"][f"{order}_partial"] = False
        save_json(ROOT / "mesures" / f"v3_seed{seed}.json" if args.tag == "main"
                  else ROOT / "mesures" / f"v3_{args.tag}_seed{seed}.json", metrics)

    metrics["totals"] = {"seconds": time.time() - t_seed, "peak_rss_gib": guard.stop(),
                         "peak_rss_gib_proc": peak_rss_gib()}
    save_json(ROOT / "mesures" / f"v3_seed{seed}.json" if args.tag == "main"
              else ROOT / "mesures" / f"v3_{args.tag}_seed{seed}.json", metrics)
    log_fh.close()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--orders", default="A,B")
    ap.add_argument("--frozen-steps", type=int, default=800)
    ap.add_argument("--joint-steps", type=int, default=600)
    ap.add_argument("--lr-base", type=float, default=1.5e-3)
    ap.add_argument("--lr-bridge", type=float, default=3e-3)
    ap.add_argument("--aux-weight", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--tag", default="main")
    ap.add_argument("--sequential", action="store_true")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    torch.set_num_threads(1)
    tok, data = load_inputs()
    rows40 = load_test_rows()
    rows_large = load_test_large_rows()
    task_labels = load_task_labels()
    xs_sel, ys_sel = make_fixed_val_set(data, 32)
    static = ensure_static(verbose=True)
    print(f"[train_v3] static prêt params task_labels {task_labels.shape}", flush=True)
    if args.sequential or len(seeds) == 1:
        rc = 0
        for seed in seeds:
            rc = max(rc, run_one_seed(seed, args, tok, data, rows40, rows_large, task_labels,
                                      xs_sel, ys_sel, static))
        return rc
    ctx = mp.get_context("fork")
    procs = []
    for seed in seeds:
        p = ctx.Process(target=run_one_seed,
                        args=(seed, args, tok, data, rows40, rows_large, task_labels,
                              xs_sel, ys_sel, static))
        p.start()
        procs.append((seed, p))
    rc = 0
    for seed, p in procs:
        p.join()
        print(f"[train_v3] graine {seed} code={p.exitcode}", flush=True)
        if p.exitcode != 0:
            rc = max(rc, p.exitcode or 1)
    print(f"[train_v3] FINI rc={rc}", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
