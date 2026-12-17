"""Entraînement v2 par graine : socle réel -> ponts seuls (socle figé) -> conjoint.

Les graines tournent en processus frères (fork) : la banque dense 2,9 Go et les
tables statiques sont chargées une fois dans le père puis partagées en lecture
seule (copy-on-write). Chaque fils a son propre modèle, son optimiseur et sa
mesure RSS (< 5,80 Go). Sorties : work/full/, mesures/seed{s}.json.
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
    ROOT, MemoryGuard, evaluate_test_phrases, evaluate_val_batched, load_inputs,
    load_json, load_test_rows, make_cfg, peak_rss_gib, save_json,
)
from pulse.langue import build_model
from pulse.tokenizer import token_batch
from swarm_v2 import (
    ACTIVE_LAYERS, ACTIVE_N, DENSE_COEF, NEIGHBORS, WIDTH, SwarmStatic,
    create_dense_bank, ensure_static,
)
from v2_model import PulseV2

AUX_TASK_WEIGHT = 0.1


def make_fixed_val_set(data, n_windows: int = 32, seq_len: int = 128):
    ids = data.val_ids
    nw = ids.numel() // (seq_len + 1)
    starts = [int(i * nw / n_windows) * (seq_len + 1) for i in range(n_windows)]
    xs = torch.stack([ids[s : s + seq_len] for s in starts])
    ys = torch.stack([ids[s + 1 : s + seq_len + 1] for s in starts])
    return xs, ys


def route_numpy(h: np.ndarray, proj: np.ndarray, static: SwarmStatic):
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


def calibrate_counters(base: nn.Module, spec, static: SwarmStatic, data, seed: int,
                       exploration: float = 0.1) -> tuple[np.ndarray, np.ndarray, dict]:
    h, targets = collect_base_hidden(base, data, seed)
    proj = spec.q.weight.detach().numpy().T.copy()
    cand, g50, prox = route_numpy(h, proj, static)
    n_count = np.zeros(ACTIVE_N, dtype=np.uint16)
    s_count = np.zeros(ACTIVE_N, dtype=np.uint16)
    rng = np.random.default_rng(seed + 31337)
    tgt_tasks = (targets % 10).astype(np.uint8)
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
    }


@torch.no_grad()
def eval_selection(model: PulseV2, xsel: torch.Tensor, ysel: torch.Tensor,
                   *, base_hidden: bool = False, mode: str | None = None) -> dict:
    model.eval()
    if base_hidden:
        h = model.base.emb(xsel)
        h = h + model.base.memory(h)
        tp = h.new_full((*h.shape[:2], 10), 0.1)
    else:
        h, tp = model.features_pre_specialist(xsel)
    if model.spec is None:
        return {}
    md = mode or model.router_mode
    stats = model.spec.selection_stats(h, tp, ysel, mode=md)
    stats["aux_task_acc"] = float((tp.argmax(dim=-1) == (ysel % 10)).float().mean())
    stats["signals"] = int(ysel.numel())
    model.train()
    return stats


def grad_groups(model: PulseV2) -> dict[str, list[nn.Parameter]]:
    if not model.with_bridges:
        return {"socle": list(model.base.parameters())}
    spec = model.spec
    core_names = {
        "q", "out_mix", "prox_scale", "task_scale", "counter_scale",
        "log_temp", "gate_scale", "gate_mlp",
    }
    spec_core = [p for n, p in spec.named_parameters()
                 if n in core_names or n.startswith("gate_mlp.")]
    return {
        "socle": list(model.base.parameters()),
        "key": list(model.key.parameters()),
        "memory": list(model.memory.parameters()),
        "mlp": list(model.mlp.parameters()),
        "spec_router_mix": spec_core,
        "spec_neuron_gain": [spec.neuron_gain],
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


def train_stage(
    model: PulseV2, opt: torch.optim.Optimizer, data, seed: int,
    *, start_step: int, n_steps: int, phase: str, log_path: Path,
    guard: MemoryGuard, groups: dict[str, list[nn.Parameter]] | None = None,
):
    model.train()
    t0 = time.time()
    grad_events = {}
    log_fh = log_path.open("a", encoding="utf-8")
    for step in range(1, n_steps + 1):
        x, y, yl = token_batch(data, 8, 128, start_step + step, seed=seed)
        opt.zero_grad(set_to_none=True)
        out = model(x, return_internals=True)
        logits = out["logits"]
        lm_loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        task_probs = out["task_probs"].reshape(-1, 10)
        aux_loss = F.nll_loss(
            torch.log(task_probs.clamp_min(1e-8)),
            (y.reshape(-1) % 10).long(),
        )
        loss = lm_loss + AUX_TASK_WEIGHT * aux_loss
        loss.backward()
        if groups is not None and step in (1, 2, 10, 50, 100, 200, 300, 400, 500, 600):
            grad_events[f"step_{step}"] = grad_norm_dict(groups)
        all_train_params = [p for grp in (groups or {}).values() for p in grp] if groups else \
            [p for p in model.parameters() if p.requires_grad]
        gnorm = float(torch.nn.utils.clip_grad_norm_(all_train_params, 1.0))
        opt.step()
        if step <= 2 or step % 50 == 0 or step == n_steps:
            row = {
                "phase": phase, "step": step, "global_step": start_step + step,
                "lm_loss": float(lm_loss.detach()), "aux_loss": float(aux_loss.detach()),
                "loss": float(loss.detach()), "grad_norm": gnorm,
                "elapsed_s": time.time() - t0, "rss_gib": guard.peak,
            }
            log_fh.write(json.dumps(row) + "\n"); log_fh.flush()
            print(f"[{phase} s{seed}] step {step}/{n_steps} lm {row['lm_loss']:.4f} "
                  f"aux {row['aux_loss']:.4f} g {gnorm:.3f} {row['elapsed_s']:.1f}s", flush=True)
    log_fh.close()
    return {"seconds": time.time() - t0, "grad_events": grad_events}


def run_one_seed(seed: int, args, tok, data, test_rows, xs_sel, ys_sel,
                 static: SwarmStatic, dense: np.ndarray):
    torch.set_num_threads(1)
    out_dir = ROOT / "work" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    (ROOT / "work" / "logs").mkdir(parents=True, exist_ok=True)
    guard = MemoryGuard(f"train_v2_s{seed}")
    guard.start()
    t_seed = time.time()
    base_path = ROOT / "work" / "base" / f"base_s{seed}.pt"
    base_payload = torch.load(base_path, map_location="cpu", weights_only=False)
    cfg = make_cfg(seed, max_steps=int(base_payload.get("step", 2800)))
    base = build_model(cfg)
    base.load_state_dict(base_payload["model"], strict=True)
    base.eval()
    model = PulseV2(base, static, dense, seed=seed, with_bridges=True,
                    use_key=True, use_memory=True, use_spec=True, use_mlp=True)
    model.eval()
    with torch.no_grad():
        xchk, ychk, _ = token_batch(data, 4, 128, 1, seed=seed)
        diff = (model(xchk)["logits"] - base(xchk)["logits"]).abs().max().item()
    print(f"[seed {seed}] init equivalence max|delta logits|={diff:.3e}", flush=True)
    n_count, s_count, cal = calibrate_counters(base, model.spec, static, data, seed)
    model.spec.set_counters(n_count, s_count)
    np.savez(out_dir / f"counters_s{seed}.npz", n=n_count, s=s_count)
    sel_base = eval_selection(model, xs_sel, ys_sel, base_hidden=True, mode="learned")
    base_metrics = load_json(ROOT / "work" / "base" / f"base_s{seed}_metrics.json")
    val_sub_base = evaluate_val_batched(model.base, data, 128, max_windows=256, batch_size=8)
    test_base = evaluate_test_phrases(model.base, tok, test_rows)
    print(f"[seed {seed}] base val_sub {val_sub_base['val_bpc']:.6f} test {test_base['test_bpc']:.6f} "
          f"sel {sel_base.get('selection_acc',0):.4f} aux {sel_base.get('aux_task_acc',0):.4f}", flush=True)

    metrics = {
        "seed": seed, "cfg": cfg.to_dict(), "init_logit_diff": diff,
        "params": model.param_groups_counts(),
        "static": {"records_capacity": 3_977_792, "records_bytes": 3_977_792 * 99,
                   "active_n": ACTIVE_N, "width": WIDTH, "active_layers": ACTIVE_LAYERS,
                   "dense_bytes": ACTIVE_N * 512 * 4, "neighbors": NEIGHBORS,
                   "dense_coef": DENSE_COEF},
        "calibration": cal,
        "order_of_addition": [
            "base PULSE (emb -> memory -> CTM -> refine -> adapter -> norm -> head)",
            "injection into hidden after base.memory, before CTM",
            "h += key_bridge(h) (recognition 260 learned keys + gate)",
            "h += memory_bridge(h) (Titans momentum + learned projections + gate)",
            "h += specialist_bridge(h) (learned router 50 neighbors + 8-link specialists + dense bank + out_mix/gate + neuron_gain)",
            "h += mlp_bridge(h) (LayerNorm -> MLP 48->96->48 + gate)",
            "then CTM -> refine -> branches -> adapter -> norm -> head (no logit correction)",
        ],
        "stages": {
            "base": {
                "val_bpc_sub256": val_sub_base["val_bpc"],
                "val_bpc_full": base_payload.get("val_bpc_full"),
                "test_bpc": test_base["test_bpc"],
                "selection": sel_base,
                "params": int(base_payload.get("params", 0)),
                "seconds": base_payload.get("elapsed_s"),
                "peak_rss_gib": base_payload.get("peak_rss_gib"),
            },
            "frozen_init": {
                "val_bpc_sub256": val_sub_base["val_bpc"],
                "test_bpc": test_base["test_bpc"],
                "selection": sel_base,
                "gates": model.gates_info(),
            },
        },
    }
    log_path = ROOT / "work" / "logs" / f"{args.tag}_s{seed}.log"
    log_path.write_text("", encoding="utf-8")

    # Phase 2 : ponts seuls, socle figé.
    for p in model.parameters():
        p.requires_grad = False
    for p in model.bridge_params():
        p.requires_grad = True
    opt_bridge = torch.optim.AdamW(model.bridge_params(), lr=3e-3, weight_decay=0.01)
    groups = grad_groups(model)
    frozen_info = train_stage(
        model, opt_bridge, data, seed,
        start_step=2800, n_steps=args.frozen_steps, phase="frozen",
        log_path=log_path, guard=guard, groups=groups,
    )
    frozen_val = evaluate_val_batched(model, data, 128, max_windows=256, batch_size=8)
    frozen_test = evaluate_test_phrases(model, tok, test_rows)
    frozen_sel = eval_selection(model, xs_sel, ys_sel, mode="learned")
    frozen_full = evaluate_val_batched(model, data, 128, max_windows=None, batch_size=32) if args.full_val else None
    torch.save({"model": model.state_dict(), "seed": seed, "cfg": cfg.to_dict(),
                "stage": "frozen", "step": args.frozen_steps},
               out_dir / f"frozen_s{seed}.pt")
    metrics["stages"]["frozen"] = {
        "val_bpc_sub256": frozen_val["val_bpc"],
        "val_bpc_full": frozen_full["val_bpc"] if frozen_full else None,
        "test_bpc": frozen_test["test_bpc"],
        "selection": frozen_sel,
        "gates": model.gates_info(),
        "train_seconds": frozen_info["seconds"],
        "grad_events": frozen_info["grad_events"],
    }
    print(f"[seed {seed}] FROZEN val_sub {frozen_val['val_bpc']:.6f} val_full "
          f"{(frozen_full['val_bpc'] if frozen_full else float('nan')):.6f} "
          f"test {frozen_test['test_bpc']:.6f} sel {frozen_sel.get('selection_acc',0):.4f} "
          f"aux {frozen_sel.get('aux_task_acc',0):.4f} {frozen_info['seconds']:.1f}s", flush=True)

    # Phase 3 : réentraînement conjoint (socle + ponts + briques).
    for p in model.parameters():
        p.requires_grad = True
    opt_joint = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=0.01)
    joint_info = train_stage(
        model, opt_joint, data, seed,
        start_step=2800 + args.frozen_steps, n_steps=args.joint_steps,
        phase="joint", log_path=log_path, guard=guard, groups=groups,
    )
    joint_val = evaluate_val_batched(model, data, 128, max_windows=256, batch_size=8)
    joint_test = evaluate_test_phrases(model, tok, test_rows)
    joint_sel = eval_selection(model, xs_sel, ys_sel, mode="learned")
    joint_full = evaluate_val_batched(model, data, 128, max_windows=None, batch_size=32) if args.full_val else None
    torch.save({"model": model.state_dict(), "seed": seed, "cfg": cfg.to_dict(),
                "stage": "joint", "step": args.joint_steps},
               out_dir / f"joint_s{seed}.pt")
    metrics["stages"]["joint"] = {
        "val_bpc_sub256": joint_val["val_bpc"],
        "val_bpc_full": joint_full["val_bpc"] if joint_full else None,
        "test_bpc": joint_test["test_bpc"],
        "selection": joint_sel,
        "gates": model.gates_info(),
        "train_seconds": joint_info["seconds"],
        "grad_events": joint_info["grad_events"],
    }
    metrics["totals"] = {
        "seconds": time.time() - t_seed,
        "peak_rss_gib_so_far": guard.peak,
        "peak_rss_gib_proc": peak_rss_gib(),
    }
    save_json(ROOT / "mesures" / f"seed{seed}.json", metrics)
    print(f"[seed {seed}] JOINT val_sub {joint_val['val_bpc']:.6f} val_full "
          f"{(joint_full['val_bpc'] if joint_full else float('nan')):.6f} "
          f"test {joint_test['test_bpc']:.6f} sel {joint_sel.get('selection_acc',0):.4f} "
          f"aux {joint_sel.get('aux_task_acc',0):.4f} {joint_info['seconds']:.1f}s", flush=True)
    guard.stop()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--frozen-steps", type=int, default=400)
    ap.add_argument("--joint-steps", type=int, default=600)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--full-val", action="store_true", default=True)
    ap.add_argument("--no-full-val", dest="full_val", action="store_false")
    ap.add_argument("--tag", default="full")
    ap.add_argument("--sequential", action="store_true")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    torch.set_num_threads(args.threads)
    tok, data = load_inputs()
    test_rows = load_test_rows()
    xs_sel, ys_sel = make_fixed_val_set(data, 32)
    out_dir = ROOT / "work" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    (ROOT / "work" / "logs").mkdir(parents=True, exist_ok=True)
    static = ensure_static()
    t_build = time.time()
    dense = create_dense_bank(seed=0)
    print(f"[train_v2] banque dense prête {time.time()-t_build:.1f}s RSS {peak_rss_gib():.3f} GiB", flush=True)

    if args.sequential or len(seeds) == 1:
        rc = 0
        for seed in seeds:
            rc = max(rc, run_one_seed(seed, args, tok, data, test_rows, xs_sel, ys_sel,
                                      static, dense))
        print(f"[train_v2] FINI seq rc={rc}", flush=True)
        return rc

    ctx = mp.get_context("fork")
    procs = []
    for seed in seeds:
        p = ctx.Process(target=run_one_seed,
                        args=(seed, args, tok, data, test_rows, xs_sel, ys_sel, static, dense))
        p.start()
        procs.append((seed, p))
    print(f"[train_v2] {len(procs)} graines lancées en parallèle (fork, mémoire partagée)", flush=True)
    rc = 0
    for seed, p in procs:
        p.join()
        print(f"[train_v2] graine {seed} terminée code={p.exitcode}", flush=True)
        if p.exitcode != 0:
            rc = max(rc, p.exitcode or 1)
    print(f"[train_v2] FINI rc={rc}", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
