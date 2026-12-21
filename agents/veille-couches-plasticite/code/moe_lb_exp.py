"""Phase 3: real load-balancing loss for the tiny MoE adapter (5 seeds, same bench).

The phase-2 Switch-style aux term was computed under no_grad, so it gave no gradient.
Here the aux loss is differentiable and combines:
  - importance MSE: E * sum_e (mean_gate_prob_e - 1/E)^2
  - soft-load MSE : E * sum_e (mean_routed_weight_e - 1/E)^2
with coefficient lambda (tested: 0.001, 0.01, 0.05). Same bench, same 150+150 steps,
same seeds 0-4, Adam lr 3e-3, batch 64. No machine-time measurement.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics

import torch
import torch.nn.functional as F

from adapter_exp import full_head_accuracy, train_all_adapter
from bench import build_tasks
from recon import tag_purity
from run_sprint import H, roc_router_acc

torch.set_num_threads(1)


def _norm_entropy(p, n):
    p = p[p > 0]
    if p.numel() == 0:
        return 0.0
    return float(-(p * p.log()).sum() / math.log(n))


def _mi_nmi(counts_t):
    """Task (rows) x expert (cols) counts -> MI and NMI (normalised by H(task))."""
    n = counts_t.sum()
    pt = counts_t.sum(1) / n
    pe = counts_t.sum(0) / n
    pte = counts_t / n
    mask = pte > 0
    denom = (pt[:, None] * pe[None, :])[mask]
    mi = float((pte[mask] * (pte[mask] / denom).log()).sum())
    h_task = float(-(pt[pt > 0] * pt[pt > 0].log()).sum())
    return mi, (mi / h_task if h_task > 0 else 0.0), float(pt.max())


def routing_specialization(model, tasks, n_perm=40, perm_seed=0):
    ad = model.adapter
    e = ad.n_experts
    counts = []
    with torch.no_grad():
        for t in tasks:
            probs = F.softmax(ad.gate(model.hidden(t.test_x)), dim=-1)
            topv, topi = probs.topk(ad.k, dim=-1)
            counts.append(torch.bincount(topi[:, 0], minlength=e).float())
        counts_t = torch.stack(counts, 0)                 # (n_tasks, E)
        total = counts_t.sum()
        load = counts_t.sum(0) / total
        per_task = counts_t / counts_t.sum(1, keepdim=True).clamp_min(1)
        per_expert = counts_t / counts_t.sum(0, keepdim=True).clamp_min(1)
        mi, nmi, _ = _mi_nmi(counts_t)
        maj_task = float(per_task.max(1).values.mean())
        expert_purity = float((load * per_expert.max(0).values).sum())
        # permutation baseline: shuffle task labels of the same expert assignments
        g = torch.Generator().manual_seed(perm_seed + 12345)
        flat = torch.cat([torch.full((counts_t[k].sum().long().item(),), k, dtype=torch.long)
                          for k in range(counts_t.shape[0])])
        expert_ids = torch.cat([torch.full((int(c),), j, dtype=torch.long)
                                for j, c in enumerate(counts_t.sum(0))])
        base_nmi, base_maj = [], []
        for _ in range(n_perm):
            p = flat[torch.randperm(flat.numel(), generator=g)]
            ct = torch.zeros(counts_t.shape)
            for k in range(counts_t.shape[0]):
                ct[k] = torch.bincount(expert_ids[p == k], minlength=e).float()
            _, n_i, _ = _mi_nmi(ct)
            base_nmi.append(n_i)
            base_maj.append(float((ct / ct.sum(1, keepdim=True).clamp_min(1)).max(1).values.mean()))
        # soft (top-2 weighted) load distribution
        soft = torch.zeros(e)
        for t in tasks:
            probs = F.softmax(ad.gate(model.hidden(t.test_x)), dim=-1)
            topv, topi = probs.topk(ad.k, dim=-1)
            topv = topv / topv.sum(-1, keepdim=True).clamp_min(1e-9)
            soft += torch.zeros(e).scatter_add(0, topi.reshape(-1), topv.reshape(-1))
        soft = soft / total
    return dict(
        n_experts=e, top_k=ad.k, aux_mode=getattr(ad, "aux_mode", None),
        used_experts=int((load > 0).sum()),
        used_experts_ge_0p5pct=int((load >= 0.005).sum()),
        dead_experts_lt_0p5pct=int((load < 0.005).sum()),
        min_expert_load=float(load.min()), max_expert_load=float(load.max()),
        load_norm_entropy=_norm_entropy(load, e),
        soft_load_norm_entropy=_norm_entropy(soft, e),
        soft_load=[round(float(v), 4) for v in soft],
        load=[round(float(v), 4) for v in load],
        per_task_top1_experts=counts_t.long().tolist(),
        per_task_distinct_top1_experts=[int((row > 0).sum()) for row in counts_t],
        per_task_majority_expert_share=maj_task,
        per_task_majority_expert_share_chance=float(statistics.mean(base_maj)),
        expert_task_purity=expert_purity,
        task_expert_mi=mi, task_expert_nmi=nmi,
        task_expert_nmi_chance=float(statistics.mean(base_nmi)),
        last_aux=float(ad.last_aux.detach()) if ad.last_aux is not None else None,
    )


def run_lb(lam, seeds):
    out = {}
    for seed in seeds:
        tasks = build_tasks(seed)
        model = train_all_adapter(tasks, seed, "moe", aux_coef=lam, aux_mode="balanced")
        full = full_head_accuracy(model, tasks)
        rs = routing_specialization(model, tasks, perm_seed=seed)
        res = dict(
            task_acc_full=full["task_acc_full"],
            pair01_full=full["pair01_full"],
            per_task_full=full["per_task"],
            router=roc_router_acc(model, tasks),
            purity=float(statistics.mean(tag_purity(model, tasks).values())),
            routing=rs,
            adapter_params=int(sum(p.numel() for p in model.adapter.parameters())),
            adapter_macs_per_token=int(model.adapter.macs_per_token()),
        )
        out[str(seed)] = res
        print(f"[moe_lb lam={lam}] seed={seed} full={res['task_acc_full']:.4f} "
              f"used={rs['used_experts']}/{rs['n_experts']} dead={rs['dead_experts_lt_0p5pct']} "
              f"max_load={rs['max_expert_load']:.3f} ent={rs['load_norm_entropy']:.3f} "
              f"NMI={rs['task_expert_nmi']:.3f} (chance {rs['task_expert_nmi_chance']:.3f}) "
              f"maj={rs['per_task_majority_expert_share']:.3f} "
              f"soft_ent={rs['soft_load_norm_entropy']:.3f}")

    def m(fn):
        return statistics.mean(fn(out[str(s)]) for s in seeds)

    def sd(fn):
        xs = [fn(out[str(s)]) for s in seeds]
        return statistics.stdev(xs) if len(xs) > 1 else 0.0

    summary = dict(
        lam=lam, aux_mode="balanced",
        task_acc_full=m(lambda r: r["task_acc_full"]),
        task_acc_full_sd=sd(lambda r: r["task_acc_full"]),
        pair01_full=m(lambda r: r["pair01_full"]),
        router_global=m(lambda r: r["router"]["global_acc"]),
        purity=m(lambda r: r["purity"]),
        adapter_params=out[str(seeds[0])]["adapter_params"],
        adapter_macs_per_token=out[str(seeds[0])]["adapter_macs_per_token"],
        used_experts=m(lambda r: r["routing"]["used_experts"]),
        used_experts_per_seed=[out[str(s)]["routing"]["used_experts"] for s in seeds],
        dead_experts=m(lambda r: r["routing"]["dead_experts_lt_0p5pct"]),
        max_expert_load=m(lambda r: r["routing"]["max_expert_load"]),
        min_expert_load=m(lambda r: r["routing"]["min_expert_load"]),
        load_norm_entropy=m(lambda r: r["routing"]["load_norm_entropy"]),
        soft_load_norm_entropy=m(lambda r: r["routing"]["soft_load_norm_entropy"]),
        task_expert_nmi=m(lambda r: r["routing"]["task_expert_nmi"]),
        task_expert_nmi_chance=m(lambda r: r["routing"]["task_expert_nmi_chance"]),
        task_expert_nmi_per_seed=[out[str(s)]["routing"]["task_expert_nmi"] for s in seeds],
        per_task_majority_expert_share=m(lambda r: r["routing"]["per_task_majority_expert_share"]),
        per_task_majority_expert_share_chance=m(
            lambda r: r["routing"]["per_task_majority_expert_share_chance"]),
        expert_task_purity=m(lambda r: r["routing"]["expert_task_purity"]),
        per_task_distinct_top1_experts=m(
            lambda r: float(statistics.mean(r["routing"]["per_task_distinct_top1_experts"]))),
        last_aux=m(lambda r: r["routing"]["last_aux"] or 0.0),
    )
    return out, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lam", type=float, required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--out", default=os.path.join("..", "mesures"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    res, summary = run_lb(args.lam, args.seeds)
    tag = str(args.lam).replace(".", "p")
    path = os.path.join(args.out, f"plateau_moe_lb_{tag}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(dict(experiment="moe_load_balancing", bench="6 tasks, hidden 64, 5 seeds",
                       lam=args.lam, seeds=args.seeds, summary=summary, results=res),
                  fh, indent=2)
    print(f"== moe_lb lam={args.lam} -> {path}")
    print("   summary:", json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                                    for k, v in summary.items()}))


if __name__ == "__main__":
    main()
