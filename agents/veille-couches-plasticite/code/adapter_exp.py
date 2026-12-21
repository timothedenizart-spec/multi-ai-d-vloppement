"""Paired prototype: replace a dense residual adapter by a sparse adapter on the
synthetic benchmark of sprint-reconnaissance (6 tasks, 16 dims, hidden 64).

Arms (same base init, same tasks, same seeds, same optimizer budget):
  ctrl  : no adapter (reference without adapter)
  dense : ResidualAdapter analogue 64 -> 512 -> 64 (reduced width; see below)
  moe   : shared expert + 12 fine experts (width 32), top-2 routing + load-balance loss
  pkm   : product-key memory, 32 x 32 = 1024 slots x 64 values, top-8 lookup

Why 512 and not 4842: the real P.U.L.S.E. adapter is 48 -> 4842 -> 48 (469 722 p).
With hidden 64 on this bench, keeping the same ratio (101x) would give ~6 464 units
and blow the <= 5 min / 1 thread budget. Dense width 512 (8x) is the largest size
we test here; all arms share the same integration point (h + adapter(h) before the
output head) and the same optimization budget (150 steps/task + 150 output-head
cleanup steps, Adam lr 3e-3, batch 64).

No machine-time measurement is recorded. One thread, one process, 5 seeds.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics

import torch
import torch.nn as nn
import torch.nn.functional as F

from bench import build_tasks
from recon import ReconNet, tag_purity
from run_sprint import H, WORKSPACE, roc_router_acc

torch.set_num_threads(1)


# --------------------------------------------------------------------------- #
# Adapters
# --------------------------------------------------------------------------- #
class DenseAdapter(nn.Module):
    """Analogue of PULSE ResidualAdapter: Linear-GELU-Linear, output zero-init."""

    def __init__(self, d=64, hidden=512):
        super().__init__()
        self.inp = nn.Linear(d, hidden)
        self.out = nn.Linear(hidden, d)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        return self.out(F.gelu(self.inp(x)))

    def macs_per_token(self):
        d, h = self.inp.in_features, self.inp.out_features
        return d * h + h * d


class MoEAdapter(nn.Module):
    """Shared expert + fine-grained routed experts (top-k), residual zero-init.

    aux_mode:
      "balanced"        : differentiable importance + soft-load MSE loss. Pushes the
                          mean gate probabilities and the actual top-k routing weights
                          towards uniform, so dead experts get a real gradient.
      "switch_detached" : legacy phase-2 Switch term, computed under no_grad (no
                          gradient; kept only to reproduce plateau_adapter_moe.json).
    """

    def __init__(self, d=64, n_experts=12, width=32, k=2, shared_width=64,
                 aux_mode="balanced"):
        super().__init__()
        self.d, self.n_experts, self.width, self.k = d, n_experts, width, k
        self.aux_mode = aux_mode
        self.shared = nn.Sequential(nn.Linear(d, shared_width), nn.GELU(),
                                    nn.Linear(shared_width, d))
        nn.init.zeros_(self.shared[-1].weight)
        nn.init.zeros_(self.shared[-1].bias)
        self.gate = nn.Linear(d, n_experts)
        self.experts = nn.ModuleList([nn.Sequential(
            nn.Linear(d, width), nn.GELU(), nn.Linear(width, d)
        ) for _ in range(n_experts)])
        for e in self.experts:
            nn.init.zeros_(e[-1].weight)
            nn.init.zeros_(e[-1].bias)
        self.last_aux = None

    def forward(self, x):
        logits = self.gate(x)
        probs = F.softmax(logits, dim=-1)
        topv, topi = probs.topk(self.k, dim=-1)
        topv = topv / topv.sum(-1, keepdim=True).clamp_min(1e-9)
        out = self.shared(x)
        for e_idx in range(self.n_experts):
            hits = (topi == e_idx)
            mask = hits.any(-1)
            if not bool(mask.any()):
                continue
            w = (topv * hits.float()).sum(-1, keepdim=True)[mask]
            out[mask] = out[mask] + w * self.experts[e_idx](x[mask])
        if self.training:
            e = self.n_experts
            mean_p = probs.mean(0)
            if self.aux_mode == "balanced":
                uniform = 1.0 / e
                soft = probs.new_zeros(e).scatter_add(
                    0, topi.reshape(-1), topv.reshape(-1)) / x.shape[0]
                self.last_aux = (e * ((mean_p - uniform) ** 2).sum()
                                 + e * ((soft - uniform) ** 2).sum())
            else:
                # Legacy phase-2 term: detached, so it contributes no gradient.
                with torch.no_grad():
                    counts = torch.bincount(topi[:, 0], minlength=e).float()
                    frac = counts / counts.sum().clamp_min(1.0)
                    self.last_aux = e * (frac * mean_p).sum()
        return out

    def macs_per_token(self):
        d, e, w, k = self.d, self.n_experts, self.width, self.k
        sw = self.shared[0].out_features
        return d * sw + sw * d + d * e + k * (d * w + w * d)


class PKMAdapter(nn.Module):
    """Product-key memory adapter: m x m slots, top-k values, residual zero-init.

    normalize=False: dot-product keys (first attempt). normalize=True: cosine keys
    with a learnable scale (variant to test whether collapse is init or principle).
    """

    def __init__(self, d=64, m=32, d_key=16, k=8, normalize=False):
        super().__init__()
        self.d, self.m, self.d_key, self.k = d, m, d_key, k
        self.normalize = normalize
        self.q = nn.Linear(d, 2 * d_key)
        self.K1 = nn.Parameter(torch.randn(m, d_key) / math.sqrt(d_key))
        self.K2 = nn.Parameter(torch.randn(m, d_key) / math.sqrt(d_key))
        self.V = nn.Parameter(torch.randn(m * m, d) / math.sqrt(d))
        self.out = nn.Linear(d, d)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        if normalize:
            self.log_scale = nn.Parameter(torch.tensor(math.log(4.0)))

    def slot_scores(self, x):
        q = self.q(x)
        q1, q2 = q[:, :self.d_key], q[:, self.d_key:]
        if self.normalize:
            q1 = F.normalize(q1, dim=-1)
            q2 = F.normalize(q2, dim=-1)
            a = q1 @ F.normalize(self.K1, dim=-1).T
            b = q2 @ F.normalize(self.K2, dim=-1).T
            scale = F.softplus(self.log_scale) + 0.1
            return ((a[:, :, None] + b[:, None, :]) * scale).reshape(x.shape[0], self.m * self.m)
        a = q1 @ self.K1.T            # (N, m)
        b = q2 @ self.K2.T            # (N, m)
        return (a[:, :, None] + b[:, None, :]).reshape(x.shape[0], self.m * self.m)

    def forward(self, x):
        scores = self.slot_scores(x)
        topv, topi = scores.topk(self.k, dim=-1)
        w = F.softmax(topv, dim=-1)
        vals = self.V[topi]           # (N, k, d)
        pooled = (w[..., None] * vals).sum(1)
        return self.out(pooled)

    def macs_per_token(self):
        d, m, dk, k = self.d, self.m, self.d_key, self.k
        return d * 2 * dk + 2 * m * dk + k * d + d * d


def make_adapter(kind, aux_mode="balanced"):
    if kind == "ctrl":
        return None
    if kind == "dense":
        return DenseAdapter(d=H, hidden=512)
    if kind == "dense134":
        return DenseAdapter(d=H, hidden=134)   # same active MACs as MoE (17 152)
    if kind == "dense460":
        return DenseAdapter(d=H, hidden=460)   # same params as MoE (59 404)
    if kind == "moe":
        return MoEAdapter(d=H, n_experts=12, width=32, k=2, shared_width=64,
                          aux_mode=aux_mode)
    if kind == "pkm":
        return PKMAdapter(d=H, m=32, d_key=16, k=8)
    if kind == "pkm_cos":
        return PKMAdapter(d=H, m=32, d_key=16, k=8, normalize=True)
    raise ValueError(kind)


# --------------------------------------------------------------------------- #
# Network: same ReconNet + adapter on the hidden representation
# --------------------------------------------------------------------------- #
class AdapterNet(ReconNet):
    def __init__(self, h=H, seed=0, kind="ctrl", aux_coef=0.01, aux_mode="balanced"):
        super().__init__(h=h, seed=seed)
        self.kind = kind
        self.adapter = make_adapter(kind, aux_mode=aux_mode)
        self.aux_coef = float(aux_coef) if kind == "moe" else 0.0

    def represent(self, x):
        h0 = self.hidden(x)
        if self.adapter is None:
            return h0
        return h0 + self.adapter(h0)

    def forward_out(self, x, cols=None):
        h = self.represent(x)
        out = h @ self.W_out.T + self.b_out
        return out if cols is None else out[:, cols]

    # Same loop as ReconNet.train_task, with the MoE auxiliary loss added (0 otherwise).
    def train_task(self, task, rule="align_act", workspace=WORKSPACE, steps=150,
                   lr=3e-3, batch=64, seed=0):
        gen = torch.Generator().manual_seed(seed * 1000 + task.idx + 7)
        ws = self.select_workspace(task, rule, workspace, gen)
        halo = self.neighbours(ws, int(round(0.25 * workspace)), exclude=[])
        active = sorted(set(ws) | set(halo))
        mask = torch.zeros(self.h, dtype=torch.bool)
        mask[torch.tensor(active)] = True
        self.set_freeze(mask, self.frozen_cols)
        opt = torch.optim.Adam(self.parameters(), lr=lr)
        modified = set()
        for _ in range(steps):
            i = torch.randint(0, task.train_x.shape[0], (batch,), generator=gen)
            xb, yb = task.train_x[i], task.train_y[i]
            out = self.forward_out(xb, task.slice)
            loss = F.cross_entropy(out, yb)
            if self.aux_coef and self.adapter is not None and self.adapter.last_aux is not None:
                loss = loss + self.aux_coef * self.adapter.last_aux
            opt.zero_grad()
            loss.backward()
            self.post_backward()
            before = (self.W_in.detach()[active].clone(),
                      self.W_out.detach()[:, active].clone())
            opt.step()
            self.post_step()
            after = (self.W_in.detach()[active], self.W_out.detach()[:, active])
            for j, nid in enumerate(active):
                if (not torch.equal(before[0][j], after[0][j])
                        or not torch.equal(before[1][:, j], after[1][:, j])):
                    self.n_mods[nid] += 1
                    self.total_mods += 1
                    modified.add(nid)
        for nid in ws:
            if self.symbol[nid] is None:
                self.symbol[nid] = task.symbol
                self.cum_digit[nid] = self.total_mods
        self._last_session_active = active
        self._last_session_modified = len(modified)
        return len(modified)


def train_all_adapter(tasks, seed, kind, aux_coef=0.01, aux_mode="balanced"):
    model = AdapterNet(h=H, seed=seed, kind=kind, aux_coef=aux_coef, aux_mode=aux_mode)
    for task in tasks:
        model.train_task(task, rule="align_act", workspace=WORKSPACE, seed=seed)
        model.stamp_session_digit("session")
        model.frozen_cols[task.slice] = True
    # Output-head cleanup exactly as run_sprint.train_all, adapter frozen.
    saved_frozen = model.frozen_cols.clone()
    model.frozen_cols = torch.zeros_like(saved_frozen)
    if model.adapter is not None:
        for p in model.adapter.parameters():
            p.requires_grad_(False)
    for task in tasks:
        model.train_output_head(task, seed=seed)
    if model.adapter is not None:
        for p in model.adapter.parameters():
            p.requires_grad_(True)
    model.frozen_cols = saved_frozen.clone()
    return model


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
def full_head_accuracy(model, tasks):
    """Task classification through hidden + adapter + the task's output slice."""
    per_task = {}
    correct = total = pair_c = pair_t = 0
    with torch.no_grad():
        for t in tasks:
            h = model.represent(t.test_x)
            logits = h @ model.W_out[t.slice].T + model.b_out[t.slice]
            pred = logits.argmax(1)
            ok = pred == t.test_y
            acc = float(ok.float().mean())
            per_task[t.symbol] = acc
            correct += int(ok.sum())
            total += pred.numel()
            if t.idx in (0, 1):
                pair_c += int(ok.sum())
                pair_t += pred.numel()
    return dict(task_acc_full=correct / total, pair01_full=pair_c / pair_t, per_task=per_task)


def routing_stats(model, tasks):
    ad = model.adapter
    if ad is None or model.kind.startswith("dense"):
        return dict(applicable=False)
    X = torch.cat([model.hidden(t.test_x) for t in tasks], 0)
    with torch.no_grad():
        if model.kind == "moe":
            probs = F.softmax(ad.gate(X), dim=-1)
            topi = probs.topk(ad.k, dim=-1).indices
            E = ad.n_experts
            counts = torch.bincount(topi[:, 0], minlength=E).float()
            load = counts / counts.sum()
            mean_p = probs.mean(0)
            ent = float(-(mean_p * mean_p.clamp_min(1e-9).log()).sum() / math.log(E))
            per_task, off = [], 0
            for t in tasks:
                n = t.test_x.shape[0]
                c = torch.bincount(topi[off:off + n, 0], minlength=E)
                per_task.append(c.tolist())
                off += n
            return dict(
                applicable=True, n_experts=E, top_k=ad.k,
                used_experts=int((counts > 0).sum()),
                dead_experts_lt_0p5pct=int((load < 0.005).sum()),
                max_expert_load=float(load.max()),
                load_norm_entropy=ent,
                load=[round(float(v), 4) for v in load],
                per_task_top1_experts=per_task,
                majority_share_per_task=[
                    float(max(row) / max(1, sum(row))) for row in per_task],
                last_aux=float(ad.last_aux) if ad.last_aux is not None else None,
            )
        if model.kind in ("pkm", "pkm_cos"):
            scores = ad.slot_scores(X)              # (N, m*m)
            topi = scores.topk(ad.k, dim=-1).indices
            n_slots = ad.m * ad.m
            counts = torch.bincount(topi[:, 0], minlength=n_slots).float()
            load = counts / counts.sum()
            used = int((counts > 0).sum())
            nz = load[load > 0]
            ent = float(-(nz * nz.log()).sum() / math.log(n_slots))
            top8_used = int(torch.unique(topi).numel())
            per_task, off = [], 0
            for t in tasks:
                n = t.test_x.shape[0]
                c = torch.bincount(topi[off:off + n, 0], minlength=n_slots)
                per_task.append(int((c > 0).sum()))
                off += n
            return dict(
                applicable=True, n_slots=n_slots, top_k=ad.k,
                used_top1_slots=used, used_top1_share=used / n_slots,
                used_slots_any_topk=top8_used, used_slots_any_topk_share=top8_used / n_slots,
                max_slot_load=float(load.max()),
                load_norm_entropy=ent,
                per_task_distinct_top1_slots=per_task,
            )
    raise ValueError(model.kind)


def run_arm(kind, seeds, aux_coef=0.01, aux_mode="balanced"):
    out = {}
    for seed in seeds:
        tasks = build_tasks(seed)
        model = train_all_adapter(tasks, seed, kind, aux_coef=aux_coef, aux_mode=aux_mode)
        full = full_head_accuracy(model, tasks)
        marked = {t.symbol: model.task_accuracy(t) for t in tasks}
        res = dict(
            task_acc_full=full["task_acc_full"],
            pair01_full=full["pair01_full"],
            per_task_full=full["per_task"],
            task_acc_marked=float(statistics.mean(marked.values())),
            per_task_marked=marked,
            router=roc_router_acc(model, tasks),
            purity=float(statistics.mean(tag_purity(model, tasks).values())),
            routing=routing_stats(model, tasks),
            adapter_params=int(sum(p.numel() for p in model.adapter.parameters()))
            if model.adapter is not None else 0,
            adapter_macs_per_token=int(model.adapter.macs_per_token())
            if model.adapter is not None else 0,
        )
        out[str(seed)] = res
        r = res["routing"]
        extra = ""
        if r.get("applicable") and kind == "moe":
            extra = (f" experts_used={r['used_experts']}/{r['n_experts']}"
                     f" max_load={r['max_expert_load']:.3f}"
                     f" dead={r['dead_experts_lt_0p5pct']}"
                     f" ent={r['load_norm_entropy']:.3f}")
        elif r.get("applicable") and kind in ("pkm", "pkm_cos"):
            extra = (f" slots_used={r['used_top1_slots']}/{r['n_slots']}"
                     f" max_load={r['max_slot_load']:.4f}"
                     f" ent={r['load_norm_entropy']:.3f}")
        print(f"[adapter:{kind}] seed={seed} full={res['task_acc_full']:.3f} "
              f"pair01={res['pair01_full']:.3f} marked={res['task_acc_marked']:.3f} "
              f"router={res['router']['global_acc']:.3f} purity={res['purity']:.3f}{extra}")

    def m(fn):
        return statistics.mean(fn(out[str(s)]) for s in seeds)

    def sd(fn):
        xs = [fn(out[str(s)]) for s in seeds]
        return statistics.stdev(xs) if len(xs) > 1 else 0.0

    summary = dict(
        task_acc_full=m(lambda r: r["task_acc_full"]),
        task_acc_full_sd=sd(lambda r: r["task_acc_full"]),
        pair01_full=m(lambda r: r["pair01_full"]),
        task_acc_marked=m(lambda r: r["task_acc_marked"]),
        router_global=m(lambda r: r["router"]["global_acc"]),
        router_pair01=m(lambda r: r["router"]["pair01_acc"]),
        purity=m(lambda r: r["purity"]),
        adapter_params=out[str(seeds[0])]["adapter_params"],
        adapter_macs_per_token=out[str(seeds[0])]["adapter_macs_per_token"],
    )
    if kind == "moe":
        summary.update(
            used_experts=out[str(seeds[0])]["routing"]["used_experts"],
            dead_experts_lt_0p5pct=out[str(seeds[0])]["routing"]["dead_experts_lt_0p5pct"],
            max_expert_load=m(lambda r: r["routing"]["max_expert_load"]),
            load_norm_entropy=m(lambda r: r["routing"]["load_norm_entropy"]),
        )
    if kind in ("pkm", "pkm_cos"):
        summary.update(
            used_top1_slots=m(lambda r: r["routing"]["used_top1_slots"]),
            n_slots=out[str(seeds[0])]["routing"]["n_slots"],
            max_slot_load=m(lambda r: r["routing"]["max_slot_load"]),
            load_norm_entropy=m(lambda r: r["routing"]["load_norm_entropy"]),
        )
    return out, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["ctrl", "dense", "dense134", "dense460",
                                                   "moe", "pkm", "pkm_cos"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--aux", type=float, default=0.01)
    ap.add_argument("--aux-mode", dest="aux_mode", default="balanced",
                    choices=["balanced", "switch_detached"])
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out", default=os.path.join("..", "mesures"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    res, summary = run_arm(args.arm, args.seeds, aux_coef=args.aux, aux_mode=args.aux_mode)
    suffix = f"_{args.tag}" if args.tag else ""
    path = os.path.join(args.out, f"plateau_adapter_{args.arm}{suffix}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(dict(
            experiment="adapter_replacement", arm=args.arm, seeds=args.seeds,
            bench=dict(tasks=6, d_in=16, hidden=64,
                       dense_hidden={"dense": 512, "dense134": 134, "dense460": 460}.get(args.arm),
                       dense_note="width reduced to 512 (8x) instead of PULSE 4842 (101x) for <=5 min budget"),
            moe=dict(n_experts=12, width=32, top_k=2, shared_width=64, aux_coef=args.aux,
                     aux_mode=args.aux_mode),
            pkm=dict(m=32, slots=1024, d_key=16, top_k=8,
                     normalize=(args.arm == "pkm_cos")),
            summary=summary, results=res,
        ), fh, indent=2)
    print(f"== adapter:{args.arm} -> {path}")
    print("   summary:", json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                                    for k, v in summary.items()}))


if __name__ == "__main__":
    main()
