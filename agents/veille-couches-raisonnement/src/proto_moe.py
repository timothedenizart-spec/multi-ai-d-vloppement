"""Prototype de mesure — MoE fin à FLOPs constants sur le pont (remplace DenseBridgeMLP 384).

Protocole apparié au contrôle `arm_base384` (sprint-ponts) :
  - socle gelé base_s{seed}.pt ; 400 pas, lots 2801..3200, batch 8, seq 128,
    lr 3e-3, AdamW wd 0.01, clip 1.0, 1 thread ; bancs propres + val_sub256 ;
  - bras `moe` : 1 expert partagé 48->192->48 + 4 experts routés 48->192->48 en top-1
    + routeur 48->4 ; perte CE_LM + 0.01 * aux_equiv (Switch : E * sum_e f_e P_e).
    Un seul expert routé actif par jeton -> même budget de FLOPs que le MLP dense 384.
  - contrôle : JSON commités sprint-ponts/.../arm_base384_s{seed}.json (mêmes socles, mêmes lots).
Aucune mesure de temps machine n'est exploitée ici (machine partagée avec une tranche lourde).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
AGENT_DIR = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from proto_attn import resolve_sprint_root  # noqa: E402


class MoEBridge(nn.Module):
    """Expert partagé + E experts top-1 (caché 192), porte vectorielle 48 init 0.1."""

    def __init__(self, d_model: int = 48, hidden: int = 192, n_experts: int = 4, top_k: int = 1):
        super().__init__()
        if top_k != 1:
            raise ValueError("top_k=1 uniquement (FLOPs constants)")
        self.d_model, self.hidden, self.n_experts, self.top_k = d_model, hidden, n_experts, top_k
        self.norm = nn.LayerNorm(d_model)
        self.shared_inp = nn.Linear(d_model, hidden)
        self.shared_out = nn.Linear(hidden, d_model)
        self.experts_inp = nn.ModuleList([nn.Linear(d_model, hidden) for _ in range(n_experts)])
        self.experts_out = nn.ModuleList([nn.Linear(hidden, d_model) for _ in range(n_experts)])
        self.router = nn.Linear(d_model, n_experts)
        with torch.no_grad():
            self.shared_out.weight.mul_(0.5)
            self.shared_out.bias.zero_()
            for eo in self.experts_out:
                eo.weight.mul_(0.5)
                eo.bias.zero_()
        self.gate = nn.Parameter(torch.full((d_model,), 0.1))

    def forward(self, h: torch.Tensor) -> dict:
        b, length, d = h.shape
        flat = self.norm(h).reshape(b * length, d)
        probs = F.softmax(self.router(flat), dim=-1)          # (N, E)
        top_probs, top_idx = probs.max(dim=-1)                # top-1
        with torch.no_grad():
            onehot = F.one_hot(top_idx, num_classes=self.n_experts).float()
            f = onehot.mean(dim=0)                            # fraction routée
        p_mean = probs.mean(dim=0)
        aux = self.n_experts * (f * p_mean).sum()             # perte d'équilibrage Switch
        y = self.shared_out(F.gelu(self.shared_inp(flat)))
        routed = torch.zeros_like(y)
        for e in range(self.n_experts):
            idx_e = (top_idx == e).nonzero(as_tuple=False).squeeze(1)
            if idx_e.numel() == 0:
                continue
            xe = flat.index_select(0, idx_e)
            ye = self.experts_out[e](F.gelu(self.experts_inp[e](xe)))
            ye = ye * top_probs.index_select(0, idx_e).unsqueeze(-1)
            routed = routed.index_add(0, idx_e, ye)
        delta = (self.gate * (y + routed)).reshape(b, length, d)
        return {"delta": delta, "aux": aux, "top_idx": top_idx.reshape(b, length),
                "top_probs": top_probs.reshape(b, length)}


class PulseMoE(nn.Module):
    """Socle gelé + pont MoE fin (même position que le pont dense v7)."""

    def __init__(self, base: nn.Module, hidden: int = 192, n_experts: int = 4):
        super().__init__()
        self.base = base
        self.d_model = base.d_model
        self.moe = MoEBridge(self.d_model, hidden=hidden, n_experts=n_experts, top_k=1)

    def bridge_params(self) -> list[nn.Parameter]:
        return list(self.moe.parameters())

    def forward(self, x: torch.Tensor) -> dict:
        h = self.base.emb(x)
        h = h + self.base.memory(h)
        moe = self.moe(h)
        h = h + moe["delta"]
        ctm = self.base.ctm(h)
        h = h + ctm["latents"][:, -1]
        h = self.base.refine(h, detach_between_steps=True)["out"]
        for k, (branch, gate) in enumerate(zip(self.base.branches, self.base.gates)):
            h = h + gate * branch(self.base.ortho.project_out(h, n_locked=k))
        if self.base.adapter is not None:
            h = h + self.base.adapter(h)
        logits = self.base.head(self.base.norm(h)) + self.base.aux_scale * ctm["logits"].mean(dim=1)
        return {"logits": logits, "aux": moe["aux"], "top_idx": moe["top_idx"],
                "top_probs": moe["top_probs"]}

    def param_counts(self) -> dict:
        base_n = int(sum(p.numel() for p in self.base.parameters()))
        moe_n = int(sum(p.numel() for p in self.moe.parameters()))
        return {"base": base_n, "moe": moe_n, "total": base_n + moe_n}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--hidden", type=int, default=192)
    ap.add_argument("--n-experts", type=int, default=4)
    ap.add_argument("--aux-weight", type=float, default=0.01)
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
    tag = f"proto_moe_s{seed}"
    guard = MemoryGuard(tag).start()
    t0 = time.time()
    payload = torch.load(sprint_root / "work" / "base" / f"base_s{seed}.pt", map_location="cpu",
                         weights_only=False)
    cfg = make_cfg(seed, max_steps=2800)
    base = build_model(cfg)
    base.load_state_dict(payload["model"], strict=True)
    base.eval()
    for p in base.parameters():
        p.requires_grad = False
    model = PulseMoE(base, hidden=args.hidden, n_experts=args.n_experts)
    model.eval()
    for p in model.base.parameters():
        p.requires_grad = False
    for p in model.bridge_params():
        p.requires_grad = True

    tok, data = load_inputs()
    opt = torch.optim.AdamW([{"params": model.bridge_params(), "lr": args.lr}], weight_decay=0.01)
    logs = AGENT_DIR / "work" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    log_fh = (logs / f"{tag}.jsonl").open("w", encoding="utf-8")

    model.train()
    train_t0 = time.time()
    first_loss = None
    last = {}
    load_counts = torch.zeros(args.n_experts, dtype=torch.long)
    last_probs_mean = None
    for step in range(1, steps + 1):
        x, y, _ = token_batch(data, 8, 128, 2800 + step, seed=seed)
        opt.zero_grad(set_to_none=True)
        out = model(x)
        logits = out["logits"]
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        aux = out["aux"]
        loss = ce + args.aux_weight * aux
        loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(model.bridge_params(), 1.0))
        opt.step()
        with torch.no_grad():
            load_counts += torch.bincount(out["top_idx"].reshape(-1), minlength=args.n_experts)
            last_probs_mean = out["top_probs"].mean().item()
        if first_loss is None:
            first_loss = float(loss.detach())
        if step <= 2 or step % 100 == 0 or step == steps:
            row = {"tag": tag, "step": step, "batch": 2800 + step, "loss": float(loss.detach()),
                   "ce": float(ce.detach()), "aux": float(aux.detach()),
                   "grad_norm": gnorm, "elapsed_s": time.time() - train_t0, "rss_gib": guard.peak}
            log_fh.write(json.dumps(row) + "\n")
            log_fh.flush()
            print(f"[{tag}] {step}/{steps} ce {row['ce']:.4f} aux {row['aux']:.4f} g {gnorm:.3f} "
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
    load_frac = (load_counts.float() / load_counts.sum().clamp(min=1)).tolist()
    metrics = {
        "arm": "moe", "seed": seed, "hidden": args.hidden, "n_experts": args.n_experts,
        "top_k": 1, "aux_weight": args.aux_weight,
        "protocol": {
            "base": f"base_s{seed}.pt (2800 pas)", "phase": "frozen bridge only",
            "start_batch": 2800, "steps": steps, "lr_bridge": args.lr,
            "weight_decay": 0.01, "clip": 1.0, "batch_size": 8, "seq_len": 128, "threads": 1,
            "control": "sprint-ponts/agents/sprint-ponts/mesures/arm_base384_s*.json",
            "criterion": "banc propre externe (232 phrases, 10 818 jetons)",
            "note": "mêmes socles, mêmes lots 2801..3200, mêmes pas, même lr ; "
                    "pont MoE fin (partagé 192 + 4 experts 192 top-1, routeur 4) à la place du MLP dense 384",
        },
        "params": model.param_counts(),
        "first_step_loss": first_loss,
        "train_seconds": train_seconds,
        "val_sub256_bpc": val_sub["val_bpc"],
        "eval": ev,
        "router": {"expert_load": load_frac, "top_prob_mean_last": last_probs_mean,
                   "gate_abs_mean": float(model.moe.gate.detach().abs().mean())},
        "last_step": last,
        "eval_seconds": time.time() - eval_t0,
        "totals": {"seconds": time.time() - t0, "peak_rss_gib": max(guard.stop(), peak_rss_gib())},
    }
    out_dir = AGENT_DIR / "mesures"
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(out_dir / f"proto_moe_s{seed}.json", metrics)
    torch.save({"model": model.state_dict(), "seed": seed}, AGENT_DIR / "work" / f"{tag}.pt")
    log_fh.close()
    print(f"[{tag}] FINAL val_sub256 {metrics['val_sub256_bpc']:.6f} "
          f"clean_large {ev['clean_large']['bpc']:.6f} clean_ext {ev['clean_ext']['bpc']:.6f} "
          f"train {train_seconds:.1f}s total {metrics['totals']['seconds']:.1f}s "
          f"load {[round(v, 3) for v in load_frac]} params {metrics['params']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
