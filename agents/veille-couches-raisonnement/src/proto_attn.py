"""Prototype de mesure — greffe d'attention causale multi-tête sur le pont dense 384.

But : premier signal mesuré pour la proposition n°1 (pont d'attention causale,
hybridation attention + DeltaNet). On reprend exactement le protocole apparié du
sprint-ponts (`arm_base384`) :
  - socle P.U.L.S.E. gelé (base_s{seed}.pt, 2800 pas, graines 0/1/2) ;
  - même pont DenseBridgeMLP 48->384->48 (init identique au contrôle pour la même graine) ;
  - même phase : ponts seuls, 400 pas, lots 2801..3200, batch 8, seq 128, lr 3e-3,
    AdamW wd 0.01, clip 1.0, 1 thread ;
  - même évaluation : banc propre large (116 phrases), banc propre externe (232 phrases),
    val_sub256 (256 fenêtres).
Seule différence du bras `attn` : un pont d'attention causale 2 têtes (d_head 24, RoPE,
sortie résiduelle avec porte vectorielle 48 initialisée à 0.1), ajouté après le MLP dense.

Le contrôle `base384` n'est pas réentraîné : on lit les JSON commités dans
sprint-ponts/agents/sprint-ponts/mesures/arm_base384_s{seed}.json (mêmes socles, mêmes lots).

Ce script dépend du worktree local `sprint-ponts` (vendor socle, assets, work/base/base_s*.pt,
work/clean/*.csv) qui n'est pas versionné ici. Aucun poids n'est commité.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import psutil
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
AGENT_DIR = HERE.parent


def resolve_sprint_root(cli_value: str | None) -> Path:
    if cli_value:
        return Path(cli_value).resolve()
    for base in HERE.parents:
        cand = base / "sprint-ponts" / "agents" / "sprint-ponts"
        if (cand / "src" / "common.py").exists():
            return cand.resolve()
    return (HERE.parents[4] / "sprint-ponts" / "agents" / "sprint-ponts").resolve()


class RoPE(nn.Module):
    """Rotary position embedding (cos/sin mis en tampons pour L <= max_len)."""

    def __init__(self, head_dim: int, max_len: int = 1024, base: float = 10000.0):
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError("head_dim must be even for RoPE")
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        pos = torch.arange(max_len).float()
        freqs = torch.outer(pos, inv_freq)
        self.register_buffer("cos", freqs.cos(), persistent=False)
        self.register_buffer("sin", freqs.sin(), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x : (B, H, L, Dh)
        length = x.shape[2]
        half = x.shape[-1] // 2
        cos = self.cos[:length].view(1, 1, length, half)
        sin = self.sin[:length].view(1, 1, length, half)
        x1, x2 = x[..., :half], x[..., half:]
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class CausalAttnBridge(nn.Module):
    """Une couche d'attention multi-tête causale résiduelle (2 têtes, RoPE, porte 48)."""

    def __init__(self, d_model: int = 48, n_heads: int = 2, max_len: int = 1024):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model)
        with torch.no_grad():
            self.out.weight.mul_(0.5)
            self.out.bias.zero_()
        self.gate = nn.Parameter(torch.full((d_model,), 0.1))
        self.rope = RoPE(self.head_dim, max_len=max_len)
        self.scale = self.head_dim ** -0.5

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        b, length, d = h.shape
        qkv = self.qkv(h).view(b, length, 3, self.n_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, H, L, Dh)
        q = self.rope(qkv[0])
        k = self.rope(qkv[1])
        v = qkv[2]
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # (B, H, L, L)
        causal = torch.tril(torch.ones(length, length, dtype=torch.bool, device=h.device))
        scores = scores.masked_fill(~causal, float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        y = torch.matmul(attn, v)  # (B, H, L, Dh)
        y = y.transpose(1, 2).reshape(b, length, d)
        return self.gate * self.out(y)


class PulseAttn(nn.Module):
    """Socle gelé + pont MLP dense 384 + (option) pont d'attention ou 2e passe du mixer."""

    def __init__(self, base: nn.Module, variant: str = "attn", hidden: int = 384, seed: int = 0):
        super().__init__()
        if variant not in ("attn", "base384", "loopmem", "wide"):
            raise ValueError(f"unknown variant {variant!r}")
        from sprint_model import DenseBridgeMLP

        self.variant = variant
        self.base = base
        self.d_model = base.d_model
        # Construit en premier, avant tout appel à manual_seed : même init MLP que le contrôle.
        self.mlp = DenseBridgeMLP(self.d_model, hidden=hidden, variant="base384")
        self.attn = None
        self.loop_gate = None
        if variant == "attn":
            torch.manual_seed(int(seed) * 7919 + 13)
            self.attn = CausalAttnBridge(self.d_model, n_heads=2)
        if variant == "loopmem":
            # 2e passe du mixer DeltaNet gelé, poids partagés, porte vectorielle 48 initialisée à 0.1
            self.loop_gate = nn.Parameter(torch.full((self.d_model,), 0.1))

    def bridge_params(self) -> list[nn.Parameter]:
        out = list(self.mlp.parameters())
        if self.attn is not None:
            out.extend(list(self.attn.parameters()))
        if self.loop_gate is not None:
            out.append(self.loop_gate)
        return out

    def forward(self, x: torch.Tensor) -> dict:
        h = self.base.emb(x)
        h = h + self.base.memory(h)
        h = h + self.mlp(h)
        if self.attn is not None:
            h = h + self.attn(h)
        if self.loop_gate is not None:
            h = h + self.loop_gate * self.base.memory.delta(h)["out"]
        ctm = self.base.ctm(h)
        h = h + ctm["latents"][:, -1]
        h = self.base.refine(h, detach_between_steps=True)["out"]
        for k, (branch, gate) in enumerate(zip(self.base.branches, self.base.gates)):
            h = h + gate * branch(self.base.ortho.project_out(h, n_locked=k))
        if self.base.adapter is not None:
            h = h + self.base.adapter(h)
        logits = self.base.head(self.base.norm(h)) + self.base.aux_scale * ctm["logits"].mean(dim=1)
        return {"logits": logits}

    def gates_info(self) -> dict:
        info = {"variant": self.variant, "mlp_gate_abs_mean": float(self.mlp.gate.detach().abs().mean())}
        if self.attn is not None:
            info["attn_gate_abs_mean"] = float(self.attn.gate.detach().abs().mean())
        if self.loop_gate is not None:
            info["loop_gate_abs_mean"] = float(self.loop_gate.detach().abs().mean())
        return info

    def param_counts(self) -> dict:
        base_n = int(sum(p.numel() for p in self.base.parameters()))
        mlp_n = int(sum(p.numel() for p in self.mlp.parameters()))
        attn_n = int(sum(p.numel() for p in self.attn.parameters())) if self.attn is not None else 0
        loop_n = int(self.loop_gate.numel()) if self.loop_gate is not None else 0
        return {"base": base_n, "mlp": mlp_n, "attn": attn_n, "loop_gate": loop_n,
                "total": base_n + mlp_n + attn_n + loop_n}


def run_one(variant: str, seed: int, steps: int, lr: float, hidden: int, sprint_root: Path,
            out_dir: Path, work_dir: Path) -> int:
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
    tag = f"proto_attn_{variant}_s{seed}"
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
    model = PulseAttn(base, variant=variant, hidden=hidden, seed=seed)
    model.eval()
    for p in model.base.parameters():
        p.requires_grad = False
    for p in model.bridge_params():
        p.requires_grad = True

    tok, data = load_inputs()
    opt = torch.optim.AdamW([{"params": model.bridge_params(), "lr": lr}], weight_decay=0.01)
    work_logs = work_dir / "logs"
    work_logs.mkdir(parents=True, exist_ok=True)
    log_fh = (work_logs / f"{tag}.jsonl").open("w", encoding="utf-8")

    model.train()
    train_t0 = time.time()
    first_loss = None
    for step in range(1, steps + 1):
        x, y, _ = token_batch(data, 8, 128, 2800 + step, seed=seed)
        opt.zero_grad(set_to_none=True)
        logits = model(x)["logits"]
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(model.bridge_params(), 1.0))
        opt.step()
        if first_loss is None:
            first_loss = float(loss.detach())
        if step <= 2 or step % 100 == 0 or step == steps:
            row = {"tag": tag, "step": step, "batch": 2800 + step,
                   "lm_loss": float(loss.detach()), "grad_norm": gnorm,
                   "elapsed_s": time.time() - train_t0, "rss_gib": guard.peak}
            log_fh.write(json.dumps(row) + "\n")
            log_fh.flush()
            print(f"[{tag}] {step}/{steps} lm {row['lm_loss']:.4f} g {gnorm:.3f} "
                  f"{row['elapsed_s']:.1f}s rss {guard.peak:.3f}", flush=True)
    train_seconds = time.time() - train_t0

    eval_t0 = time.time()
    model.eval()
    with torch.no_grad():
        val_sub = evaluate_val_batched(model, data, 128, max_windows=256, batch_size=8)
        rows_clean_large = list(__import__("csv").DictReader(
            (sprint_root / "work" / "clean" / "test_large_v3_clean.csv").open(encoding="utf-8")))
        rows_clean_ext = list(__import__("csv").DictReader(
            (sprint_root / "work" / "clean" / "test_ext_v6_clean.csv").open(encoding="utf-8")))
        ev = {}
        for name, rows in (("clean_large", rows_clean_large), ("clean_ext", rows_clean_ext)):
            r = evaluate_phrases_batched(model, tok, rows, batch_size=16)
            ev[name] = {"bpc": r["test_bpc"], "tokens": r["test_tokens"], "phrases": r["test_phrases"]}
    metrics = {
        "arm": variant, "seed": seed, "variant": variant, "hidden": hidden,
        "protocol": {
            "base": f"base_s{seed}.pt (2800 pas)", "phase": "frozen bridge only",
            "start_batch": 2800, "steps": steps, "lr_bridge": lr,
            "weight_decay": 0.01, "clip": 1.0, "batch_size": 8, "seq_len": 128,
            "threads": 1, "control": "sprint-ponts/agents/sprint-ponts/mesures/arm_base384_s*.json",
            "criterion": "banc propre externe (232 phrases, 10 818 jetons)",
            "note": "mêmes socles, mêmes lots 2801.., mêmes pas, même lr ; " + {
                "attn": "seul ajout : CausalAttnBridge 2 têtes RoPE après le DenseBridgeMLP",
                "loopmem": "seul ajout : 2e passe du DeltaNet gelé, porte vectorielle 48",
                "base384": "contrôle : DenseBridgeMLP 384 seul (aucun ajout)",
                "wide": "contrôle de capacité : DenseBridgeMLP élargi (hidden=964, 93 700 p) à la place du pont dense 384",
            }[variant],
        },
        "params": model.param_counts(),
        "first_step_loss": first_loss,
        "train_seconds": train_seconds,
        "val_sub256_bpc": val_sub["val_bpc"],
        "eval": ev,
        "gates": model.gates_info(),
        "eval_seconds": time.time() - eval_t0,
        "totals": {"seconds": time.time() - t0, "peak_rss_gib": max(guard.stop(), peak_rss_gib())},
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(out_dir / f"proto_attn_{variant}_s{seed}.json", metrics)
    torch.save({"model": model.state_dict(), "seed": seed, "variant": variant},
               work_dir / f"{tag}.pt")
    log_fh.close()
    print(f"[{tag}] FINAL val_sub256 {metrics['val_sub256_bpc']:.6f} "
          f"clean_large {ev['clean_large']['bpc']:.6f} clean_ext {ev['clean_ext']['bpc']:.6f} "
          f"train {train_seconds:.1f}s total {metrics['totals']['seconds']:.1f}s "
          f"rss {metrics['totals']['peak_rss_gib']:.3f} params {metrics['params']}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="attn", choices=["attn", "base384", "loopmem", "wide"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--hidden", type=int, default=384)
    ap.add_argument("--sprint-root", default=None)
    ap.add_argument("--out-dir", default=str(AGENT_DIR / "mesures"))
    ap.add_argument("--work-dir", default=str(AGENT_DIR / "work"))
    args = ap.parse_args()
    sprint_root = resolve_sprint_root(args.sprint_root)
    if not (sprint_root / "src" / "common.py").exists():
        raise SystemExit(f"sprint-ponts introuvable: {sprint_root} (passer --sprint-root)")
    return run_one(args.variant, args.seed, args.steps, args.lr, args.hidden,
                   sprint_root, Path(args.out_dir), Path(args.work_dir))


if __name__ == "__main__":
    raise SystemExit(main())
