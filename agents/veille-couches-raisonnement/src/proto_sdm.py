"""Prototype de mesure — mémoire éparse à clés-produit + règle delta (SDM jouet CPU).

Réimplémentation PyTorch CPU simple (l'implémentation officielle SDM est CUDA/Triton/Linux) :
  - 4 têtes, d_head = 12, 256 cases par tête (clés-produit 16 x 16 de dimension 6),
    top_k = 2 cases lues et écrites par jeton ; état M (B, 4, 256, 12) = 12 288 valeurs
    par séquence (0,05 Mo fp32), réinitialisé à chaque séquence ;
  - lecture r = somme pondérée des k cases ; écriture delta gatee :
        M[i] <- alpha * M[i] + beta * (v - M[i])   sur les k cases sélectionnées ;
  - greffe résiduelle après `memory` (porte 48 init 0.1), le pont DenseBridgeMLP 384
    reste entraîné à côté (init identique au contrôle pour la même graine).

Protocole apparié : 500 pas, même socle gelé, mêmes lots 2801..3300, même lr 3e-3.
Contrôle dédié : `proto_attn.py --variant base384 --steps 500` (mêmes 500 pas, même init MLP).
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


class ProductKeySparseDelta(nn.Module):
    """SDM jouet : clés-produit (n_keys x n_keys cases), top_k, delta gatee, taille 48."""

    def __init__(self, d_model: int = 48, n_heads: int = 4, n_keys: int = 16, top_k: int = 2):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        d_head = d_model // n_heads
        if d_head % 2 != 0:
            raise ValueError("d_head must be even")
        self.d_model, self.n_heads, self.d_head = d_model, n_heads, d_head
        self.n_keys, self.n_slots, self.top_k = n_keys, n_keys * n_keys, top_k
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.alpha = nn.Linear(d_model, n_heads)   # décroissance par tête
        self.beta = nn.Linear(d_model, n_heads)    # taux d'écriture par tête
        self.keys1 = nn.Parameter(torch.randn(n_heads, n_keys, d_head // 2) * 0.5)
        self.keys2 = nn.Parameter(torch.randn(n_heads, n_keys, d_head // 2) * 0.5)
        self.out = nn.Linear(d_model, d_model)
        with torch.no_grad():
            self.out.weight.mul_(0.5)
            self.out.bias.zero_()
            self.alpha.bias.fill_(2.0)     # sigmoid(2.0) = 0.88 : oubli lent
            self.beta.bias.fill_(-2.0)     # sigmoid(-2.0) = 0.12 : écriture modérée
        self.gate = nn.Parameter(torch.full((d_model,), 0.1))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        b, length, d = h.shape
        H, K, dk, k = self.n_heads, self.n_keys, self.d_head, self.top_k
        q = self.q_proj(h).view(b, length, H, dk)
        v = self.v_proj(h).view(b, length, H, dk)
        a = torch.sigmoid(self.alpha(h))   # (b, L, H)
        bt = torch.sigmoid(self.beta(h))   # (b, L, H)
        half = dk // 2
        q1, q2 = q[..., :half], q[..., half:]
        s1 = torch.einsum("blhd,hkd->blhk", q1, self.keys1)   # (b, L, H, K)
        s2 = torch.einsum("blhd,hkd->blhk", q2, self.keys2)
        scores = (s1.unsqueeze(-1) + s2.unsqueeze(-2)).reshape(b, length, H, K * K)
        topv, topi = scores.topk(k, dim=-1)                   # (b, L, H, k)
        w = F.softmax(topv, dim=-1)
        M = h.new_zeros(b, H, K * K, dk)                      # état par séquence
        reads = []
        for t in range(length):
            idx = topi[:, t].unsqueeze(-1).expand(b, H, k, dk)   # (b, H, k, dk)
            msel = M.gather(2, idx)                              # (b, H, k, dk)
            wt = w[:, t].unsqueeze(-1)                           # (b, H, k, 1)
            reads.append((wt * msel).sum(dim=2))                 # (b, H, dk)
            vt = v[:, t].unsqueeze(2)                            # (b, H, 1, dk)
            at = a[:, t].view(b, H, 1, 1)
            btt = bt[:, t].view(b, H, 1, 1)
            new = at * msel + btt * (vt - msel)                  # delta gatee sur k cases
            M = M.scatter(2, idx, new)                           # hors-place (autograd)
        r = torch.stack(reads, dim=1).reshape(b, length, d)
        return self.gate * self.out(r)

    def state_values(self) -> int:
        return self.n_heads * self.n_slots * self.d_head


class PulseSDM(nn.Module):
    """Socle gelé + pont dense 384 + SDM résiduelle après `memory`."""

    def __init__(self, base: nn.Module, hidden: int = 384, seed: int = 0):
        super().__init__()
        from sprint_model import DenseBridgeMLP

        self.base = base
        self.d_model = base.d_model
        # MLP construit en premier : même init que le contrôle pour la même graine
        self.mlp = DenseBridgeMLP(self.d_model, hidden=hidden, variant="base384")
        torch.manual_seed(int(seed) * 7919 + 17)
        self.sdm = ProductKeySparseDelta(self.d_model)

    def bridge_params(self) -> list[nn.Parameter]:
        return list(self.mlp.parameters()) + list(self.sdm.parameters())

    def forward(self, x: torch.Tensor) -> dict:
        h = self.base.emb(x)
        h = h + self.base.memory(h)
        h = h + self.sdm(h)
        h = h + self.mlp(h)
        ctm = self.base.ctm(h)
        h = h + ctm["latents"][:, -1]
        h = self.base.refine(h, detach_between_steps=True)["out"]
        for k, (branch, gate) in enumerate(zip(self.base.branches, self.base.gates)):
            h = h + gate * branch(self.base.ortho.project_out(h, n_locked=k))
        if self.base.adapter is not None:
            h = h + self.base.adapter(h)
        logits = self.base.head(self.base.norm(h)) + self.base.aux_scale * ctm["logits"].mean(dim=1)
        return {"logits": logits}

    def param_counts(self) -> dict:
        base_n = int(sum(p.numel() for p in self.base.parameters()))
        mlp_n = int(sum(p.numel() for p in self.mlp.parameters()))
        sdm_n = int(sum(p.numel() for p in self.sdm.parameters()))
        return {"base": base_n, "mlp": mlp_n, "sdm": sdm_n,
                "total": base_n + mlp_n + sdm_n}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--lr", type=float, default=3e-3)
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
    seed, steps = args.seed, args.steps
    tag = f"proto_sdm_s{seed}"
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
    model = PulseSDM(base, hidden=args.hidden, seed=seed)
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
        "arm": "sdm", "seed": seed, "hidden": args.hidden,
        "sdm_config": {"n_heads": model.sdm.n_heads, "d_head": model.sdm.d_head,
                       "n_keys": model.sdm.n_keys, "n_slots": model.sdm.n_slots,
                       "top_k": model.sdm.top_k, "state_values": model.sdm.state_values(),
                       "state_bytes_fp32": model.sdm.state_values() * 4},
        "protocol": {
            "base": f"base_s{seed}.pt (2800 pas)", "phase": "frozen bridge only",
            "start_batch": 2800, "steps": steps, "lr_bridge": args.lr,
            "weight_decay": 0.01, "clip": 1.0, "batch_size": 8, "seq_len": 128, "threads": 1,
            "control": f"proto_attn_base384_s{seed}.json (mêmes 500 pas, même init MLP) "
                       "et arm_base384_s*.json (400 pas) à titre indicatif",
            "criterion": "banc propre externe (232 phrases, 10 818 jetons)",
            "note": "mêmes socles, mêmes lots 2801..3300, mêmes pas, même lr ; "
                    "ajout d'une SDM jouet (4 têtes, 256 cases/tête, k=2, delta gatee) après memory",
        },
        "params": model.param_counts(),
        "first_step_loss": first_loss,
        "train_seconds": train_seconds,
        "val_sub256_bpc": val_sub["val_bpc"],
        "eval": ev,
        "gates": {"mlp_gate_abs_mean": float(model.mlp.gate.detach().abs().mean()),
                  "sdm_gate_abs_mean": float(model.sdm.gate.detach().abs().mean())},
        "last_step": last,
        "eval_seconds": time.time() - eval_t0,
        "totals": {"seconds": time.time() - t0, "peak_rss_gib": max(guard.stop(), peak_rss_gib())},
    }
    out_dir = AGENT_DIR / "mesures"
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(out_dir / f"proto_sdm_s{seed}.json", metrics)
    torch.save({"model": model.state_dict(), "seed": seed}, AGENT_DIR / "work" / f"{tag}.pt")
    log_fh.close()
    print(f"[{tag}] FINAL val_sub256 {metrics['val_sub256_bpc']:.6f} "
          f"clean_large {ev['clean_large']['bpc']:.6f} clean_ext {ev['clean_ext']['bpc']:.6f} "
          f"train {train_seconds:.1f}s total {metrics['totals']['seconds']:.1f}s "
          f"params {metrics['params']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
