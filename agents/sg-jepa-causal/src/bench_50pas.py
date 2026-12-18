"""Mesure 50 pas reels (socle s0, lot 8x128, 1 thread) : ctrl, d_mlp384, sgjepa_gru.

Chaque configuration tourne dans un processus fils isole (pic RSS propre par config).
L'accelerateur bit-exact (drapeau, desactive par defaut) est verifie sur 10 pas avant usage.
Sortie finale : mesures/bench_50pas.json.
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from common import (
    ROOT, MemoryGuard, load_base_model, load_corpus, load_inputs, load_tokenizer,
    make_cfg, peak_rss_gib, save_json,
)
from pulse.tokenizer import token_batch
from sgjepa_data import BankCache, load_splits, word_index_batch
from sgjepa_loss import SIGReg
from sgjepa_model import PulseSGJEPA
from train_sgjepa import make_optimizer, state_hash, train_step


class DenseBridgeMLP(nn.Module):
    """Reference v7 : pont MLP dense 48->384->48 avec porte vectorielle 0,1."""

    def __init__(self, d_model: int = 48, hidden: int = 384):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.inp = nn.Linear(d_model, hidden)
        self.out = nn.Linear(hidden, d_model)
        with torch.no_grad():
            self.out.weight.mul_(0.5)
            self.out.bias.zero_()
        self.gate = nn.Parameter(torch.full((d_model,), 0.1))

    def forward(self, h):
        return self.gate * self.out(F.gelu(self.inp(self.norm(h))))


class DMLPModel(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.mlp = DenseBridgeMLP()

    def forward(self, x):
        h = self.base.emb(x)
        h = h + self.base.memory(h)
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


def _maybe_accel(base, accel):
    if accel:
        import accelerateur as acc
        acc.activer_modele(base)


def run_config_child(name: str, steps: int, accel: bool, out_path: Path):
    torch.set_num_threads(1)
    torch.manual_seed(0)
    tok, data = load_inputs()
    guard = MemoryGuard(f"bench_{name}_{'acc' if accel else 'ref'}").start()
    base, _ = load_base_model(0)
    if name == "ctrl":
        model = base
        _maybe_accel(base, accel)
        params = int(sum(p.numel() for p in model.parameters()))
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=0.01)

        def step_fn(step):
            x, y, _ = token_batch(data, 8, 128, 3600 + step, seed=0)
            opt.zero_grad(set_to_none=True)
            logits = model(x)["logits"]
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
            loss.backward()
            g = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
            opt.step()
            return float(loss.detach()), g
    elif name == "d_mlp384":
        model = DMLPModel(base)
        _maybe_accel(base, accel)
        params = int(sum(p.numel() for p in model.parameters()))
        opt = torch.optim.AdamW([
            {"params": list(base.parameters()), "lr": 1.5e-3},
            {"params": list(model.mlp.parameters()), "lr": 3e-3},
        ], weight_decay=0.01)

        def step_fn(step):
            x, y, _ = token_batch(data, 8, 128, 3600 + step, seed=0)
            opt.zero_grad(set_to_none=True)
            logits = model(x)["logits"]
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
            loss.backward()
            g = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
            opt.step()
            return float(loss.detach()), g
    elif name == "sgjepa_gru":
        model = PulseSGJEPA(base, seed=0, tok=tok)
        _maybe_accel(base, accel)
        params = model.param_groups_counts()
        opt = make_optimizer(model, "joint")
        splits = load_splits()
        cache = BankCache(tok)
        sig = SIGReg(256, 256, 17)

        def step_fn(step):
            r = train_step(model, opt, tok, data, cache, splits, sig, 0, 3600 + step,
                           "joint", step_index=step, bank_batch=16, n_anchors=4)
            return r["loss"], r["grad_norm"]
    else:
        raise ValueError(name)
    model.train()
    # 2 pas d'echauffement hors mesure
    for step in (1, 2):
        step_fn(step)
    times = []
    losses = []
    for step in range(3, 3 + steps):
        t0 = time.perf_counter()
        loss, g = step_fn(step)
        times.append(time.perf_counter() - t0)
        losses.append(loss)
    peak = guard.stop()
    res = {
        "config": name,
        "accel": bool(accel),
        "steps": steps,
        "params": params,
        "loss_first": losses[0],
        "loss_last": losses[-1],
        "finite": bool(all(abs(x) < 1e9 for x in losses)),
        "time_s_per_step": times,
        "median_s": statistics.median(times),
        "mean_s": statistics.mean(times),
        "min_s": min(times),
        "max_s": max(times),
        "p90_s": sorted(times)[int(0.9 * (len(times) - 1))],
        "total_s": sum(times),
        "peak_rss_gib": max(peak, peak_rss_gib()),
        "state_hash": state_hash(model),
        "threads": 1,
    }
    save_json(out_path, res)
    print(f"[bench {name} {'acc' if accel else 'ref'}] median {res['median_s']*1000:.1f} ms "
          f"total {res['total_s']:.1f}s rss {res['peak_rss_gib']:.3f} GiB", flush=True)
    return 0


def run_verify10_child(kind: str, out_path: Path):
    """Compare ref vs acc sur 10 pas reels : pertes identiques + hash modele identique."""
    torch.set_num_threads(1)
    tok, data = load_inputs()
    splits = load_splits()
    cache = BankCache(tok)
    sig = SIGReg(256, 256, 17)

    def build(accel):
        torch.manual_seed(0)
        base, _ = load_base_model(0)
        if kind == "ctrl":
            model = base
            opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=0.01)
        elif kind == "sgjepa_gru":
            model = PulseSGJEPA(base, seed=0, tok=tok)
            opt = make_optimizer(model, "joint")
        else:
            model = DMLPModel(base)
            opt = torch.optim.AdamW([
                {"params": list(base.parameters()), "lr": 1.5e-3},
                {"params": list(model.mlp.parameters()), "lr": 3e-3},
            ], weight_decay=0.01)
        if accel:
            _maybe_accel(base if kind != "ctrl" else model, True)
        return model, opt

    def do_steps(model, opt, accel):
        losses = []
        model.train()
        for step in range(1, 11):
            if kind == "ctrl":
                x, y, _ = token_batch(data, 8, 128, 3600 + step, seed=0)
                opt.zero_grad(set_to_none=True)
                logits = model(x)["logits"]
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                losses.append(float(loss.detach()))
            elif kind == "d_mlp384":
                x, y, _ = token_batch(data, 8, 128, 3600 + step, seed=0)
                opt.zero_grad(set_to_none=True)
                logits = model(x)["logits"]
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                losses.append(float(loss.detach()))
            else:
                r = train_step(model, opt, tok, data, cache, splits, sig, 0, 3600 + step,
                               "joint", step_index=step, bank_batch=16, n_anchors=4)
                losses.append(r["loss"])
        return losses, state_hash(model)

    m_ref, o_ref = build(False)
    l_ref, h_ref = do_steps(m_ref, o_ref, False)
    m_acc, o_acc = build(True)
    l_acc, h_acc = do_steps(m_acc, o_acc, True)
    res = {
        "kind": kind, "steps": 10,
        "pertes_egales": l_ref == l_acc,
        "hash_egaux": h_ref == h_acc,
        "hash_ref": h_ref, "hash_acc": h_acc,
        "losses_ref": l_ref, "losses_acc": l_acc,
        "max_diff_loss": max(abs(a - b) for a, b in zip(l_ref, l_acc)),
        "bit_exact": l_ref == l_acc and h_ref == h_acc,
    }
    save_json(out_path, res)
    print(f"[verify10 {kind}] bit_exact={res['bit_exact']} max_diff={res['max_diff_loss']}",
          flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="")
    ap.add_argument("--accel", action="store_true")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--out-child", default="")
    ap.add_argument("--verify10", default="")
    args = ap.parse_args()
    if args.config:
        return run_config_child(args.config, args.steps, args.accel, Path(args.out_child))
    if args.verify10:
        return run_verify10_child(args.verify10, Path(args.out_child))

    tmp = ROOT / "work" / "bench_tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    # 1) verifier l'identite bit a bit de l'accelerateur sur 10 pas reels
    verif = {}
    for kind in ("ctrl", "d_mlp384", "sgjepa_gru"):
        out = tmp / f"verify10_{kind}.json"
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--verify10", kind,
                        "--out-child", str(out)], check=True)
        verif[kind] = json.loads(out.read_text(encoding="utf-8"))
    if not all(v["bit_exact"] for v in verif.values()):
        print("[bench] accelerateur non bit-exact : mesure sans accelerateur seulement",
              flush=True)
        allow_accel = False
    else:
        allow_accel = True

    configs = [("ctrl", False), ("d_mlp384", False), ("sgjepa_gru", False)]
    if allow_accel:
        configs += [("ctrl", True), ("d_mlp384", True), ("sgjepa_gru", True)]
    results = {}
    for name, accel in configs:
        key = f"{name}_{'acc' if accel else 'ref'}"
        out = tmp / f"{key}.json"
        cmd = [sys.executable, str(Path(__file__).resolve()), "--config", name,
               "--steps", str(args.steps), "--out-child", str(out)]
        if accel:
            cmd.append("--accel")
        subprocess.run(cmd, check=True)
        results[key] = json.loads(out.read_text(encoding="utf-8"))

    def ratio(a, b):
        if a in results and b in results and results[a]["median_s"] > 0:
            return results[a]["median_s"] / results[b]["median_s"]
        return None

    summary = {
        "protocole": "50 pas mesures apres 2 pas d'echauffement, socle base_s0, lot 8x128, "
                     "1 thread, lots 3601..3652 (seed 0), processus fils isole par config",
        "verification_accelerateur_10pas": verif,
        "accelerateur_utilise": allow_accel,
        "configs": results,
        "ratios": {
            "sgjepa_ref_sur_ctrl_ref": ratio("sgjepa_gru_ref", "ctrl_ref"),
            "sgjepa_acc_sur_ctrl_acc": ratio("sgjepa_gru_acc", "ctrl_acc"),
            "ctrl_acc_sur_ctrl_ref": ratio("ctrl_acc", "ctrl_ref"),
            "sgjepa_acc_sur_sgjepa_ref": ratio("sgjepa_gru_acc", "sgjepa_gru_ref"),
            "dmlp_ref_sur_ctrl_ref": ratio("d_mlp384_ref", "ctrl_ref"),
        },
        "hypothese": "surcout couche +15% a +30% par pas",
    }
    if summary["ratios"]["sgjepa_acc_sur_ctrl_acc"] is not None:
        surcout = (summary["ratios"]["sgjepa_acc_sur_ctrl_acc"] - 1.0) * 100.0
        summary["surcout_mesure_acc_pct"] = surcout
        summary["hypothese_confirmee"] = 15.0 <= surcout <= 30.0
    save_json(ROOT / "mesures" / "bench_50pas.json", summary)
    print(f"[bench] wrote {ROOT / 'mesures' / 'bench_50pas.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
