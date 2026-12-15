"""Entraîne le socle de langue pour une graine donnée."""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .data import build_splits
from .eval_utils import evaluate_split
from .model import BaseLM, LMConfig


def load_config(path: str = "config.json") -> dict:
    return json.loads(Path(path).read_text())


def lm_config_from(cfg: dict) -> LMConfig:
    l = cfg["language"]
    return LMConfig(
        vocab_size=l["vocab_size"],
        dim=l["dim"],
        seq_len=l["seq_len"],
        n_layers=l["n_layers"],
        n_heads=l["n_heads"],
        ff_dim=l["ff_dim"],
        dropout=l["dropout"],
    )


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def train_base(seed: int, config_path: str = "config.json") -> dict:
    cfg = load_config(config_path)
    tr = cfg["train"]
    torch.set_num_threads(tr["threads"])
    set_seed(seed)
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)

    splits, chars, meta = build_splits(
        Path(cfg["data"]["corpus_path"]),
        Path(cfg["data"]["tokenizer_path"]),
        cfg["data"]["vocab_size"],
        cfg["data"]["val_frac"],
        cfg["data"]["test_frac"],
    )
    (out_dir / "data_splits_meta.json").write_text(json.dumps(meta, indent=2))
    train_ids = torch.tensor(splits["train"], dtype=torch.long)
    val_ids = torch.tensor(splits["val"], dtype=torch.long)
    test_ids = torch.tensor(splits["test"], dtype=torch.long)

    model = BaseLM(lm_config_from(cfg))
    n_params = model.num_params()
    if n_params != cfg["language"]["expected_params"]:
        raise RuntimeError(f"paramètres {n_params} != {cfg['language']['expected_params']}")
    steps = tr["steps"]
    B = tr["batch_size"]
    T = cfg["language"]["seq_len"]
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=tr["lr"],
        weight_decay=tr["weight_decay"],
        betas=tuple(tr["betas"]),
    )
    warm = tr["warmup_steps"]
    min_ratio = tr["min_lr_ratio"]

    def lr_lambda(s):
        if s < warm:
            return (s + 1) / max(1, warm)
        progress = min(1.0, (s - warm) / max(1, steps - warm))
        return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    t0 = time.time()
    hist = []
    print(f"[base seed={seed}] params={n_params} steps={steps} batch={B} seq={T}", flush=True)
    model.train()
    for step in range(1, steps + 1):
        starts = torch.randint(0, len(train_ids) - T - 1, (B,))
        x = torch.stack([train_ids[i : i + T] for i in starts])
        y = torch.stack([train_ids[i + 1 : i + T + 1] for i in starts])
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, cfg["language"]["vocab_size"]), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), tr["grad_clip"])
        opt.step()
        sched.step()
        if step % tr["log_every"] == 0 or step == steps:
            model.eval()
            vb = evaluate_split(lambda z: model(z), val_ids, chars["val"], T)
            tb = evaluate_split(lambda z: model(z), test_ids, chars["test"], T)
            model.train()
            row = {
                "step": step,
                "train_loss": float(loss.detach().item()),
                "val_bpc": vb["bpc"],
                "val_top1": vb["top1"],
                "test_bpc": tb["bpc"],
                "test_top1": tb["top1"],
                "elapsed_s": time.time() - t0,
            }
            hist.append(row)
            print(
                f"[base seed={seed}] step={step} loss={row['train_loss']:.4f} "
                f"val_bpc={row['val_bpc']:.4f} val_top1={row['val_top1']:.4f} "
                f"test_bpc={row['test_bpc']:.4f} test_top1={row['test_top1']:.4f} "
                f"elapsed={row['elapsed_s']:.1f}s",
                flush=True,
            )

    ckpt = {
        "seed": seed,
        "state_dict": model.state_dict(),
        "architecture": cfg["language"],
    }
    torch.save(ckpt, out_dir / f"base_seed{seed}.pt")
    model.eval()
    val_res = evaluate_split(lambda z: model(z), val_ids, chars["val"], T, repeats=3, timer=True)
    test_res = evaluate_split(lambda z: model(z), test_ids, chars["test"], T, repeats=3, timer=True)
    meta_out = {
        "seed": seed,
        "params": n_params,
        "steps": steps,
        "train_time_s": time.time() - t0,
        "history": hist,
        "val": val_res,
        "test": test_res,
    }
    (out_dir / f"base_seed{seed}_train.json").write_text(json.dumps(meta_out, indent=2))
    print(f"[base seed={seed}] saved. val_bpc={val_res['bpc']:.4f} test_bpc={test_res['bpc']:.4f}", flush=True)
    return meta_out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--config", type=str, default="config.json")
    args = ap.parse_args()
    train_base(args.seed, args.config)
