"""Entraîne la couche pulse-essaim sur un socle gelé, pour une graine donnée."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .data import build_splits
from .eval_utils import evaluate_split
from .model import BaseLM
from .pulse_lm import PulseLM
from .swarm import (
    build_swarm_tables,
    calibrate_counters,
    collect_signals,
    create_dense_bank,
    make_neuron_records,
    make_projection,
)
from .train_base import lm_config_from, load_config, set_seed


def train_pulse(seed: int, config_path: str = "config.json") -> dict:
    cfg = load_config(config_path)
    sw = cfg["swarm"]
    pulse = cfg["pulse"]
    tr = cfg["train"]
    lm = cfg["language"]
    torch.set_num_threads(cfg["bench"]["threads"])
    set_seed(seed)
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)

    splits, chars, _ = build_splits(
        Path(cfg["data"]["corpus_path"]),
        Path(cfg["data"]["tokenizer_path"]),
        cfg["data"]["vocab_size"],
        cfg["data"]["val_frac"],
        cfg["data"]["test_frac"],
    )
    train_ids = np.asarray(splits["train"], dtype=np.int64)
    val_ids = torch.tensor(splits["val"], dtype=torch.long)
    test_ids = torch.tensor(splits["test"], dtype=torch.long)
    T = lm["seq_len"]

    # Graine du banc pulse : mêmes graines 0,1,2 que le socle.
    base = BaseLM(lm_config_from(cfg))
    ckpt = torch.load(out_dir / f"base_seed{seed}.pt", map_location="cpu", weights_only=False)
    base.load_state_dict(ckpt["state_dict"])
    base.eval()
    for p in base.parameters():
        p.requires_grad_(False)

    print(f"[pulse seed={seed}] construction du réseau compact (capacité {sw['compact_capacity_neurons']})", flush=True)
    t_build = time.time()
    records = make_neuron_records(
        n=sw["compact_capacity_neurons"],
        seed=seed,
        width=sw["layer_width"],
        active_layers=sw["active_layers"],
        hidden_dim=lm["dim"],
    )
    dense = create_dense_bank(
        active_n=sw["active_layers"] * sw["layer_width"],
        dim=sw["dense_dim"],
        seed=seed,
    )
    tables = build_swarm_tables(records, cfg, seed=seed)
    n_count = np.zeros(sw["active_layers"] * sw["layer_width"], dtype=np.uint16)
    s_count = np.zeros_like(n_count)
    proj = make_projection(lm["dim"], 16, seed=seed)
    print(f"[pulse seed={seed}] réseau prêt en {time.time()-t_build:.1f}s", flush=True)

    # Calibration des compteurs (n, s) sur de vrais états cachés du train.
    t_cal = time.time()
    hs, targets = collect_signals(
        base,
        train_ids,
        pulse["inject_layers"],
        cfg,
        n_batches=pulse["calibration_batches"],
        seed=seed,
    )
    n_count, s_count, cal_meta = calibrate_counters(
        hs,
        targets,
        proj,
        tables,
        active_n=len(n_count),
        seed=seed,
        exploration=pulse["exploration"],
    )
    cal_meta["elapsed_s"] = time.time() - t_cal
    print(f"[pulse seed={seed}] compteurs calibrés: {cal_meta}", flush=True)

    model = PulseLM(base, cfg, tables, dense=dense, counters_n=n_count, counters_s=s_count, seed=seed)
    base_params = base.num_params()
    extra_params = model.extra_param_count()
    model.train()
    model.base.eval()
    # Seuls gate et out_mix sont entraînés ; le socle reste gelé.
    for p in model.base.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(
        [
            {"params": [model.gate], "lr": pulse["lr"]},
            {"params": [model.out_mix], "lr": pulse["out_mix_lr"]},
        ],
        weight_decay=pulse["weight_decay"],
    )
    steps = pulse["steps"]
    B = pulse["batch_size"]
    base_val = evaluate_split(lambda z: model(z, use_layer=False), val_ids, chars["val"], T)
    print(
        f"[pulse seed={seed}] avant entraînement couche: val_bpc={base_val['bpc']:.4f} "
        f"gate={model.gate.detach().numpy().tolist()} extra_params={extra_params}",
        flush=True,
    )
    t0 = time.time()
    hist = []
    for step in range(1, steps + 1):
        starts = torch.randint(0, len(train_ids) - T - 1, (B,))
        x = torch.stack([torch.from_numpy(train_ids[i : i + T]) for i in starts])
        y = torch.stack([torch.from_numpy(train_ids[i + 1 : i + T + 1]) for i in starts])
        logits = model(x, use_layer=True)
        loss = F.cross_entropy(logits.reshape(-1, lm["vocab_size"]), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([model.gate, model.out_mix], pulse["grad_clip"])
        opt.step()
        if step % pulse["log_every"] == 0 or step == steps:
            model.eval()
            vr = evaluate_split(lambda z: model(z, use_layer=True), val_ids, chars["val"], T)
            model.train()
            row = {
                "step": step,
                "train_loss": float(loss.detach().item()),
                "val_bpc": vr["bpc"],
                "val_top1": vr["top1"],
                "gate": [float(v) for v in model.gate.detach().numpy()],
                "elapsed_s": time.time() - t0,
            }
            hist.append(row)
            print(
                f"[pulse seed={seed}] step={step} loss={row['train_loss']:.4f} "
                f"val_bpc={row['val_bpc']:.4f} gate={[round(g,4) for g in row['gate']]} "
                f"elapsed={row['elapsed_s']:.1f}s",
                flush=True,
            )

    model.eval()
    val_full = evaluate_split(lambda z: model(z, use_layer=True), val_ids, chars["val"], T, repeats=3, timer=True)
    test_full = evaluate_split(lambda z: model(z, use_layer=True), test_ids, chars["test"], T, repeats=3, timer=True)
    val_ref = evaluate_split(lambda z: model(z, use_layer=False), val_ids, chars["val"], T, repeats=3, timer=True)
    test_ref = evaluate_split(lambda z: model(z, use_layer=False), test_ids, chars["test"], T, repeats=3, timer=True)

    np.savez_compressed(
        out_dir / f"full_seed{seed}.npz",
        counters_n=n_count,
        counters_s=s_count,
        gate=model.gate.detach().numpy().astype(np.float64),
        out_mix=model.out_mix.detach().numpy().astype(np.float32),
        seed=np.array([seed], dtype=np.int64),
    )
    meta_out = {
        "seed": seed,
        "base_params": base_params,
        "pulse_extra_trainable_params": extra_params,
        "total_eval_params": base_params + extra_params,
        "calibration": cal_meta,
        "train_time_s": time.time() - t0,
        "history": hist,
        "val_reference": val_ref,
        "test_reference": test_ref,
        "val_pulse": val_full,
        "test_pulse": test_full,
        "gate_final": [float(v) for v in model.gate.detach().numpy()],
        "out_mix_identity_delta_final": [
            float((model.out_mix[i].detach() - torch.eye(model.dim)).norm().numpy())
            for i in range(model.n_inject)
        ],
    }
    (out_dir / f"full_seed{seed}_train.json").write_text(json.dumps(meta_out, indent=2))
    print(
        f"[pulse seed={seed}] terminé. ref val/test={val_ref['bpc']:.4f}/{test_ref['bpc']:.4f} "
        f"pulse val/test={val_full['bpc']:.4f}/{test_full['bpc']:.4f}",
        flush=True,
    )
    return meta_out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--config", type=str, default="config.json")
    args = ap.parse_args()
    train_pulse(args.seed, args.config)
