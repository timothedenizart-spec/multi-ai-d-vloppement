"""Évaluation d'une graine et d'une variante (base ou pulse) dans un processus isolé.

Le processus isolé permet de mesurer le pic RSS réel (ru_maxrss) sans pollution
par les autres variantes.
"""
from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np
import psutil
import torch

from .data import build_splits
from .eval_utils import evaluate_split
from .model import BaseLM
from .pulse_lm import PulseLM
from .swarm import (
    build_swarm_tables,
    create_dense_bank,
    evaluate_selection,
    make_neuron_records,
    make_projection,
    measure_router_latency,
)
from .train_base import lm_config_from, load_config


def rss_mb() -> float:
    return psutil.Process().memory_info().rss / 1024 / 1024


def peak_rss() -> dict:
    kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    bytes_ = kib * 1024
    return {
        "peak_rss_kib": int(kib),
        "peak_rss_mib": bytes_ / 1024**2,
        "peak_rss_gib": bytes_ / 1024**3,
        "peak_rss_gb": bytes_ / 1e9,
    }


@torch.inference_mode()
def collect_split_signals(model: BaseLM, ids: torch.Tensor, injection_layers, seq_len, dim, batch_size=64):
    starts = list(range(0, len(ids) - seq_len - 1, seq_len))
    hs = {l: [] for l in injection_layers}
    ys = []
    for k in range(0, len(starts), batch_size):
        bs = starts[k : k + batch_size]
        x = torch.stack([ids[i : i + seq_len] for i in bs])
        y = torch.stack([ids[i + 1 : i + seq_len + 1] for i in bs])
        _, hidden = model(x, return_hidden=True)
        for l in injection_layers:
            hs[l].append(hidden[l].reshape(-1, dim).cpu().numpy().astype(np.float32))
        ys.append(y.reshape(-1).cpu().numpy().astype(np.int64))
    return {l: np.concatenate(hs[l], axis=0) for l in injection_layers}, np.concatenate(ys, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--variant", choices=["base", "pulse"], required=True)
    ap.add_argument("--config", type=str, default="config.json")
    args = ap.parse_args()
    cfg = load_config(args.config)
    torch.set_num_threads(cfg["bench"]["threads"])
    seed = args.seed
    lm = cfg["language"]
    T = lm["seq_len"]
    out_dir = Path("outputs")
    splits, chars, _ = build_splits(
        Path(cfg["data"]["corpus_path"]),
        Path(cfg["data"]["tokenizer_path"]),
        cfg["data"]["vocab_size"],
        cfg["data"]["val_frac"],
        cfg["data"]["test_frac"],
    )
    val_ids = torch.tensor(splits["val"], dtype=torch.long)
    test_ids = torch.tensor(splits["test"], dtype=torch.long)
    base = BaseLM(lm_config_from(cfg))
    ckpt = torch.load(out_dir / f"base_seed{seed}.pt", map_location="cpu", weights_only=False)
    base.load_state_dict(ckpt["state_dict"])
    base.eval()
    for p in base.parameters():
        p.requires_grad_(False)
    repeats = cfg["bench"]["pass_repeats"]
    rss0 = rss_mb()
    t0 = time.time()

    if args.variant == "base":
        val_res = evaluate_split(lambda z: base(z), val_ids, chars["val"], T, repeats=repeats, timer=True)
        test_res = evaluate_split(lambda z: base(z), test_ids, chars["test"], T, repeats=repeats, timer=True)
        peak = peak_rss()
        result = {
            "seed": seed,
            "variant": "base",
            "params": base.num_params(),
            "val": val_res,
            "test": test_res,
            "selection": None,
            "router_latency": None,
            "memory": {
                "rss_before_build_mb": rss0,
                "rss_after_build_mb": rss_mb(),
                "dense_bank_bytes": 0,
                "records_bytes": 0,
                "counters_bytes": 0,
                "router_buffers_bytes": 0,
                **peak,
            },
            "elapsed_s": time.time() - t0,
        }
    else:
        sw = cfg["swarm"]
        print(f"[eval pulse seed={seed}] construction du réseau...", flush=True)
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
        data = np.load(out_dir / f"full_seed{seed}.npz")
        n_count = data["counters_n"].astype(np.uint16)
        s_count = data["counters_s"].astype(np.uint16)
        model = PulseLM(
            base, cfg, tables, dense=dense, counters_n=n_count, counters_s=s_count, seed=seed
        )
        with torch.no_grad():
            model.gate.copy_(torch.tensor(data["gate"], dtype=torch.float32))
            model.out_mix.copy_(torch.tensor(data["out_mix"], dtype=torch.float32))
        model.eval()
        print(
            f"[eval pulse seed={seed}] réseau prêt, RSS={rss_mb():.1f} Mo, "
            f"gate={[round(float(v),4) for v in model.gate.detach()]}",
            flush=True,
        )
        val_res = evaluate_split(lambda z: model(z, use_layer=True), val_ids, chars["val"], T, repeats=repeats, timer=True)
        test_res = evaluate_split(lambda z: model(z, use_layer=True), test_ids, chars["test"], T, repeats=repeats, timer=True)

        inj = tables.inject_layers
        hs_val, y_val = collect_split_signals(base, val_ids, inj, T, lm["dim"])
        hs_test, y_test = collect_split_signals(base, test_ids, inj, T, lm["dim"])
        sel_val = evaluate_selection(
            hs_val, y_val, make_projection(lm["dim"], 16, seed=seed), tables,
            n_count, s_count, cfg["swarm"]["proximity_fraction"],
        )
        sel_test = evaluate_selection(
            hs_test, y_test, make_projection(lm["dim"], 16, seed=seed), tables,
            n_count, s_count, cfg["swarm"]["proximity_fraction"],
        )
        lat_signals = cfg["bench"]["router_latency_signals"]
        h_lat = hs_test[inj[0]][:lat_signals]
        latency = measure_router_latency(
            h_lat, make_projection(lm["dim"], 16, seed=seed), tables, n_count, s_count,
            repeats=cfg["bench"]["router_latency_repeats"],
        )
        peak = peak_rss()
        router_buffers = sum(
            t.numel() * t.element_size()
            for t in [
                model.router_tables, model.router_proto, model.link_src,
                model.link_dst, model.link_w,
            ]
        )
        result = {
            "seed": seed,
            "variant": "pulse",
            "params": base.num_params() + model.extra_param_count(),
            "base_params": base.num_params(),
            "pulse_extra_params": model.extra_param_count(),
            "val": val_res,
            "test": test_res,
            "selection": {"val": sel_val, "test": sel_test},
            "router_latency": latency,
            "gate_final": [float(v) for v in model.gate.detach().numpy()],
            "memory": {
                "rss_before_build_mb": rss0,
                "rss_after_build_mb": rss_mb(),
                "dense_bank_bytes": int(dense.nbytes),
                "records_bytes": int(records.nbytes),
                "counters_bytes": int(n_count.nbytes + s_count.nbytes),
                "router_buffers_bytes": int(router_buffers),
                "router_total_bytes": int(n_count.nbytes + s_count.nbytes + router_buffers),
                **peak,
            },
            "elapsed_s": time.time() - t0,
        }

    out_path = out_dir / f"eval_{args.variant}_seed{seed}.json"
    out_path.write_text(json.dumps(result, indent=2))
    print(
        f"[eval {args.variant} seed={seed}] val_bpc={result['val']['bpc']:.4f} "
        f"test_bpc={result['test']['bpc']:.4f} top1_test={result['test']['top1']:.4f} "
        f"rss_gb={result['memory']['peak_rss_gb']:.2f} "
        f"time_pass={result['test']['pass_seconds_median']:.3f}s elapsed={result['elapsed_s']:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
