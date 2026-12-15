"""E23 — multi-token objective with a learned sentence boundary.

Multi: four future tokens from one state, shared output head, four offset codes.
Next: the matched control; same model and same 240 extra parameters, but only
the first horizon receives a loss.  Boundary targets are masked in both arms.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import resource
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from experiments.e11_ablation import load_inputs, make_cfg, test_metrics
from pulse.e23_objectif import E23PULSE, head_parameters
from pulse.langue import build_model

ROOT = Path("data/corpus2")
RUNS = Path("results/e23_runs")
SHA = "1153f2ff98ed8f64e2b2c0ebefd2359f1995375073cc822156272049315b5c30"


def boundary_batch(data, bounds, batch_size, seq_len, step, seed, horizons=4):
    values, lens = data.train_ids, data.train_lens
    need = seq_len + horizons
    n = int(values.numel())
    gen = torch.Generator().manual_seed((seed * 1_000_003 + step) % (2**63 - 1))
    starts = torch.randint(0, n - need, (batch_size,), generator=gen)
    rows = [values[o:o + need] for o in starts.tolist()]
    brows = [bounds[o:o + need] for o in starts.tolist()]
    stacked = torch.stack(rows)
    bstack = torch.stack(brows)
    x = stacked[:, :seq_len].contiguous()
    bmask = bstack[:, :seq_len].contiguous()
    targets, valid = [], []
    for k in range(1, horizons + 1):
        targets.append(stacked[:, k:k + seq_len].contiguous())
        cross = torch.zeros_like(bstack[:, :seq_len], dtype=torch.bool)
        for j in range(1, k + 1):
            cross |= bstack[:, j:j + seq_len]
        valid.append(~cross)
    return x, bmask, targets, valid


@torch.no_grad()
def boundary_bpc(model, ids, lens, bounds, seq_len=128, batch_rows=32) -> float:
    model.eval()
    n = int(ids.numel())
    total_nll = 0.0
    total_chars = 0
    starts = list(range(0, n - 1, seq_len))
    for at in range(0, len(starts), batch_rows):
        block = starts[at:at + batch_rows]
        xs, ys, yls, vs, bs = [], [], [], [], []
        for start in block:
            stop = min(n, start + seq_len + 1)
            chunk = ids[start:stop]
            b = bounds[start:stop]
            pad = seq_len - (len(chunk) - 1)
            xs.append(F.pad(chunk[:-1], (0, pad), value=0))
            ys.append(F.pad(chunk[1:], (0, pad), value=0))
            yls.append(F.pad(lens[start + 1:stop], (0, pad), value=0))
            vs.append(F.pad((~b[1:]), (0, pad), value=False))
            bs.append(F.pad(b[:-1], (0, pad), value=False))
        x = torch.stack(xs)
        y = torch.stack(ys)
        yl = torch.stack(yls)
        valid = torch.stack(vs)
        bmask = torch.stack(bs)
        logits = model(x, boundary=bmask)['logits']
        nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                              y.reshape(-1), reduction='none').view_as(y)
        total_nll += float(nll[valid].sum())
        total_chars += int(yl[valid].sum())
    model.train()
    return total_nll / (total_chars * torch.log(torch.tensor(2.0)).item())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--objective", choices=["multi", "next"], required=True)
    parser.add_argument("--steps", type=int, default=2800)
    parser.add_argument("--minutes", type=float, default=20.0)
    args = parser.parse_args()
    if hashlib.sha256((ROOT / "e10_test_phrases.csv").read_bytes()).hexdigest() != SHA:
        raise SystemExit("frozen test changed")

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    tok, data = load_inputs("bpe1024")
    saved_bounds = torch.load(ROOT / "e23_boundaries.pt", weights_only=False)
    if saved_bounds["train"].numel() != data.train_ids.numel():
        raise RuntimeError("train boundary length mismatch")
    cfg = make_cfg("bpe1024", "adamw", args.seed, args.minutes,
                   d_model=48, adapter_hidden=4842)
    cfg.max_steps = args.steps
    cfg.max_seconds = args.minutes * 60.0
    base = build_model(cfg)
    model = E23PULSE(base, horizons=4)
    params = int(model.num_parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                                  weight_decay=cfg.weight_decay)
    run_dir = RUNS / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    step = 0
    started = time.time()
    last_val = float("nan")
    last_train = float("nan")
    stop_reason = "steps"
    pending = []
    model.train()
    with (run_dir / "steps.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["step", "train_loss", "val_bpc",
                                                "elapsed_s", "grad_norm"])
        writer.writeheader()
        while step < cfg.max_steps and time.time() - started < cfg.max_seconds:
            step += 1
            x, bmask, targets, valid = boundary_batch(
                data, saved_bounds["train"], cfg.batch_size, cfg.seq_len,
                step, args.seed, horizons=4)
            optimizer.zero_grad(set_to_none=True)
            logits4 = model(x, boundary=bmask)["logits4"]
            if args.objective == "multi":
                losses = []
                for k in range(4):
                    losses.append(F.cross_entropy(
                        logits4[k][valid[k]], targets[k][valid[k]]))
                loss = sum(losses)
            else:
                loss = F.cross_entropy(logits4[0][valid[0]], targets[0][valid[0]])
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(
                model.parameters(), 4.0 if args.objective == "multi" else 1.0))
            optimizer.step()
            pending.append(float(loss.detach()))
            if step % 500 == 0:
                last_train = sum(pending) / len(pending)
                writer.writerow({"step": step, "train_loss": last_train,
                                 "val_bpc": "",
                                 "elapsed_s": round(time.time() - started, 1),
                                 "grad_norm": grad_norm})
                fh.flush()
                pending.clear()
                print(f"step {step:>4} | train {last_train:.4f} | "
                      f"{time.time()-started:.1f}s", flush=True)
    elapsed = time.time() - started
    if pending:
        last_train = sum(pending) / len(pending)
    final_val = boundary_bpc(model, data.val_ids, data.val_lens,
                             saved_bounds["val"], cfg.seq_len)
    last_val = final_val
    test, _ = test_metrics(model, tok, args.minutes, args.seed)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    row = {
        "run": args.run, "seed": args.seed, "objective": args.objective,
        "params": params, "head_params": head_parameters(48, 4),
        "boundary_params": 48, "step": step, "planned_steps": args.steps,
        "stop_reason": stop_reason, "elapsed_s": round(elapsed, 1),
        "seconds_per_step": round(elapsed / max(1, step), 6),
        "max_rss_mb": round(rss, 1), "val_bpc_within": round(final_val, 6),
        "test_bpc": round(test["bpc"], 6), "train_loss": round(last_train, 6),
        "last_eval_bpc": round(last_val, 6),
        "boundary_train": saved_bounds["train_count"],
        "boundary_val": saved_bounds["val_count"],
    }
    torch.save({"model": model.state_dict(), "cfg": cfg.to_dict(),
                "arch": {"kind": "e23", "horizons": 4,
                         "objective": args.objective},
                "step": step, "row": row}, run_dir / "checkpoint.pt")
    (run_dir / "summary.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
    print(json.dumps(row, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
