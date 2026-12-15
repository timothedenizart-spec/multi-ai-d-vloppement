"""E18 — budget seul : baseline d48 BPE 1024 pendant 60 minutes.

Le modèle, l'objectif, les données et l'optimiseur ne changent pas.  Seul le
temps change.  Des checkpoints sont sauvés à 15, 30, 45 et 60 minutes ; les
mesures sont faites hors entraînement.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from experiments.e11_ablation import load_inputs, make_cfg
from pulse.langue import build_model, evaluate_tokens
from pulse.tokenizer import token_batch

ROOT = Path("data/corpus2")
RESULTS = Path("results")
RUNS = RESULTS / "e18_runs"
MILESTONES = (15, 30, 45, 60)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--minutes", type=float, default=60.0)
    parser.add_argument("--d-model", type=int, default=48)
    parser.add_argument("--adapter-hidden", type=int, default=4842)
    parser.add_argument("--run", required=True)
    parser.add_argument("--resume", default="")
    args = parser.parse_args()

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    cfg = make_cfg("bpe1024", "adamw", args.seed, args.minutes,
                   d_model=args.d_model, adapter_hidden=args.adapter_hidden)
    cfg.max_steps = 10**9
    cfg.max_seconds = args.minutes * 60.0
    tok, data = load_inputs("bpe1024")
    run_dir = RUNS / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    model = build_model(cfg)
    params = int(sum(p.numel() for p in model.parameters()))
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                                  weight_decay=cfg.weight_decay)
    step = 0
    tokens_seen = chars_seen = 0
    offset = 0.0
    last_train = float("nan")
    pending: list[float] = []
    milestone_index = 0
    milestone_rows: list[dict] = []
    log_path = run_dir / "steps.csv"
    if args.resume:
        payload = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(payload["model"])
        if "optimizer" in payload:
            optimizer.load_state_dict(payload["optimizer"])
        step = int(payload.get("step", 0))
        offset = float(payload.get("elapsed", 0.0))
        tokens_seen = int(payload.get("tokens_seen", 0))
        chars_seen = int(payload.get("chars_seen", 0))
        milestone_rows = list(payload.get("milestones", []))
        milestone_index = len(milestone_rows)
        if "torch_rng" in payload:
            torch.set_rng_state(payload["torch_rng"])
        print(f"resume: step {step}, {offset:.1f}s, {milestone_index} milestones",
              flush=True)
    started = time.time()
    last_saved = 0.0

    def used() -> float:
        return offset + (time.time() - started)

    def save(path: Path, elapsed: float) -> None:
        torch.save({
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "cfg": cfg.to_dict(), "step": step, "elapsed": elapsed,
            "tokens_seen": tokens_seen, "chars_seen": chars_seen,
            "params": params, "milestones": milestone_rows,
            "torch_rng": torch.get_rng_state(),
        }, path)

    def record_milestone(minutes: int, elapsed: float) -> None:
        nonlocal milestone_index
        metrics = evaluate_tokens(model, data, cfg, max_batches=10**9)
        path = run_dir / f"checkpoint_{minutes}.pt"
        save(path, elapsed)
        row = {"minutes": minutes, "step": step, "elapsed_s": round(elapsed, 1),
               "tokens_seen": tokens_seen, "chars_seen": chars_seen,
               "val_bpc": round(metrics["val_bpc"], 6),
               "params": params, "checkpoint": str(path)}
        milestone_rows.append(row)
        with (run_dir / "milestones.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(row))
            w.writeheader()
            w.writerows(milestone_rows)
        print(f"milestone {minutes} min | step {step} | bpc {metrics['val_bpc']:.6f} | "
              f"{elapsed:6.1f}s", flush=True)
        model.train()
        milestone_index += 1

    with log_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["step", "train_loss", "elapsed_s",
                                                "tokens_seen", "chars_seen"])
        writer.writeheader()
        model.train()
        while True:
            elapsed = used()
            if elapsed >= cfg.max_seconds:
                # Save the final state even if no step lands exactly on the
                # last milestone; the label follows --minutes, not a constant.
                record_milestone(int(round(args.minutes)), elapsed)
                break
            if milestone_index < len(MILESTONES):
                target = MILESTONES[milestone_index] * 60.0
                if elapsed >= target:
                    record_milestone(MILESTONES[milestone_index], elapsed)
                    if MILESTONES[milestone_index - 1] == 60:
                        break
                    continue
            step += 1
            x, y, yl = token_batch(data, cfg.batch_size, cfg.seq_len, step,
                                   seed=args.seed)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)["logits"]
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            tokens_seen += int(y.numel())
            chars_seen += int(yl.sum())
            pending.append(float(loss.detach()))
            if step % 500 == 0:
                last_train = sum(pending) / len(pending)
                writer.writerow({"step": step, "train_loss": round(last_train, 6),
                                 "elapsed_s": round(used(), 1),
                                 "tokens_seen": tokens_seen,
                                 "chars_seen": chars_seen})
                fh.flush()
                pending.clear()
                print(f"step {step:>6} | train {last_train:.3f} | "
                      f"{used():6.1f}s", flush=True)
            if used() - last_saved >= 300.0:
                save(run_dir / "checkpoint_latest.pt", used())
                last_saved = used()
    elapsed = used()
    summary = {"run": args.run, "seed": args.seed, "minutes": args.minutes,
               "step": step, "elapsed_s": round(elapsed, 1), "params": params,
               "tokens_seen": tokens_seen, "chars_seen": chars_seen,
               "stop_reason": "time", "milestones": milestone_rows,
               "tokenizer": "bpe1024", "optimizer": "adamw",
               "batch_size": cfg.batch_size, "seq_len": cfg.seq_len,
               "lr": cfg.lr, "weight_decay": cfg.weight_decay,
               "resumed_from": args.resume}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
