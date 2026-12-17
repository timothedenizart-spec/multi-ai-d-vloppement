"""Évalue le test externe v6 sur les checkpoints v5 (bras ctrl, b, d ; graines 0..4)."""
from __future__ import annotations

import argparse
import time

import torch

from common import (
    ROOT, MemoryGuard, evaluate_phrases_batched, load_inputs, load_test_ext_rows, make_cfg,
    peak_rss_gib, save_json,
)
from pulse.langue import build_model
from v6_model import PulseV6


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="ctrl,b,d")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(1)
    tok, data = load_inputs()
    rows_ext = load_test_ext_rows()
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    for arm in arms:
        for seed in seeds:
            out_path = ROOT / "mesures" / f"testext_v5_{arm}_s{seed}.json"
            if args.skip_existing and out_path.exists():
                print(f"[eval_ext_v5] skip {arm} s{seed}", flush=True)
                continue
            guard = MemoryGuard(f"extv5_{arm}_s{seed}").start()
            t0 = time.time()
            payload = torch.load(ROOT / "work" / "base" / f"base_s{seed}.pt",
                                 map_location="cpu", weights_only=False)
            cfg = make_cfg(seed, max_steps=2800)
            base = build_model(cfg)
            base.load_state_dict(payload["model"], strict=True)
            base.eval()
            model = PulseV6(base, seed=seed, variant=arm)
            ck = torch.load(ROOT / "work" / "full" / f"v5_{arm}_s{seed}.pt",
                            map_location="cpu", weights_only=False)
            model.load_state_dict(ck["model"], strict=True)
            model.eval()
            te = evaluate_phrases_batched(model, tok, rows_ext, batch_size=16)
            out = {
                "arm": arm, "seed": seed, "source": f"v5_{arm}_s{seed}.pt",
                "test_bpc_ext": te["test_bpc"], "test_ext_tokens": te["test_tokens"],
                "test_ext_phrases": te["test_phrases"], "test_ext_chars": te["test_chars"],
                "seconds": time.time() - t0, "peak_rss_gib": guard.stop(),
                "peak_rss_gib_proc": peak_rss_gib(),
            }
            save_json(out_path, out)
            print(f"[eval_ext_v5] {arm} s{seed} ext {te['test_bpc']:.6f} "
                  f"({te['test_tokens']} tok) {out['seconds']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
