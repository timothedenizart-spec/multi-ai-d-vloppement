"""Compare les sorties des etapes (engine) a l'entrainement normal (ref_train.py).

Usage : python verify_invariance.py --train-bin TOK.bin --runs-dir RUNS
Ecrit RUNS/invariance.json.
"""
import argparse
import json
import os

import numpy as np

import ref_train
from pulse_essaim import ckpt


def _staged(run_dir):
    met = json.load(open(os.path.join(run_dir, "ckpt", "export", "metrics.json")))
    probe = np.load(os.path.join(run_dir, "ckpt", "probe", "probe_logits.npy"))
    return met, probe


def _diff(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.max(np.abs(a - b))) if a.size else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-bin", required=True)
    ap.add_argument("--runs-dir", required=True)
    ap.add_argument("--steps", type=int, default=2)
    a = ap.parse_args()
    out = {}
    for tag, dtype, micro in (("fp32", "float32", 16), ("fp64", "float64", 16)):
        full_dir = os.path.join(a.runs_dir, f"inv_full_{tag}")
        acc_dir = os.path.join(a.runs_dir, f"inv_accum_{tag}")
        met_full, probe_full = _staged(full_dir)
        met_acc, probe_acc = _staged(acc_dir)
        ref_full = ref_train.ref_train(a.train_bin, steps=a.steps, effective_batch=64,
                                       micro_batch=64, dtype=dtype)
        ref_acc = ref_train.ref_train(a.train_bin, steps=a.steps, effective_batch=64,
                                      micro_batch=micro, dtype=dtype)
        d = {
            "staged_full_vs_ref_full": {
                "losses_max_abs_diff": _diff([x["loss"] for x in met_full["losses"]],
                                             ref_full["losses"]),
                "probe_max_abs_diff": _diff(probe_full, ref_full["probe"]),
                "model_sha_equal": met_full["model_sha256"] == ref_full["model_sha256"],
                "ema_sha_equal": met_full["ema_sha256"] == ref_full["ema_sha256"],
            },
            "staged_accum_vs_ref_accum": {
                "losses_max_abs_diff": _diff([x["loss"] for x in met_acc["losses"]],
                                             ref_acc["losses"]),
                "probe_max_abs_diff": _diff(probe_acc, ref_acc["probe"]),
                "model_sha_equal": met_acc["model_sha256"] == ref_acc["model_sha256"],
                "ema_sha_equal": met_acc["ema_sha256"] == ref_acc["ema_sha256"],
            },
            "staged_accum_vs_ref_full": {
                "losses_max_abs_diff": _diff([x["loss"] for x in met_acc["losses"]],
                                             ref_full["losses"]),
                "probe_max_abs_diff": _diff(probe_acc, ref_full["probe"]),
                "model_sha_equal": met_acc["model_sha256"] == ref_full["model_sha256"],
            },
            "ref_accum_vs_ref_full": {
                "losses": ref_acc["losses"],
                "full_losses": ref_full["losses"],
                "probe_max_abs_diff": _diff(ref_acc["probe"], ref_full["probe"]),
                "model_sha_equal": ref_acc["model_sha256"] == ref_full["model_sha256"],
            },
            "losses_staged_accum": [x["loss"] for x in met_acc["losses"]],
            "losses_ref_full": ref_full["losses"],
        }
        # critere demande : identique au bit pres ou <= 1e-12
        for key in ("staged_full_vs_ref_full", "staged_accum_vs_ref_accum"):
            v = d[key]
            v["identical_bit"] = bool(v["losses_max_abs_diff"] == 0.0 and
                                      v["probe_max_abs_diff"] == 0.0 and
                                      v["model_sha_equal"] and v["ema_sha_equal"])
            v["within_1e-12"] = bool(v["losses_max_abs_diff"] <= 1e-12 and
                                     v["probe_max_abs_diff"] <= 1e-12)
        v = d["staged_accum_vs_ref_full"]
        v["within_1e-12"] = bool(v["losses_max_abs_diff"] <= 1e-12 and
                                 v["probe_max_abs_diff"] <= 1e-12)
        out[tag] = d
    with open(os.path.join(a.runs_dir, "invariance.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "ref_accum_vs_ref_full"}
                      for k, v in out.items()}, indent=1))


if __name__ == "__main__":
    main()
