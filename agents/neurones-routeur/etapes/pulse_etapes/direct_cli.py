"""Lance le bras direct dans un processus separe et sauve le resultat."""
import argparse
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from pulse_etapes.common import save_json, sha256_bytes  # noqa: E402
from pulse_etapes.direct import run_direct_full  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(1)
    os.makedirs(a.out, exist_ok=True)
    r = run_direct_full(a.seed, verbose=False)
    task_preds = np.stack([r["task_preds"][k] for k in range(8)], 0)
    ret_preds = np.stack([r["retention_preds"][k] for k in range(8)], 0)
    pipe_preds = np.stack([r["pipeline_preds"][k] for k in range(8)], 0)
    np.savez(os.path.join(a.out, "predictions.npz"),
             task_preds=task_preds, retention_preds=ret_preds,
             pipeline_preds=pipe_preds)
    meta = {k: r[k] for k in ("seed", "h_final", "params", "wall_s", "steps",
                              "peak_rss_mb", "tags", "core", "learning",
                              "retention", "geo", "routing", "router_acc",
                              "weight_shas", "labels_sha")}
    meta["router_pred"] = r["router_pred"].tolist()
    meta["router_ytrue"] = r["router_ytrue"].tolist()
    meta["prediction_shas"] = {
        "task_preds": sha256_bytes(task_preds.tobytes()),
        "retention_preds": sha256_bytes(ret_preds.tobytes()),
        "pipeline_preds": sha256_bytes(pipe_preds.tobytes()),
    }
    save_json(os.path.join(a.out, "result.json"), meta)
    print(f"[direct] seed={a.seed} H={r['h_final']} wall={r['wall_s']:.2f}s "
          f"peak={r['peak_rss_mb']:.1f}MB", flush=True)


if __name__ == "__main__":
    main()
