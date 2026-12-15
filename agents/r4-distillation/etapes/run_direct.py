#!/usr/bin/env python3
"""Direct (normal) execution of the same R4 pipeline in one process, as reference.

No engine, no checkpoints between blocks: same model code, same seeds, same
steps, same cache bytes. Writes outputs and a summary (wall, peak RSS).
"""
import argparse
import json
import os
import resource
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
import r4lib as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--rows", type=int, default=8192)
    ap.add_argument("--teacher-steps", type=int, default=12)
    ap.add_argument("--student-steps", type=int, default=120)
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    data_dir = os.path.abspath(a.data_dir)
    torch.set_num_threads(a.threads)
    vocab = R.load_vocab(os.path.join(data_dir, "vocab.json"))
    stoi = R.stoi_from(vocab)
    arr = R.load_ids(os.path.join(data_dir, "train.txt"), stoi)
    val = R.load_ids(os.path.join(data_dir, "val.txt"), stoi)
    V = len(vocab)
    t0 = time.time()

    # 1. teacher (direct, all steps in one process)
    tst = R.init_state(dict(R.TEACHER_CFG), vocab, seed=0, lr=8e-4,
                       total_steps=a.teacher_steps, threads=a.threads)
    t_met = R.train_block(tst, arr, None, n_steps=a.teacher_steps,
                          ctx=R.TEACHER_CFG["ctx"], batch=32)
    R.save_state(os.path.join(a.out_dir, "teacher_state.pt"), tst)

    # 2. teacher cache (direct, B=8 groups, same bytes as packet version)
    teacher = tst["model"].eval()
    arr_p = R.pad_train_ids(arr, R.STRIDE, stoi["\n"])
    n_groups = a.rows // (R.STRIDE * R.WIN_BATCH)
    raw_path = os.path.join(a.out_dir, "cache_direct.raw")
    with open(raw_path, "wb") as f:
        for g in range(n_groups):
            f.write(R.cache_group_bytes(teacher, arr_p, g, R.STRIDE, R.WIN_BATCH,
                                        vocab_size=V, rows=a.rows))
    cache_path = os.path.join(a.out_dir, "cache.npy")
    R.write_cache_from_chunks([raw_path], cache_path, a.rows, V)

    # 3. student distillation (cache loaded as float32, as in lab3)
    cache_full = np.load(cache_path).astype(np.float32)
    sst = R.init_state(dict(R.STUDENT_CFG), vocab, seed=0, lr=3e-3,
                       total_steps=a.student_steps, threads=a.threads)
    s_met = R.train_block(sst, arr, cache_full, n_steps=a.student_steps,
                          ctx=R.STUDENT_CFG["ctx"], batch=32, temp=1.0, lam=1.0)
    R.save_state(os.path.join(a.out_dir, "student_state.pt"), sst)

    # 4. evaluation (sequential addition, lab3.evaluate)
    bpc = R.evaluate_direct(sst["model"], val, R.STUDENT_CFG["ctx"])
    with open(os.path.join(a.out_dir, "eval.json"), "w", encoding="utf-8") as f:
        json.dump({"bpc": bpc, "method": "lab3.evaluate sequential float64"},
                  f, indent=1)

    # 5. export (direct concatenation of tensor bytes)
    exp = R.export_direct(sst["model"].state_dict(),
                          os.path.join(a.out_dir, "model.bin"),
                          os.path.join(a.out_dir, "index.json"))

    wall = time.time() - t0
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    summary = {
        "wall_s": wall,
        "peak_rss_bytes": peak,
        "teacher_train": t_met,
        "student_train": s_met,
        "bpc": bpc,
        "export": exp,
        "cache_sha256": R.sha256_file(cache_path),
        "cache_raw_sha256": R.sha256_file(raw_path),
        "model_sha256": exp["sha256"],
        "rows": a.rows,
        "teacher_steps": a.teacher_steps,
        "student_steps": a.student_steps,
        "threads": a.threads,
    }
    with open(os.path.join(a.out_dir, "direct_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({k: v for k, v in summary.items()
                      if k not in ("teacher_train", "student_train")}, indent=1))


if __name__ == "__main__":
    main()
