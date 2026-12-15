"""Reference monolithique : tout le calcul dans un seul processus, sans le moteur."""
import time

T_PROC = time.time()

import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import torch  # noqa: E402
import stages  # noqa: E402
from pulse import train as T  # noqa: E402
from pulse_essaim import ckpt  # noqa: E402
from pulse_essaim.measure import vmhwm_bytes  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=0.2)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--gen-blocks", type=int, default=2)
    ap.add_argument("--gen-new", type=int, default=16)
    ap.add_argument("--prompt-start", type=int, default=1000)
    ap.add_argument("--prompt-len", type=int, default=16)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--state-dir", default="")
    ap.add_argument("--result-json", required=True)
    a = ap.parse_args()

    args = {"arm": a.arm, "data_dir": a.data_dir, "seed": a.seed, "lr": a.lr,
            "threads": a.threads}
    d, suite, m, opt, rng = stages.make_initial(args)
    step = 0
    for n in stages.block_sizes(a.steps, a.blocks):
        res = stages._train_core(m, opt, rng, d["train"], step, n, a.steps,
                                 a.lr, a.batch, a.seq_len)
        step += n
        last_train = res
    ev_val = T.lm_eval(m, d, "val")
    ev_test = T.lm_eval(m, d, "test")
    prompt = d["test"][a.prompt_start:a.prompt_start + a.prompt_len]
    ids = [int(x) for x in prompt]
    gen_all = []
    t0 = time.time()
    for _ in range(a.gen_blocks):
        ids = stages._greedy_tokens(m, ids, a.gen_new)
        gen_all.extend(ids[-a.gen_new:])
    gen_s = time.time() - t0

    state = None
    if a.state_dir:
        os.makedirs(a.state_dir, exist_ok=True)
        state = os.path.join(a.state_dir, f"{a.arm}_normal.pt")
        ckpt.save_torch(state, stages._state_dict(m, opt, rng, step, args,
                                                  suite.v.total()))
    out = {
        "mode": "normal", "arm": a.arm, "steps": a.steps, "blocks": a.blocks,
        "params": m.n_params(), "vocab": suite.v.total(),
        "last_train": last_train,
        "eval_val": {"bpc": ev_val["bpc"], "top1": ev_val["top1"], "chars": ev_val["chars"]},
        "eval_test": {"bpc": ev_test["bpc"], "top1": ev_test["top1"], "chars": ev_test["chars"]},
        "gen_ids": gen_all, "gen_compute_s": gen_s,
        "peak_rss_bytes": vmhwm_bytes(),
        "wall_s": time.time() - T_PROC,
        "state_path": state,
    }
    os.makedirs(os.path.dirname(os.path.abspath(a.result_json)), exist_ok=True)
    with open(a.result_json, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: out[k] for k in ("arm", "params", "eval_val", "eval_test",
                                          "peak_rss_bytes", "wall_s")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
