"""Etape 5: modele fusionne complet contre socle nu, meme budget, 3 graines."""
import argparse, json
import numpy as np
import torch
from pulse import data, tasks, model as M, train as T, common as C, exp2, curriculum as CU

SEQ = ["B_rappel", "C_comptage"]


def run(seed, fused, steps_text=600, steps_task=1500, lr=0.2):
    torch.manual_seed(seed)
    d = data.build()
    suite = tasks.TaskSuite(d["vocab"], seed=seed)
    rng = np.random.default_rng(seed)
    m = M.Pulse(suite.v.total(), d=48, adapter=fused, mem=fused)
    opt = T.make_opt(m, lr)
    rep = T.Replay() if fused else None
    res = {"seed": seed, "arm": "fused" if fused else "base"}

    r = T.train_steps(m, opt, C.lm_step_fn(d, 24, 128, seed + 1), steps_text, lr)
    res["sec_per_step_text"] = r["sec_per_step"]
    res["bpc_val"] = T.lm_eval(m, d, "val")["bpc"]
    res["bpc_test"] = T.lm_eval(m, d, "test")["bpc"]
    res["top1_pos_val"] = T.position_top1(m, d, "val")
    res["top1_pos_test"] = T.position_top1(m, d, "test")
    if rep:
        rep.add_task(0, d["train"], rng)

    for gi, name in enumerate(SEQ, start=1):
        r = T.train_steps(m, opt, C.task_step_fn(suite, name, 64, seed * 10 + gi, rep=rep),
                          steps_task, lr)
        acc = T.score_task(m, suite, name, n=300)
        if fused and acc >= 0.90 and m.d + 8 <= m.cap:
            units = list(range(m.d, m.d + 8))
            m.grow(8, group=gi)
            m.set_labels(gi, units)
            T.train_steps(m, opt, C.task_step_fn(suite, name, 64, seed * 10 + gi, rep=rep),
                          150, lr * 0.5, mask_group=gi, only_new=True)
            acc = T.score_task(m, suite, name, n=300)
        res["acc_" + name] = acc
        res["sec_per_step_task"] = r["sec_per_step"]
        if rep:
            g = np.random.default_rng(seed + gi)
            ids = []
            for _ in range(300):
                p, a = suite.gen(name, g)
                ids.extend(p + a)
            rep.add_task(gi, np.array(ids, dtype=np.int32), g)

    # retention after the end of everything (task A = text bpc, B, C)
    res["bpc_val_end"] = T.lm_eval(m, d, "val")["bpc"]
    res["bpc_test_end"] = T.lm_eval(m, d, "test")["bpc"]
    res["top1_pos_end"] = T.position_top1(m, d, "test")
    res["scoreB_end"] = T.score_task(m, suite, "B_rappel", n=400)
    res["scoreC_end"] = T.score_task(m, suite, "C_comptage", n=400)
    res["gridB"] = exp2.grid_b(m, suite)
    res["params"] = m.n_params()
    res["d_end"] = m.d
    res["replay_bytes"] = rep.bytes if rep else 0
    res["eta"] = float(m.eta()) if fused else 0.0
    res["sec_per_step_mean"] = float(np.mean([res["sec_per_step_text"], res["sec_per_step_task"]]))
    return res


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--steps_text", type=int, default=600)
    p.add_argument("--steps_task", type=int, default=1500)
    p.add_argument("--tag", default="step5")
    a = p.parse_args()
    out = []
    for s in [int(x) for x in a.seeds.split(",")]:
        for fused in (False, True):
            r = run(s, fused, a.steps_text, a.steps_task)
            print(json.dumps(r), flush=True)
            out.append(r)
    T.save_run(a.tag, out)
    base = [r for r in out if r["arm"] == "base"]
    fus = [r for r in out if r["arm"] == "fused"]
    for k in ["bpc_val", "bpc_test", "top1_pos_test", "scoreB_end", "scoreC_end",
              "bpc_val_end", "bpc_test_end", "params", "sec_per_step_mean"]:
        print(k, "base", [round(r[k] if not isinstance(r[k], list) else float(np.mean(r[k])), 4) for r in base],
              "fused", [round(r[k] if not isinstance(r[k], list) else float(np.mean(r[k])), 4) for r in fus])
