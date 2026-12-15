"""Etape 2: + Titans (rappel a d=1000) + rejeu (oubli de la 1re tache sur A->B->C)."""
import argparse, json
import numpy as np
import torch
from pulse import data, tasks, model as M, train as T, common as C

GAPS = [1, 8, 50, 200, 1000]


def rappel_gap_batch(suite, bs, gap, rng):
    xs, ys = [], []
    for _ in range(bs):
        ks = rng.choice(16, 2, replace=False)
        vs = rng.choice(16, 2, replace=False)
        p = [suite.t["B_rappel"], suite.keys[ks[0]], suite.vals[vs[0]],
             suite.keys[ks[1]], suite.vals[vs[1]]]
        fill = [suite.dig[int(rng.integers(0, 10))] for _ in range(gap)]
        i = int(rng.integers(0, 2))
        p += fill + [suite.q, suite.keys[ks[i]]]
        xs.append(p[:-1])
        ys.append([-100] * (len(p) - 2) + [suite.vals[vs[i]]])
    T_ = max(len(x) for x in xs)
    X = np.zeros((bs, T_), dtype=np.int64)
    Y = np.full((bs, T_), -100, dtype=np.int64)
    for i, (x, y) in enumerate(zip(xs, ys)):
        X[i, :len(x)] = x
        Y[i, :len(y)] = y
    return torch.as_tensor(X), torch.as_tensor(Y)


@torch.no_grad()
def grid_b(model, suite, gaps=GAPS, bs=100, seed=5):
    rng = np.random.default_rng(seed)
    out = {}
    model.eval()
    for g in gaps:
        X, Y = rappel_gap_batch(suite, bs, g, rng)
        logits, _ = model(X)
        pred = logits.argmax(-1)
        m = Y != -100
        out[g] = float((pred[m] == Y[m]).float().mean())
    return out


def run(seed, mem, replay, steps_text=300, steps_b=600, steps_c=600, lr=0.2, tag=""):
    torch.manual_seed(seed)
    d = data.build()
    suite = tasks.TaskSuite(d["vocab"], seed=seed)
    rng = np.random.default_rng(seed)
    m = M.Pulse(suite.v.total(), d=48, adapter=True, mem=mem)
    opt = T.make_opt(m, lr)
    rep = T.Replay() if replay else None
    res = {"seed": seed, "mem": mem, "replay": replay, "params": m.n_params()}

    # recall pretraining on short gaps (same for both arms)
    gap_fn = lambda i: rappel_gap_batch(suite, 64, int(rng.integers(0, 8)), rng)
    rg = T.train_steps(m, opt, gap_fn, 600, lr)
    res["gridB_after_short_train"] = grid_b(m, suite)
    res["sec_recall"] = rg["sec_per_step"]

    # A: text
    a1 = T.train_steps(m, opt, C.lm_step_fn(d, 32, 128, seed + 1), steps_text, lr)
    bpc0 = T.lm_eval(m, d, "val")["bpc"]
    res["bpcA_after_A"] = bpc0
    res["sec_text"] = a1["sec_per_step"]
    if rep:
        rep.add_task(0, d["train"], rng)

    # B: associative recall
    T.train_steps(m, opt, C.task_step_fn(suite, "B_rappel", 64, seed + 2), steps_b, lr)
    res["scoreB_after_B"] = T.score_task(m, suite, "B_rappel")
    bpcB = T.lm_eval(m, d, "val")["bpc"]
    res["bpcA_after_B"] = bpcB

    # C: counting (with replay if on)
    r = T.train_steps(m, opt, C.task_step_fn(suite, "C_comptage", 64, seed + 3, rep=rep),
                      steps_c, lr)
    res["sec_task_with_replay"] = r["sec_per_step"]
    res["scoreC_end"] = T.score_task(m, suite, "C_comptage")
    res["scoreB_end"] = T.score_task(m, suite, "B_rappel")
    res["bpcA_end"] = T.lm_eval(m, d, "val")["bpc"]
    res["forget_A"] = res["bpcA_end"] - bpc0
    res["gridB_end"] = grid_b(m, suite)
    res["replay_bytes"] = rep.bytes if rep else 0
    return res


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--tag", default="step2")
    p.add_argument("--steps_b", type=int, default=600)
    p.add_argument("--steps_c", type=int, default=600)
    a = p.parse_args()
    out = []
    for s in [int(x) for x in a.seeds.split(",")]:
        for mem in (False, True):
            for replay in (False, True):
                r = run(s, mem, replay, steps_b=a.steps_b, steps_c=a.steps_c)
                print(json.dumps({k: v for k, v in r.items() if k != "gridB_end"}), flush=True)
                print("   gridB", {k: round(v, 3) for k, v in r["gridB_end"].items()}, flush=True)
                out.append(r)
    T.save_run(a.tag, out)
    for key in ["gridB_after_short_train", "gridB_end"]:
        for g in GAPS:
            v = [r[key][g] for r in out if r["mem"] and r["replay"]]
            b = [r[key][g] for r in out if not r["mem"] and r["replay"]]
            print(key, g, "mem", [round(x, 3) for x in v], "base", [round(x, 3) for x in b])
