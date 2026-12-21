"""Follow-up 2: 10-version recognition heads and key confidence gate."""
import argparse
import json
import os

import torch
import torch.nn.functional as F

from bench import N_TASKS, build_tasks, build_hard_tasks
from run_sprint import _key_setup, recon_task_logits, train_all
from versions_lib import (collect_snapshots, eval_heads, make_versions,
                          head_logits, gated_by_precision)

REPS = ["linear_hidden", "mlp_hidden", "linear_input", "linear_input_hidden",
        "knn_hidden", "knn_input_hidden"]


def _build_tasks(bench, seed):
    return build_tasks(seed) if bench == "normal" else build_hard_tasks(seed)


def exp_versions(seeds, bench):
    out = {}
    for seed in seeds:
        tasks = _build_tasks(bench, seed)
        model = train_all(tasks, "align_act", seed)
        versions = make_versions(tasks, seed, bench=bench)
        snaps = collect_snapshots(model, versions, seed)
        res = eval_heads(snaps, seed)
        res["distinct_keys"] = len(set(snaps["keys"]))
        res["keys"] = snaps["keys"]
        out[str(seed)] = res
        print(f"[versions:{bench}] seed={seed} " + " ".join(
            f"{r}={res[r]:.3f}" for r in REPS) + f" distinct={res['distinct_keys']}")
    return out


def exp_gate_tasks(seeds):
    out = {}
    for seed in seeds:
        tasks = build_tasks(seed)
        model = train_all(tasks, "align_act", seed)
        head, kidx, sym_of_key, uniq = _key_setup(model, tasks, seed)
        with torch.no_grad():
            rl_c = torch.cat([recon_task_logits(model, head, t.train_x, sym_of_key)
                              for t in tasks])
            y_c = torch.cat([torch.full((t.train_x.shape[0],), t.idx, dtype=torch.long)
                             for t in tasks])
            rs_c = torch.cat([model.router_scores(t.train_x) for t in tasks])
            rl_t = torch.cat([recon_task_logits(model, head, t.test_x, sym_of_key)
                              for t in tasks])
            y_t = torch.cat([torch.full((t.test_x.shape[0],), t.idx, dtype=torch.long)
                             for t in tasks])
            rs_t = torch.cat([model.router_scores(t.test_x) for t in tasks])
        pc = rl_c.softmax(1)
        conf_c, kpred_c = pc.max(1)
        rpred_c = rs_c.argmax(1)
        best_tau, best_acc = 0.0, -1.0
        for i in range(101):
            tau = i / 100
            pred = torch.where(conf_c >= tau, kpred_c, rpred_c)
            acc = float((pred == y_c).float().mean())
            if acc > best_acc:
                best_acc, best_tau = acc, tau
        pt = rl_t.softmax(1)
        conf_t, kpred_t = pt.max(1)
        rpred_t = rs_t.argmax(1)
        accept = conf_t >= best_tau
        pred_t = torch.where(accept, kpred_t, rpred_t)
        pair = (y_t == 0) | (y_t == 1)
        res = dict(
            tau=best_tau,
            calib_acc=best_acc,
            router_global=float((rpred_t == y_t).float().mean()),
            key_global=float((kpred_t == y_t).float().mean()),
            gated_global=float((pred_t == y_t).float().mean()),
            router_pair01=float((rpred_t[pair] == y_t[pair]).float().mean()),
            key_pair01=float((kpred_t[pair] == y_t[pair]).float().mean()),
            gated_pair01=float((pred_t[pair] == y_t[pair]).float().mean()),
            abstention=float((~accept).float().mean()),
            key_acc_accepted=(float((kpred_t[accept] == y_t[accept]).float().mean())
                              if accept.any() else 0.0),
            router_acc_abstained=(float((rpred_t[~accept] == y_t[~accept]).float().mean())
                                  if (~accept).any() else 0.0),
        )
        out[str(seed)] = res
        print(f"[gate:tasks] seed={seed} tau={best_tau:.2f} "
              f"router={res['router_global']:.3f} key={res['key_global']:.3f} "
              f"gated={res['gated_global']:.3f} pair01 "
              f"{res['router_pair01']:.3f}/{res['key_pair01']:.3f}/{res['gated_pair01']:.3f} "
              f"abst={res['abstention']:.3f}")
    return out


def exp_gate_versions(seeds, bench):
    out = {}
    for seed in seeds:
        tasks = _build_tasks(bench, seed)
        model = train_all(tasks, "align_act", seed)
        versions = make_versions(tasks, seed, bench=bench)
        snaps = collect_snapshots(model, versions, seed)
        res = {}
        for rep in REPS:
            log_c, y_c, log_t, y_t = head_logits(rep, snaps, seed)
            pairs = [(k, k + 1) for k in range(len(versions) - 1)]
            pg50 = gated_by_precision(log_c, y_c, log_t, y_t, 0.50, pairs)
            pg = gated_by_precision(log_c, y_c, log_t, y_t, 0.80, pairs)
            pg95 = gated_by_precision(log_c, y_c, log_t, y_t, 0.95, pairs)
            with torch.no_grad():
                key_acc = float((log_t.argmax(1) == y_t).float().mean())
            res[rep] = dict(key_acc_10way=key_acc, gate_prec50=pg50,
                            gate_prec80=pg, gate_prec95=pg95)
        out[str(seed)] = res
        best = max(REPS, key=lambda r: res[r]["key_acc_10way"])
        g = res[best]["gate_prec80"]
        print(f"[gate:versions:{bench}] seed={seed} best={best} "
              f"key10={res[best]['key_acc_10way']:.3f} "
              f"tau80={g['tau']:.2f} acc_accept={g['accepted_acc']:.3f} "
              f"abst={g['abstention']:.3f} gated={g['gated_acc']:.3f} "
              f"close_acc={g['close_accepted_acc']:.3f} close_abst={g['close_abstention']:.3f}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="all")
    ap.add_argument("--bench", default="normal", choices=["normal", "hard"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--out", default="../mesures")
    args = ap.parse_args()
    torch.set_num_threads(1)
    os.makedirs(args.out, exist_ok=True)
    exps = {
        "versions": lambda: exp_versions(args.seeds, args.bench),
        "gate_tasks": lambda: exp_gate_tasks(args.seeds),
        "gate_versions": lambda: exp_gate_versions(args.seeds, args.bench),
    }
    names = list(exps) if args.exp == "all" else [args.exp]
    for name in names:
        res = exps[name]()
        fname = f"{name}_{args.bench}.json" if name in ("versions", "gate_versions") \
            else f"{name}.json"
        path = os.path.join(args.out, fname)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(dict(experiment=name, bench=args.bench,
                           seeds=list(args.seeds), results=res), f, indent=2)
        print(f"== {name} -> {path}")


if __name__ == "__main__":
    main()
