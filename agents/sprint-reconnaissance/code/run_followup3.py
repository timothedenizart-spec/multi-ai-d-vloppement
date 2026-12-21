"""Suivi 3 : portes non-softmax, separation dans la couche, capacite."""
import argparse
import json
import os

import torch

from bench import build_hard_tasks, build_tasks
from run_sprint import train_all
from versions_lib import collect_snapshots, make_versions
from layer_sep import (collect_sep, eval_gates, mlp_version_acc, global_metrics,
                       train_all_h, model_params)


def _tasks(bench, seed):
    return build_tasks(seed) if bench == "normal" else build_hard_tasks(seed)


def exp_gates(seeds, bench):
    out = {}
    for seed in seeds:
        tasks = _tasks(bench, seed)
        model = train_all(tasks, "align_act", seed)
        versions = make_versions(tasks, seed, bench=bench)
        snaps = collect_snapshots(model, versions, seed, n_tr=192)
        res = eval_gates(snaps, seed)
        out[str(seed)] = res
        print(f"[gates:{bench}] seed={seed} plain={res['plain_acc']:.3f} "
              f"ens={res['ensemble_acc']:.3f} "
              f"sm@.5={res['softmax_max']['0.5']['accepted_acc']:.3f}/"
              f"{res['softmax_max']['0.5']['abstention']:.2f} "
              f"marg@.5={res['margin_prob']['0.5']['accepted_acc']:.3f} "
              f"logm@.5={res['margin_logit']['0.5']['accepted_acc']:.3f} "
              f"vote@.5={res['ensemble_vote']['0.5']['accepted_acc']:.3f}")
    return out


def exp_sep(seeds, bench):
    out = {}
    for seed in seeds:
        tasks = _tasks(bench, seed)
        versions = make_versions(tasks, seed, bench=bench)
        res = {}
        for mode, lam in [("base", 0.0), ("aux_ce", 0.3), ("contrastive", 0.3)]:
            model = train_all(tasks, "align_act", seed)
            snaps = collect_sep(model, versions, seed, mode=mode, lam=lam)
            va = mlp_version_acc(snaps, seed)
            va_l2 = mlp_version_acc(snaps, seed, norm="l2")
            va_z = mlp_version_acc(snaps, seed, norm="zscore")
            gm = global_metrics(model, tasks, seed)
            res[mode] = dict(version_acc=va, version_acc_l2=va_l2,
                             version_acc_zscore=va_z, **gm)
            print(f"[sep:{bench}] seed={seed} {mode:11s} ver={va:.3f} "
                  f"verL2={va_l2:.3f} verZ={va_z:.3f} "
                  f"task_acc={gm['task_acc_mean']:.3f} key_global={gm['key_global']:.3f}")
        # normalisation des marques sur la couche de base (meme modele)
        out[str(seed)] = res
    return out


def exp_capacity(seeds, bench):
    out = {}
    for seed in seeds:
        tasks = _tasks(bench, seed)
        versions = make_versions(tasks, seed, bench=bench)
        res = {}
        for h, ws in [(64, 8), (256, 8), (256, 32)]:
            model = train_all_h(tasks, "align_act", seed, h=h, workspace=ws)
            snaps = collect_sep(model, versions, seed, mode="base")
            va = mlp_version_acc(snaps, seed)
            va_l2 = mlp_version_acc(snaps, seed, norm="l2")
            gm = global_metrics(model, tasks, seed)
            key = f"h{h}_ws{ws}"
            res[key] = dict(version_acc=va, version_acc_l2=va_l2, **gm)
            print(f"[capacity:{bench}] seed={seed} h={h} ws={ws} ver={va:.3f} "
                  f"verL2={va_l2:.3f} task_acc={gm['task_acc_mean']:.3f} "
                  f"key_global={gm['key_global']:.3f}")
        out[str(seed)] = res
    return out


def exp_wsgrid(seeds, bench):
    """Workspace per task grid 8/16/32/64; H = 8 * workspace so 6 tasks x ws = 75 % of H
    and 25 % of unmarked neurons remain for the 25 % neighbour rule."""
    out = {}
    grid = [(64, 8), (128, 16), (256, 32), (512, 64)]
    for seed in seeds:
        tasks = _tasks(bench, seed)
        versions = make_versions(tasks, seed, bench=bench)
        res = {}
        for h, ws in grid:
            model = train_all_h(tasks, "align_act", seed, h=h, workspace=ws)
            snaps = collect_sep(model, versions, seed, mode="base")
            va = mlp_version_acc(snaps, seed)
            gm = global_metrics(model, tasks, seed)
            key = f"ws{ws}"
            res[key] = dict(h=h, ws=ws, params=model_params(h),
                            active_core=6 * ws,
                            version_acc=va, **gm)
            print(f"[wsgrid:{bench}] seed={seed} ws={ws} h={h} params={model_params(h)} "
                  f"ver={va:.3f} task_acc={gm['task_acc_mean']:.3f} "
                  f"key_global={gm['key_global']:.3f}")
        out[str(seed)] = res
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
        "gates": exp_gates,
        "sep": exp_sep,
        "capacity": exp_capacity,
        "wsgrid": exp_wsgrid,
    }
    names = list(exps) if args.exp == "all" else [args.exp]
    for name in names:
        res = exps[name](args.seeds, args.bench)
        path = os.path.join(args.out, f"{name}_{args.bench}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(dict(experiment=name, bench=args.bench,
                           seeds=list(args.seeds), results=res), f, indent=2)
        print(f"== {name} -> {path}")


if __name__ == "__main__":
    main()
