"""Suivi 7 : croisement multi_dir x canaux de version a ws 32."""
import argparse
import json
import os

import torch
import torch.nn.functional as F

from bench import build_hard_tasks, build_tasks
from layer_sep import global_metrics, model_params, train_all_h
from run_followup5 import make_versions_dir
from run_followup6 import _fit_head
from versions_lib import _cat_pairs, collect_snapshots


def _tasks(bench, seed):
    return build_tasks(seed) if bench == "normal" else build_hard_tasks(seed)


ORDERS = {
    "natural": [0, 1, 2, 3, 4, 5],
    "perm1": [2, 0, 4, 1, 5, 3],
    "reverse": [5, 4, 3, 2, 1, 0],
}


def exp_cross_rep(seeds, bench, ws=32, order="natural"):
    out = {}
    h = 8 * ws
    n_ver = 10
    for seed in seeds:
        tasks = _tasks(bench, seed)
        ordered = [tasks[i] for i in ORDERS[order]]
        model = train_all_h(ordered, "align_act", seed, h=h, workspace=ws)
        versions = make_versions_dir(tasks, seed, bench=bench,
                                     n_versions=n_ver, mode="multi_dir")
        snaps = collect_snapshots(model, versions, seed, n_tr=128, n_te=96)
        Htr, Ytr = _cat_pairs(snaps["h_tr"])
        Hte, Yte = _cat_pairs(snaps["h_te"])
        torch.manual_seed(seed)
        probe = torch.nn.Linear(h, n_ver)
        opt = torch.optim.Adam(probe.parameters(), lr=1e-2)
        gen = torch.Generator().manual_seed(seed + 23)
        for _ in range(350):
            i = torch.randint(0, Htr.shape[0], (128,), generator=gen)
            loss = F.cross_entropy(probe(Htr[i]), Ytr[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            ch_tr = probe(Htr)
            ch_te = probe(Hte)
        res = {}
        res["baseline_mlp"] = _fit_head(Htr, Ytr, Hte, Yte, seed, n_ver)
        res["version_channels_logits"] = _fit_head(
            torch.cat([Htr, ch_tr], 1), Ytr,
            torch.cat([Hte, ch_te], 1), Yte, seed, n_ver)
        res["version_channels_probs"] = _fit_head(
            torch.cat([Htr, ch_tr.softmax(1)], 1), Ytr,
            torch.cat([Hte, ch_te.softmax(1)], 1), Yte, seed, n_ver)
        gm = global_metrics(model, tasks, seed)
        res["task_acc_mean"] = gm["task_acc_mean"]
        res["task_per_task"] = gm["task_per_task"]
        res["key_global"] = gm["key_global"]
        res["h"] = h
        res["ws"] = ws
        res["params"] = model_params(h)
        out[str(seed)] = res
        res["order"] = order
        print(f"[cross_rep:{bench}:{order}] seed={seed} multi_dir base={res['baseline_mlp']:.3f} "
              f"chan_log={res['version_channels_logits']:.3f} "
              f"chan_prob={res['version_channels_probs']:.3f} "
              f"task={res['task_acc_mean']:.3f} key={res['key_global']:.3f}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="normal", choices=["normal", "hard"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--tag", default="")
    ap.add_argument("--order", default="natural", choices=list(ORDERS))
    ap.add_argument("--out", default="../mesures")
    args = ap.parse_args()
    torch.set_num_threads(1)
    os.makedirs(args.out, exist_ok=True)
    res = exp_cross_rep(args.seeds, args.bench, order=args.order)
    suffix = f"_{args.tag}" if args.tag else ""
    path = os.path.join(args.out, f"cross_rep_{args.bench}{suffix}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(dict(experiment="cross_rep", bench=args.bench,
                       seeds=list(args.seeds), results=res), f, indent=2)
    print(f"== cross_rep -> {path}")


if __name__ == "__main__":
    main()
