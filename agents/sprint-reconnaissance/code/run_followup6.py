"""Suivi 6 : croisement ws64 x multi_dir et representation dediee a la version (ws32)."""
import argparse
import copy
import json
import os

import torch
import torch.nn.functional as F

from bench import build_hard_tasks, build_tasks
from layer_sep import global_metrics, mlp_version_acc, model_params, train_all_h
from run_followup5 import make_versions_dir, mlp_head_acc
from versions_lib import (_cat_pairs, _fit_net, _predict_logits, collect_snapshots,
                          make_versions)


def _tasks(bench, seed):
    return build_tasks(seed) if bench == "normal" else build_hard_tasks(seed)


def exp_cross(seeds, bench, ws=64):
    out = {}
    h = 8 * ws
    for seed in seeds:
        tasks = _tasks(bench, seed)
        base = train_all_h(tasks, "align_act", seed, h=h, workspace=ws)
        res = {}
        for kind in ["single_shift", "multi_dir"]:
            model = copy.deepcopy(base)
            if kind == "single_shift":
                versions = make_versions(tasks, seed, bench=bench, n_versions=10)
            else:
                versions = make_versions_dir(tasks, seed, bench=bench,
                                             n_versions=10, mode="multi_dir")
            snaps = collect_snapshots(model, versions, seed, n_tr=128, n_te=96)
            va = mlp_version_acc(snaps, seed, fit_slice=128, n_ver=10)
            gm = global_metrics(model, tasks, seed)
            res[kind] = dict(h=h, ws=ws, params=model_params(h),
                             version_acc=va, **gm)
            print(f"[cross:{bench}] seed={seed} ws={ws} {kind:12s} ver={va:.3f} "
                  f"task={gm['task_acc_mean']:.3f} key={gm['key_global']:.3f}")
        out[str(seed)] = res
    return out


def _fit_head(Xtr, Ytr, Xte, Yte, seed, n_ver=10, layers=(64,), steps=350):
    torch.manual_seed(seed)
    mods = []
    d = Xtr.shape[1]
    for h in layers:
        mods += [torch.nn.Linear(d, h), torch.nn.ReLU()]
        d = h
    mods.append(torch.nn.Linear(d, n_ver))
    net = torch.nn.Sequential(*mods)
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    gen = torch.Generator().manual_seed(seed + 17)
    for _ in range(steps):
        i = torch.randint(0, Xtr.shape[0], (128,), generator=gen)
        loss = F.cross_entropy(net(Xtr[i]), Ytr[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return float((net(Xte).argmax(1) == Yte).float().mean())


def exp_rep(seeds, bench, ws=32):
    """Reserved version channels: append version-probe logits (trained on train only)
    or per-version fingerprint similarities to hidden activations, then MLP head."""
    out = {}
    h = 8 * ws
    n_ver = 10
    for seed in seeds:
        tasks = _tasks(bench, seed)
        model = train_all_h(tasks, "align_act", seed, h=h, workspace=ws)
        versions = make_versions(tasks, seed, bench=bench, n_versions=n_ver)
        snaps = collect_snapshots(model, versions, seed, n_tr=128, n_te=96)
        Htr, Ytr = _cat_pairs(snaps["h_tr"])
        Hte, Yte = _cat_pairs(snaps["h_te"])
        torch.manual_seed(seed)
        # auxiliary version probe trained on train snapshots only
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
        # per-version fingerprint = mean train hidden per version; cosine similarity channels
        cents = torch.stack([Htr[Ytr == k].mean(0) for k in range(n_ver)])
        with torch.no_grad():
            sim_tr = F.normalize(Htr, dim=1) @ F.normalize(cents, dim=1).T
            sim_te = F.normalize(Hte, dim=1) @ F.normalize(cents, dim=1).T
        res = {}
        res["baseline_mlp"] = _fit_head(Htr, Ytr, Hte, Yte, seed, n_ver)
        res["version_channels_logits"] = _fit_head(
            torch.cat([Htr, ch_tr], 1), Ytr, torch.cat([Hte, ch_te], 1), Yte, seed, n_ver)
        res["version_channels_probs"] = _fit_head(
            torch.cat([Htr, ch_tr.softmax(1)], 1), Ytr,
            torch.cat([Hte, ch_te.softmax(1)], 1), Yte, seed, n_ver)
        res["fingerprint_sim"] = _fit_head(
            torch.cat([Htr, sim_tr], 1), Ytr, torch.cat([Hte, sim_te], 1), Yte, seed, n_ver)
        res["fingerprint_sim_only"] = _fit_head(sim_tr, Ytr, sim_te, Yte, seed, n_ver)
        gm = global_metrics(model, tasks, seed)
        res["task_acc_mean"] = gm["task_acc_mean"]
        res["task_per_task"] = gm["task_per_task"]
        res["key_global"] = gm["key_global"]
        res["h"] = h
        res["ws"] = ws
        res["params"] = model_params(h)
        out[str(seed)] = res
        print(f"[rep:{bench}] seed={seed} base={res['baseline_mlp']:.3f} "
              f"chan_log={res['version_channels_logits']:.3f} "
              f"chan_prob={res['version_channels_probs']:.3f} "
              f"fp_sim={res['fingerprint_sim']:.3f} "
              f"fp_only={res['fingerprint_sim_only']:.3f} "
              f"task={res['task_acc_mean']:.3f} key={res['key_global']:.3f}")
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
    exps = {"cross": exp_cross, "rep": exp_rep}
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
