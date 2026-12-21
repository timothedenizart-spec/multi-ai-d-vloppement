"""Suivi 5 : matrice versions x espace de travail, versions multi-directions / blocs,
et tete a deux etages caches."""
import argparse
import copy
import json
import os

import torch
import torch.nn.functional as F

from bench import PROTOS, SHIFT, TEST_N, TRAIN_N, Task, build_hard_tasks, build_tasks
from layer_sep import (collect_sep, global_metrics, mlp_version_acc, model_params,
                       train_all_h)
from versions_lib import collect_snapshots, make_versions, _cat_pairs, _fit_net, _predict_logits

# bank of distinct shift directions (unit norm, same scale as SHIFT which is 0.45)
_g = torch.Generator().manual_seed(999)
_RAW = torch.randn(16, 16, generator=_g)
DIRS = torch.stack([_RAW[k] / _RAW[k].norm() * 0.45 for k in range(16)])


def _tasks(bench, seed):
    return build_tasks(seed) if bench == "normal" else build_hard_tasks(seed)


def _gen_shifted(g, n, direction, amount, bench):
    y = torch.randint(0, 4, (n,), generator=g)
    if bench == "normal":
        x = PROTOS[y] + torch.randn(n, 16, generator=g) * 0.8
    else:
        x = PROTOS[y] * 0.6 + torch.randn(n, 16, generator=g) * 0.8
    if amount:
        x = x + direction * amount
    return x, y


def make_versions_dir(tasks, seed, bench="normal", n_versions=10, mode="multi_dir"):
    base = tasks[0]
    out = [base]
    for k in range(1, n_versions):
        amount = 0.25 * k
        if mode == "multi_dir":
            d = DIRS[(k - 1) % len(DIRS)]
        elif mode == "single_shift":
            d = SHIFT
        else:
            raise ValueError(mode)
        g = torch.Generator().manual_seed(700 + seed * 100 + k)
        tx, ty = _gen_shifted(g, TRAIN_N, d, amount, bench)
        vx, vy = _gen_shifted(g, TEST_N, d, amount, bench)
        out.append(Task(0, tx, ty, vx, vy, spec=(base.name, base.offset)))
    return out


def finetune_block(model, task, block_idx, n_blocks=3, steps=120, lr=3e-3,
                   batch=64, seed=0, frac=0.25):
    """Modify only a rotating block of the marked neurons (different weight block
    per version)."""
    marked = model.marked_ids(0)
    other = [i for i in range(model.h) if model.symbol[i] is not None and i not in marked]
    block = [marked[i] for i in range(len(marked)) if i % n_blocks == block_idx % n_blocks]
    if len(block) < 1:
        block = marked[:1]
    nbr = model.neighbours(block, int(round(frac * len(block))), exclude=other)
    active = sorted(set(block) | set(nbr))
    mask = torch.zeros(model.h, dtype=torch.bool)
    mask[torch.tensor(active)] = True
    model.set_freeze(mask, model.frozen_cols)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(seed * 1000 + task.idx + 91)
    for _ in range(steps):
        i = torch.randint(0, task.train_x.shape[0], (batch,), generator=gen)
        out = model.forward_out(task.train_x[i], task.slice)
        loss = F.cross_entropy(out, task.train_y[i])
        opt.zero_grad()
        loss.backward()
        model.post_backward()
        opt.step()
        model.post_step()
    return len(block)


def collect_snapshots_block(model, versions, seed, steps=120, n_blocks=3,
                            n_tr=128, n_te=96):
    i0 = model.marked_ids(0)[0]
    sym = model.symbol[i0]
    keys = [f"{sym}-{model.cum_digit[i0]}"]
    h_tr, h_te = [], []
    with torch.no_grad():
        h_tr.append(model.hidden(versions[0].train_x[:n_tr]).clone())
        h_te.append(model.hidden(versions[0].test_x[:n_te]).clone())
    for k in range(1, len(versions)):
        finetune_block(model, versions[k], k - 1, n_blocks=n_blocks, steps=steps,
                       seed=seed * 100 + k)
        i0 = model.marked_ids(0)[0]
        keys.append(f"{sym}-{model.total_mods}")
        with torch.no_grad():
            h_tr.append(model.hidden(versions[k].train_x[:n_tr]).clone())
            h_te.append(model.hidden(versions[k].test_x[:n_te]).clone())
    return dict(h_tr=h_tr, h_te=h_te, keys=keys)


def mlp_head_acc(snaps, seed, hidden_layers=(64,), n_ver=10, fit_slice=128,
                 steps=350):
    tr = [s[:fit_slice] for s in snaps["h_tr"]]
    te = snaps["h_te"]
    Xtr, Ytr = _cat_pairs(tr)
    Xte, Yte = _cat_pairs(te)
    if len(hidden_layers) == 1:
        net = _fit_net("mlp", Xtr, Ytr, seed, n_ver, steps=steps)
        pred = _predict_logits("mlp", net, Xte).argmax(1)
        return float((pred == Yte).float().mean())
    torch.manual_seed(seed)
    layers = []
    d = Xtr.shape[1]
    for h in hidden_layers:
        layers += [torch.nn.Linear(d, h), torch.nn.ReLU()]
        d = h
    layers.append(torch.nn.Linear(d, n_ver))
    net = torch.nn.Sequential(*layers)
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    gen = torch.Generator().manual_seed(seed + 17)
    for _ in range(steps):
        i = torch.randint(0, Xtr.shape[0], (128,), generator=gen)
        loss = F.cross_entropy(net(Xtr[i]), Ytr[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        pred = net(Xte).argmax(1)
    return float((pred == Yte).float().mean())


def exp_matrix(seeds, bench, ws_list=None):
    out = {}
    grid = [(128, 16), (256, 32), (512, 64)]
    if ws_list:
        grid = [(h, w) for h, w in grid if w in ws_list]
    ns = [3, 5, 10]
    for seed in seeds:
        tasks = _tasks(bench, seed)
        res = {}
        for h, ws in grid:
            base = train_all_h(tasks, "align_act", seed, h=h, workspace=ws)
            for n in ns:
                model = copy.deepcopy(base)
                versions = make_versions(tasks, seed, bench=bench, n_versions=n)
                snaps = collect_snapshots(model, versions, seed, n_tr=128, n_te=96)
                va = mlp_version_acc(snaps, seed, fit_slice=128, n_ver=n)
                gm = global_metrics(model, tasks, seed)
                key = f"ws{ws}_n{n}"
                res[key] = dict(h=h, ws=ws, n_versions=n, params=model_params(h),
                                chance=1.0 / n, version_acc=va, **gm)
                print(f"[matrix:{bench}] seed={seed} ws={ws} n={n} "
                      f"ver={va:.3f} (hasard {1/n:.2f}) "
                      f"task={gm['task_acc_mean']:.3f} key={gm['key_global']:.3f}")
        out[str(seed)] = res
    return out


def exp_variants(seeds, bench, ws=32):
    out = {}
    h = 8 * ws
    for seed in seeds:
        tasks = _tasks(bench, seed)
        res = {}
        for kind in ["single_shift", "multi_dir", "block"]:
            base = train_all_h(tasks, "align_act", seed, h=h, workspace=ws)
            if kind == "single_shift":
                versions = make_versions(tasks, seed, bench=bench, n_versions=10)
                snaps = collect_snapshots(base, versions, seed, n_tr=128, n_te=96)
            elif kind == "multi_dir":
                versions = make_versions_dir(tasks, seed, bench=bench,
                                             n_versions=10, mode="multi_dir")
                snaps = collect_snapshots(base, versions, seed, n_tr=128, n_te=96)
            else:
                versions = make_versions(tasks, seed, bench=bench, n_versions=10)
                snaps = collect_snapshots_block(base, versions, seed, n_tr=128, n_te=96)
            va = mlp_version_acc(snaps, seed, fit_slice=128, n_ver=10)
            gm = global_metrics(base, tasks, seed)
            res[kind] = dict(h=h, ws=ws, params=model_params(h),
                             version_acc=va, **gm)
            print(f"[variants:{bench}] seed={seed} {kind:12s} ver={va:.3f} "
                  f"task={gm['task_acc_mean']:.3f} key={gm['key_global']:.3f}")
        out[str(seed)] = res
    return out


def exp_head2(seeds, bench, ws=32):
    out = {}
    h = 8 * ws
    for seed in seeds:
        tasks = _tasks(bench, seed)
        model = train_all_h(tasks, "align_act", seed, h=h, workspace=ws)
        versions = make_versions(tasks, seed, bench=bench, n_versions=10)
        snaps = collect_snapshots(model, versions, seed, n_tr=128, n_te=96)
        res = {}
        for name, layers in [("mlp1_64", (64,)), ("mlp2_128_64", (128, 64))]:
            va = mlp_head_acc(snaps, seed, hidden_layers=layers, n_ver=10)
            res[name] = va
            print(f"[head2:{bench}] seed={seed} {name:12s} ver={va:.3f}")
        out[str(seed)] = res
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="all")
    ap.add_argument("--bench", default="normal", choices=["normal", "hard"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--ws", nargs="+", type=int, default=None)
    ap.add_argument("--out", default="../mesures")
    args = ap.parse_args()
    torch.set_num_threads(1)
    os.makedirs(args.out, exist_ok=True)
    exps = {
        "matrix": exp_matrix,
        "variants": exp_variants,
        "head2": exp_head2,
    }
    names = list(exps) if args.exp == "all" else [args.exp]
    for name in names:
        if name == "matrix":
            res = exp_matrix(args.seeds, args.bench, ws_list=args.ws)
            suffix = "" if not args.ws else "_ws" + "_".join(str(w) for w in args.ws)
        else:
            res = exps[name](args.seeds, args.bench)
            suffix = ""
        path = os.path.join(args.out, f"{name}_{args.bench}{suffix}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(dict(experiment=name, bench=args.bench,
                           seeds=list(args.seeds), results=res), f, indent=2)
        print(f"== {name} -> {path}")


if __name__ == "__main__":
    main()
