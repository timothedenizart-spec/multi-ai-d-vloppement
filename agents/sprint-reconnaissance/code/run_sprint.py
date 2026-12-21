"""Sprint P.U.L.S.E. reconnaissance: four cheap, paired measurements.

Usage: python run_sprint.py --exp first_neuron|routing_layer|neighbors|keys|all \
           --seeds 0 1 2 --out ../mesures
One thread, one process, synthetic tasks only. No heavy training.
"""
import argparse
import json
import os
import statistics
import time

import torch
import torch.nn.functional as F

from bench import N_TASKS, build_tasks, shifted_variant
from recon import (KeyHead, ReconNet, rss_mb, tag_purity, train_key_head)

H = 64
WORKSPACE = 8
N_CLASSES = 4


def train_all(tasks, rule, seed):
    model = ReconNet(h=H, seed=seed)
    for task in tasks:
        model.train_task(task, rule=rule, workspace=WORKSPACE, seed=seed)
        model.stamp_session_digit("session")
        model.frozen_cols[task.slice] = True
    # clean output heads on marked + 25 % neighbours
    saved_frozen = model.frozen_cols.clone()
    model.frozen_cols = torch.zeros_like(saved_frozen)
    for task in tasks:
        model.train_output_head(task, seed=seed)
        model.frozen_cols = saved_frozen.clone()
    return model


def roc_router_acc(model, tasks):
    per_task, correct, total = {}, 0, 0
    pair_correct, pair_total = 0, 0
    with torch.no_grad():
        for task in tasks:
            s = model.router_scores(task.test_x).argmax(1)
            acc = float((s == task.idx).float().mean())
            per_task[task.symbol] = acc
            correct += int((s == task.idx).sum())
            total += s.numel()
            if task.idx in (0, 1):
                pair_correct += int((s == task.idx).sum())
                pair_total += s.numel()
    return dict(global_acc=correct / total, pair01_acc=pair_correct / pair_total,
                per_task=per_task)


def first_neuron_acc(model, tasks):
    correct, total = 0, 0
    marked = [i for i in range(model.h) if model.symbol[i] is not None]
    with torch.no_grad():
        for task in tasks:
            h = model.hidden(task.test_x)[:, marked]
            syms = [model.symbol[marked[j]] for j in h.argmax(1).tolist()]
            correct += sum(s == task.symbol for s in syms)
            total += len(syms)
    return correct / total


def exp_first_neuron(seeds):
    out = {}
    for seed in seeds:
        tasks = build_tasks(seed)
        out[str(seed)] = {}
        for rule in ["id", "random", "align_mean", "align_act"]:
            t0 = time.perf_counter()
            model = train_all(tasks, rule, seed)
            accs = {t.symbol: model.task_accuracy(t) for t in tasks}
            res = dict(
                task_acc=float(statistics.mean(accs.values())),
                per_task=accs,
                router=roc_router_acc(model, tasks),
                first_neuron_acc=first_neuron_acc(model, tasks),
                tag_purity=tag_purity(model, tasks),
                active_per_task={f"T{t.idx + 1}": len(model.marked_ids(t.idx)) for t in tasks},
                sec=time.perf_counter() - t0,
                rss_mb=rss_mb(),
            )
            out[str(seed)][rule] = res
            print(f"[first_neuron] seed={seed} rule={rule:10s} acc={res['task_acc']:.3f} "
                  f"router={res['router']['global_acc']:.3f} "
                  f"pair01={res['router']['pair01_acc']:.3f} "
                  f"purity={statistics.mean(res['tag_purity'].values()):.3f} "
                  f"sec={res['sec']:.2f}")
    return out


def _key_setup(model, tasks, seed):
    """Unique keys after session 1 (symbol + session digit)."""
    keys = model.keys_snapshot("session")
    uniq = sorted(set(keys.values()))
    kidx = {k: i for i, k in enumerate(uniq)}
    sym_of_key = {i: k.split("-")[0] for k, i in kidx.items()}
    samples = [t.train_x[:256] for t in tasks]
    labels = []
    for t in tasks:
        ids = model.marked_ids(t.idx)
        k = keys[ids[0]]
        labels.append(kidx[k])
    head = train_key_head(model, samples, labels, len(uniq), seed=seed)
    return head, kidx, sym_of_key, uniq


def recon_task_logits(model, head, x, sym_of_key):
    with torch.no_grad():
        klog = head(model.hidden(x))
        # aggregate key logits per task symbol (max over keys of the symbol)
        out = torch.full((x.shape[0], N_TASKS), -1e9)
        for ki, sym in sym_of_key.items():
            k = int(sym[1:]) - 1
            out[:, k] = torch.maximum(out[:, k], klog[:, ki])
    return out


def exp_routing_layer(seeds):
    out = {}
    for seed in seeds:
        tasks = build_tasks(seed)
        t0 = time.perf_counter()
        model = train_all(tasks, "align_act", seed)
        head, kidx, sym_of_key, uniq = _key_setup(model, tasks, seed)
        res = {}
        for arm in ["router_only", "recon_only", "router_plus_recon"]:
            per_task, correct, total = {}, 0, 0
            p_corr, p_tot = 0, 0
            with torch.no_grad():
                for task in tasks:
                    rs = model.router_scores(task.test_x)
                    if arm == "router_only":
                        logits = rs
                    else:
                        rl = recon_task_logits(model, head, task.test_x, sym_of_key)
                        if arm == "recon_only":
                            logits = rl
                        else:
                            logits = rs + rl
                    pred = logits.argmax(1)
                    acc = float((pred == task.idx).float().mean())
                    per_task[task.symbol] = acc
                    correct += int((pred == task.idx).sum())
                    total += pred.numel()
                    if task.idx in (0, 1):
                        p_corr += int((pred == task.idx).sum())
                        p_tot += pred.numel()
            res[arm] = dict(global_acc=correct / total, pair01_acc=p_corr / p_tot,
                            per_task=per_task)
        # reconnaissance key accuracy: key -> symbol consistency on test
        with torch.no_grad():
            key_correct, key_total = 0, 0
            for task in tasks:
                kl = head(model.hidden(task.test_x)).argmax(1)
                syms = [sym_of_key[int(i)] for i in kl.tolist()]
                key_correct += sum(s == task.symbol for s in syms)
                key_total += len(syms)
        res["recon_key_acc"] = key_correct / key_total
        res["keys"] = uniq
        res["sec"] = time.perf_counter() - t0
        res["rss_mb"] = rss_mb()
        out[str(seed)] = res
        print(f"[routing_layer] seed={seed} " + " ".join(
            f"{a}={res[a]['global_acc']:.3f}/{res[a]['pair01_acc']:.3f}"
            for a in ["router_only", "recon_only", "router_plus_recon"])
            + f" key_acc={res['recon_key_acc']:.3f} sec={res['sec']:.2f}")
    return out


def neighbor_stream(model, tasks, seed, window_frac, alpha, n=300):
    """Online stream with feedback; compare first vs last part of the stream."""
    gen = torch.Generator().manual_seed(seed * 77 + 3)
    # balanced stream of test examples
    xs, ys = [], []
    per = n // len(tasks)
    for t in tasks:
        idx = torch.randint(0, t.test_x.shape[0], (per,), generator=gen)
        xs.append(t.test_x[idx])
        ys.append(torch.full((per,), t.idx, dtype=torch.long))
    X = torch.cat(xs, 0)
    Y = torch.cat(ys, 0)
    perm = torch.randperm(X.shape[0], generator=gen)
    X, Y = X[perm], Y[perm]
    u = torch.zeros(N_TASKS, model.h)
    k_win = int(round(window_frac * model.h))
    corrects = []
    with torch.no_grad():
        for i in range(X.shape[0]):
            x = X[i:i + 1]
            h = model.hidden(x)[0]
            scores = torch.zeros(N_TASKS)
            for k in range(N_TASKS):
                w = model.task_group(k, 0.25)
                if not w:
                    continue
                val = 0.0
                for nid, base in w.items():
                    val += base * float(h[nid]) * (1.0 + u[k, nid])
                scores[k] = val
            pred = int(scores.argmax())
            true = int(Y[i])
            corrects.append(pred == true)
            if alpha > 0 and k_win > 0:
                first = int(h.argmax())
                d = torch.cdist(model.pos[first:first + 1], model.pos)[0]
                win = torch.argsort(d).tolist()[:k_win]
                if pred == true:
                    u[true, win] += alpha
                else:
                    u[pred, win] -= alpha
                    u[true, win] += alpha
                u.clamp_(-1.0, 1.0)
    m = len(corrects)
    third = m // 3
    return dict(
        acc_all=sum(corrects) / m,
        acc_first=sum(corrects[:third]) / third,
        acc_last=sum(corrects[-third:]) / third,
        k_win=k_win,
    )


def exp_neighbors(seeds):
    out = {}
    configs = [("off", 0.0, 0.0)]
    for wf in [0.125, 0.25, 0.5]:
        for a in [0.05, 0.2, 0.5]:
            configs.append((f"w{int(wf * 100)}_a{a}", wf, a))
    for seed in seeds:
        tasks = build_tasks(seed)
        model = train_all(tasks, "align_act", seed)
        out[str(seed)] = {}
        for name, wf, alpha in configs:
            t0 = time.perf_counter()
            r = neighbor_stream(model, tasks, seed, wf, alpha)
            r["sec"] = time.perf_counter() - t0
            out[str(seed)][name] = r
            print(f"[neighbors] seed={seed} {name:9s} all={r['acc_all']:.3f} "
                  f"first={r['acc_first']:.3f} last={r['acc_last']:.3f} sec={r['sec']:.2f}")
    return out


def exp_keys(seeds):
    """Session digit vs cumulative digit vs per-neuron digit after re-modification."""
    out = {}
    for seed in seeds:
        tasks = build_tasks(seed)
        new_task = shifted_variant(tasks[0])
        model = train_all(tasks, "align_act", seed)
        old_keys_all = {m: model.keys_snapshot(m) for m in ["session", "cumulative", "neuron"]}
        old_mods = {i: model.n_mods[i] for i in model.marked_ids(0)}
        old_test_x = tasks[0].test_x.clone()
        old_test_y = tasks[0].test_y.clone()
        old_cum_digit = {i: model.cum_digit[i] for i in model.marked_ids(0)}
        # session 2: retrain task 0 on its shifted version (same marked neurons)
        n_mod = model.finetune_marked(new_task, seed=seed)
        out[str(seed)] = {}
        for mode in ["session", "cumulative", "neuron"]:
            i0 = model.marked_ids(0)[0]
            sym = model.symbol[i0]
            old_key = old_keys_all[mode][i0]
            if mode == "session":
                new_key = f"{sym}-{model._last_session_modified}"
            elif mode == "cumulative":
                new_key = f"{sym}-{model.total_mods}"
            else:
                new_key = f"{sym}-{model.n_mods[i0]}"
            collision = old_key == new_key
            # version recognition: old inputs vs new inputs, labels old_key/new_key
            uniq = sorted({old_key, new_key})
            if len(uniq) == 1:
                version_acc = 0.5  # one key only: chance level by construction
                n_keys = 1
            else:
                kidx = {k: j for j, k in enumerate(uniq)}
                # strict split: fit on train inputs only, evaluate on test inputs only
                samples = [tasks[0].train_x[:256], new_task.train_x[:256]]
                labels = [kidx[old_key], kidx[new_key]]
                head = train_key_head(model, samples, labels, 2, seed=seed, steps=250)
                with torch.no_grad():
                    p_old = head(model.hidden(old_test_x)).argmax(1)
                    p_new = head(model.hidden(new_task.test_x)).argmax(1)
                    acc_old = float((p_old == kidx[old_key]).float().mean())
                    acc_new = float((p_new == kidx[new_key]).float().mean())
                version_acc = 0.5 * (acc_old + acc_new)
                n_keys = 2
            # digit consistency with actual counts
            if mode == "session":
                consistent = (model._last_session_modified == n_mod)
            elif mode == "cumulative":
                consistent = (model.total_mods > old_cum_digit[i0])
            else:
                consistent = all(model.n_mods[i] > old_mods[i] for i in model.marked_ids(0))
            out[str(seed)][mode] = dict(
                old_key=old_key, new_key=new_key, collision=collision,
                version_acc=version_acc, n_keys=n_keys, consistent=consistent,
                old_test_acc=model.task_accuracy(tasks[0]),
                new_test_acc=model.task_accuracy(new_task),
            )
            print(f"[keys] seed={seed} mode={mode:10s} old={old_key} new={new_key} "
                  f"collision={collision} version_acc={version_acc:.3f}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="all")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--out", default="../mesures")
    args = ap.parse_args()
    torch.set_num_threads(1)
    os.makedirs(args.out, exist_ok=True)
    exps = {
        "first_neuron": exp_first_neuron,
        "routing_layer": exp_routing_layer,
        "neighbors": exp_neighbors,
        "keys": exp_keys,
    }
    names = list(exps) if args.exp == "all" else [args.exp]
    for name in names:
        t0 = time.perf_counter()
        res = exps[name](args.seeds)
        wall = time.perf_counter() - t0
        path = os.path.join(args.out, f"{name}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(dict(experiment=name, seeds=args.seeds, wall_sec=wall,
                           rss_mb=rss_mb(), results=res), f, indent=2)
        print(f"== {name}: {wall:.1f}s -> {path}")


if __name__ == "__main__":
    main()
