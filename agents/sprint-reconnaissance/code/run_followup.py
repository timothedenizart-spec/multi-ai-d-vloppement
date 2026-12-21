"""Follow-up measurements: finer marking, learned fusion, cumulative digit, hard bench.

Usage: python run_followup.py --exp marking|fusion|keys10|hard|all --seeds 0 1 2 3 4
One thread, one process, synthetic tasks only, no heavy training. No machine timing
is reported (a heavy training slice runs on the PC in parallel).
"""
import argparse
import json
import os

import torch
import torch.nn.functional as F

from bench import N_TASKS, build_tasks, build_hard_tasks, shifted_variant
from recon import ReconNet, train_key_head
from run_sprint import _key_setup, recon_task_logits, train_all
from followup_lib import (eval_marking, fit_fusion, make_fusion_data, apply_fusion)


def exp_marking(seeds):
    out = {}
    strategies = ["all8", "top4", "top2", "contrast4", "weighted8", "contrast_weight8"]
    for seed in seeds:
        tasks = build_tasks(seed)
        model = train_all(tasks, "align_act", seed)
        out[str(seed)] = {}
        for st in strategies:
            r = eval_marking(model, tasks, st)
            out[str(seed)][st] = r
            print(f"[marking] seed={seed} {st:16s} router={r['router_global']:.3f} "
                  f"pair01={r['router_pair01']:.3f} vote={r['marked_vote_global']:.3f} "
                  f"pure_arg={r['purity_argmax']:.3f} task_acc={r['task_acc']:.3f}")
    return out


def exp_fusion(seeds):
    out = {}
    for seed in seeds:
        tasks = build_tasks(seed)
        model = train_all(tasks, "align_act", seed)
        head, kidx, sym_of_key, uniq = _key_setup(model, tasks, seed)
        rs_c, rl_c, y_c = make_fusion_data(model, head, sym_of_key, tasks, "train")
        rs_t, rl_t, y_t = make_fusion_data(model, head, sym_of_key, tasks, "test")
        preds = {
            "router_only": rs_t.argmax(1),
            "key_only": rl_t.argmax(1),
            "naive_sum": (rs_t + rl_t).argmax(1),
        }
        params = None
        for kind in ["scalar", "linear"]:
            fm = fit_fusion(rs_c, rl_c, y_c, kind, seed=seed)
            with torch.no_grad():
                preds[f"learned_{kind}"] = apply_fusion(fm, rs_t, rl_t).argmax(1)
            if kind == "scalar":
                params = [fm["a"], fm["b"]]
        res = {arm: _acc_block(pred, y_t) for arm, pred in preds.items()}
        res["scalar_params"] = params
        out[str(seed)] = res
        print(f"[fusion] seed={seed} " + " ".join(
            f"{a}={res[a]['global_acc']:.3f}/{res[a]['pair01_acc']:.3f}"
            for a in ["router_only", "key_only", "naive_sum", "learned_scalar", "learned_linear"])
            + f" scalar={params}")
    return out


def _acc_block(pred, y):
    global_acc = float((pred == y).float().mean())
    mask = (y == 0) | (y == 1)
    pair = float((pred[mask] == y[mask]).float().mean())
    return dict(global_acc=global_acc, pair01_acc=pair)


def exp_keys10(seeds, n_versions=10):
    out = {}
    for seed in seeds:
        tasks = build_tasks(seed)
        model = train_all(tasks, "align_act", seed)
        i0 = model.marked_ids(0)[0]
        sym = model.symbol[i0]
        versions = [tasks[0]]
        for k in range(1, n_versions):
            versions.append(shifted_variant(tasks[0], seed=200 + k, amount=0.25 * k))
        mode_keys = {m: [] for m in ["session", "cumulative", "neuron"]}
        init = {
            "session": model.keys_snapshot("session")[i0],
            "cumulative": f"{sym}-{model.cum_digit[i0]}",
            "neuron": f"{sym}-{model.n_mods[i0]}",
        }
        for m in mode_keys:
            mode_keys[m].append(init[m])
        old_mods = model.n_mods[i0]
        snaps_tr, snaps_te = [], []
        with torch.no_grad():
            snaps_tr.append(model.hidden(versions[0].train_x[:128]).clone())
            snaps_te.append(model.hidden(versions[0].test_x[:96]).clone())
        for k in range(1, n_versions):
            model.finetune_marked(versions[k], steps=120, seed=seed * 100 + k)
            i0 = model.marked_ids(0)[0]
            mode_keys["session"].append(f"{sym}-{model._last_session_modified}")
            mode_keys["cumulative"].append(f"{sym}-{model.total_mods}")
            mode_keys["neuron"].append(f"{sym}-{model.n_mods[i0]}")
            with torch.no_grad():
                snaps_tr.append(model.hidden(versions[k].train_x[:128]).clone())
                snaps_te.append(model.hidden(versions[k].test_x[:96]).clone())

        def recognize(keys):
            """Key head trained/tested on hidden snapshots taken at each version.
            A key shared by several versions maps to the earliest one."""
            uniq = sorted(set(keys))
            kidx = {k: j for j, k in enumerate(uniq)}
            first_ver = {}
            for v, k in enumerate(keys):
                first_ver.setdefault(kidx[k], v)
            Xtr = torch.cat(snaps_tr)
            Ytr = torch.cat([torch.full((128,), kidx[keys[v]], dtype=torch.long)
                             for v in range(n_versions)])
            torch.manual_seed(seed)
            head_v = torch.nn.Linear(model.h, len(uniq))
            opt = torch.optim.Adam(head_v.parameters(), lr=1e-2)
            gen = torch.Generator().manual_seed(seed + 3)
            for _ in range(300):
                ii = torch.randint(0, Xtr.shape[0], (128,), generator=gen)
                loss = F.cross_entropy(head_v(Xtr[ii]), Ytr[ii])
                opt.zero_grad()
                loss.backward()
                opt.step()
            corr = tot = 0
            with torch.no_grad():
                for v in range(n_versions):
                    pred = head_v(snaps_te[v]).argmax(1)
                    mapped = torch.tensor([first_ver[int(j)] for j in pred.tolist()])
                    corr += int((mapped == v).sum())
                    tot += pred.numel()
            return corr / tot

        # version probe with the final weights (all versions in the final feature space)
        with torch.no_grad():
            Xtr = torch.cat([model.hidden(v.train_x[:128]).detach() for v in versions])
        Ytr = torch.cat([torch.full((128,), k, dtype=torch.long) for k in range(n_versions)])
        torch.manual_seed(seed)
        probe = torch.nn.Linear(model.h, n_versions)
        opt = torch.optim.Adam(probe.parameters(), lr=1e-2)
        gen = torch.Generator().manual_seed(seed + 3)
        for _ in range(300):
            ii = torch.randint(0, Xtr.shape[0], (128,), generator=gen)
            loss = F.cross_entropy(probe(Xtr[ii]), Ytr[ii])
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            corr = tot = 0
            for k, v in enumerate(versions):
                pred = probe(model.hidden(v.test_x)).argmax(1)
                corr += int((pred == k).sum())
                tot += pred.numel()
            version_acc_final = corr / tot
        global_latest = model.task_accuracy(versions[-1])
        global_old = model.task_accuracy(versions[0])
        res = {}
        for m, keys in mode_keys.items():
            distinct = len(set(keys))
            res[m] = dict(
                keys=keys,
                distinct_keys=distinct,
                collisions=n_versions - distinct,
                unique_share=distinct / n_versions,
                version_acc_snapshot=recognize(keys),
                version_acc_final_probe=version_acc_final,
                global_latest=global_latest,
                global_old=global_old,
            )
        res["n_versions"] = n_versions
        res["total_mods"] = model.total_mods
        res["mods_increase"] = model.n_mods[i0] - old_mods
        out[str(seed)] = res
        print(f"[keys10] seed={seed} distinct session/cum/neuron="
              f"{res['session']['distinct_keys']}/{res['cumulative']['distinct_keys']}/"
              f"{res['neuron']['distinct_keys']} "
              f"ver_acc_snap={res['cumulative']['version_acc_snapshot']:.3f}/"
              f"{res['neuron']['version_acc_snapshot']:.3f} "
              f"probe_final={version_acc_final:.3f} "
              f"global_latest={global_latest:.3f} global_old={global_old:.3f}")
    return out


def exp_hard(seeds):
    out = {}
    for seed in seeds:
        tasks = build_hard_tasks(seed)
        model = train_all(tasks, "align_act", seed)
        head, kidx, sym_of_key, uniq = _key_setup(model, tasks, seed)
        with torch.no_grad():
            rs_list, rl_list, ys = [], [], []
            for t in tasks:
                rs_list.append(model.router_scores(t.test_x))
                rl_list.append(recon_task_logits(model, head, t.test_x, sym_of_key))
                ys.append(torch.full((t.test_x.shape[0],), t.idx, dtype=torch.long))
            rs, rl, y = torch.cat(rs_list), torch.cat(rl_list), torch.cat(ys)
            arms = {}
            for arm, pred in [("router_only", rs.argmax(1)),
                              ("key_only", rl.argmax(1)),
                              ("naive_sum", (rs + rl).argmax(1))]:
                arms[arm] = _acc_block(pred, y)
        mark = {}
        for st in ["all8", "top4", "contrast4"]:
            mark[st] = eval_marking(model, tasks, st)
        res = dict(
            arms=arms,
            marking={k: dict(router_global=v["router_global"],
                             purity_argmax=v["purity_argmax"],
                             task_acc=v["task_acc"]) for k, v in mark.items()},
            task_acc=mark["all8"]["task_acc"],
        )
        out[str(seed)] = res
        print(f"[hard] seed={seed} router={arms['router_only']['global_acc']:.3f} "
              f"key={arms['key_only']['global_acc']:.3f} "
              f"naive={arms['naive_sum']['global_acc']:.3f} "
              f"purity_all8={mark['all8']['purity_argmax']:.3f} "
              f"purity_top4={mark['top4']['purity_argmax']:.3f}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="all")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--out", default="../mesures")
    args = ap.parse_args()
    torch.set_num_threads(1)
    os.makedirs(args.out, exist_ok=True)
    exps = {
        "marking": (exp_marking, args.seeds),
        "fusion": (exp_fusion, args.seeds),
        "keys10": (exp_keys10, args.seeds[:3]),
        "hard": (exp_hard, args.seeds[:3]),
    }
    names = list(exps) if args.exp == "all" else [args.exp]
    for name in names:
        fn, seeds = exps[name]
        res = fn(seeds)
        path = os.path.join(args.out, f"{name}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(dict(experiment=name, seeds=list(seeds), results=res), f, indent=2)
        print(f"== {name} -> {path}")


if __name__ == "__main__":
    main()
