"""Aggregate suivi 5 : matrice versions x ws, variantes de changement, tete 2 etages."""
import json
import os
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
MES = os.path.join(HERE, "..", "mesures")


def load(name):
    with open(os.path.join(MES, f"{name}.json"), encoding="utf-8") as f:
        return json.load(f)["results"]


def mean(xs):
    return statistics.mean(xs)


def sd(xs):
    return statistics.stdev(xs) if len(xs) > 1 else 0.0


def agg_matrix(bench):
    out = {"seeds": 3, "cells": {}}
    for ws in [16, 32, 64]:
        d = load(f"matrix_{bench}_ws{ws}")
        seeds = sorted(d)
        for n in [3, 5, 10]:
            key = f"ws{ws}_n{n}"
            ver = [d[s][key]["version_acc"] for s in seeds]
            task = [d[s][key]["task_acc_mean"] for s in seeds]
            kg = [d[s][key]["key_global"] for s in seeds]
            out["cells"][key] = dict(
                ws=ws, n_versions=n, h=d[seeds[0]][key]["h"],
                params=d[seeds[0]][key]["params"],
                chance=1.0 / n,
                version_mean=mean(ver), version_sd=sd(ver),
                above_chance=mean(ver) - 1.0 / n,
                task_mean=mean(task), task_sd=sd(task),
                key_mean=mean(kg), key_sd=sd(kg))
    return out


def agg_variants(bench):
    d = load(f"variants_{bench}")
    seeds = sorted(d)
    out = {"seeds": len(seeds), "kinds": {}}
    for kind in ["single_shift", "multi_dir", "block"]:
        entry = {}
        for k in ["version_acc", "task_acc_mean", "key_global"]:
            xs = [d[s][kind][k] for s in seeds]
            entry[k] = dict(mean=mean(xs), sd=sd(xs))
        entry["delta_vs_shift"] = mean(
            [d[s][kind]["version_acc"] - d[s]["single_shift"]["version_acc"] for s in seeds])
        entry["seeds_better"] = sum(
            d[s][kind]["version_acc"] > d[s]["single_shift"]["version_acc"] for s in seeds)
        out["kinds"][kind] = entry
    return out


def agg_head2(bench):
    d = load(f"head2_{bench}")
    seeds = sorted(d)
    out = {"seeds": len(seeds), "heads": {}}
    for h in ["mlp1_64", "mlp2_128_64"]:
        xs = [d[s][h] for s in seeds]
        out["heads"][h] = dict(mean=mean(xs), sd=sd(xs))
    out["delta"] = mean([d[s]["mlp2_128_64"] - d[s]["mlp1_64"] for s in seeds])
    out["seeds_better"] = sum(d[s]["mlp2_128_64"] > d[s]["mlp1_64"] for s in seeds)
    return out


def main():
    out = {}
    for bench in ["normal", "hard"]:
        out[f"matrix_{bench}"] = agg_matrix(bench)
        out[f"variants_{bench}"] = agg_variants(bench)
        out[f"head2_{bench}"] = agg_head2(bench)
    with open(os.path.join(MES, "synthese_followup5.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    for bench in ["normal", "hard"]:
        print(f"== matrix {bench} (3 seeds)")
        for ws in [16, 32, 64]:
            row = out[f"matrix_{bench}"]["cells"]
            print(f"  ws={ws:2d} " + " | ".join(
                f"n{n}: {row[f'ws{ws}_n{n}']['version_mean']:.3f}±"
                f"{row[f'ws{ws}_n{n}']['version_sd']:.3f} "
                f"(+{row[f'ws{ws}_n{n}']['above_chance']:.2f})"
                for n in [3, 5, 10]))
        print(f"  tasks/key at n=10: " + " | ".join(
            f"ws{ws}: task={out[f'matrix_{bench}']['cells'][f'ws{ws}_n10']['task_mean']:.3f} "
            f"key={out[f'matrix_{bench}']['cells'][f'ws{ws}_n10']['key_mean']:.3f}"
            for ws in [16, 32, 64]))
        v = out[f"variants_{bench}"]
        print(f"== variants {bench} (ws32)")
        for kind in ["single_shift", "multi_dir", "block"]:
            d = v["kinds"][kind]
            print(f"  {kind:12s} ver={d['version_acc']['mean']:.3f}±{d['version_acc']['sd']:.3f} "
                  f"task={d['task_acc_mean']['mean']:.3f} key={d['key_global']['mean']:.3f} "
                  f"dver={d['delta_vs_shift']:+.3f} ({d['seeds_better']}/3)")
        h = out[f"head2_{bench}"]
        print(f"== head2 {bench} (ws32)")
        for k in ["mlp1_64", "mlp2_128_64"]:
            print(f"  {k:12s} {h['heads'][k]['mean']:.3f}±{h['heads'][k]['sd']:.3f}")
        print(f"  delta={h['delta']:+.3f} ({h['seeds_better']}/3)")


if __name__ == "__main__":
    main()
