"""Aggregate suivi 3 : portes non-softmax, separation, capacite."""
import json
import os
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
MES = os.path.join(HERE, "..", "mesures")
SIGS = ["softmax_max", "margin_prob", "margin_logit", "max_logit", "neg_entropy",
        "ensemble_max_prob", "ensemble_vote"]
COVS = ["1.0", "0.75", "0.5", "0.25", "0.1"]


def load(name):
    with open(os.path.join(MES, f"{name}.json"), encoding="utf-8") as f:
        return json.load(f)["results"]


def mean(xs):
    return statistics.mean(xs)


def sd(xs):
    return statistics.stdev(xs) if len(xs) > 1 else 0.0


def agg_gates(bench):
    g = load(f"gates_{bench}")
    seeds = sorted(g)
    out = {"seeds": len(seeds), "plain_acc": mean([g[s]["plain_acc"] for s in seeds]),
           "ensemble_acc": mean([g[s]["ensemble_acc"] for s in seeds]), "signals": {}}
    for sig in SIGS:
        out["signals"][sig] = {}
        for cov in COVS:
            out["signals"][sig][cov] = dict(
                abstention=mean([g[s][sig][cov]["abstention"] for s in seeds]),
                accepted_acc=mean([g[s][sig][cov]["accepted_acc"] for s in seeds]),
                gated_acc=mean([g[s][sig][cov]["gated_acc"] for s in seeds]),
            )
    return out


def agg_sep(bench):
    d = load(f"sep_{bench}")
    seeds = sorted(d)
    out = {"seeds": len(seeds), "modes": {}}
    for mode in ["base", "aux_ce", "contrastive"]:
        entry = {}
        for k in ["version_acc", "version_acc_l2", "version_acc_zscore",
                  "task_acc_mean", "key_global"]:
            xs = [d[s][mode][k] for s in seeds]
            entry[k] = dict(mean=mean(xs), sd=sd(xs))
        entry["delta_version_vs_base"] = mean(
            [d[s][mode]["version_acc"] - d[s]["base"]["version_acc"] for s in seeds])
        entry["seeds_better_version"] = sum(
            d[s][mode]["version_acc"] > d[s]["base"]["version_acc"] for s in seeds)
        out["modes"][mode] = entry
    return out


def agg_capacity(bench):
    d = load(f"capacity_{bench}")
    seeds = sorted(d)
    out = {"seeds": len(seeds), "models": {}}
    keys = ["h64_ws8", "h256_ws8", "h256_ws32"]
    for m in keys:
        entry = {}
        for k in ["version_acc", "version_acc_l2", "task_acc_mean", "key_global"]:
            xs = [d[s][m][k] for s in seeds]
            entry[k] = dict(mean=mean(xs), sd=sd(xs))
        out["models"][m] = entry
    for m in keys[1:]:
        out[f"delta_{m}_vs_h64_ws8"] = dict(
            version=mean([d[s][m]["version_acc"] - d[s]["h64_ws8"]["version_acc"] for s in seeds]),
            better=sum(d[s][m]["version_acc"] > d[s]["h64_ws8"]["version_acc"] for s in seeds),
            task=mean([d[s][m]["task_acc_mean"] - d[s]["h64_ws8"]["task_acc_mean"] for s in seeds]))
    return out


def agg_wsgrid(bench):
    d = load(f"wsgrid_{bench}")
    seeds = sorted(d)
    out = {"seeds": len(seeds), "grid": {}}
    for ws in ["ws8", "ws16", "ws32", "ws64"]:
        ver = [d[s][ws]["version_acc"] for s in seeds]
        task = [d[s][ws]["task_acc_mean"] for s in seeds]
        key = [d[s][ws]["key_global"] for s in seeds]
        out["grid"][ws] = dict(
            h=d[seeds[0]][ws]["h"], params=d[seeds[0]][ws]["params"],
            active_core=d[seeds[0]][ws]["active_core"],
            version_mean=mean(ver), version_sd=sd(ver),
            task_mean=mean(task), task_sd=sd(task),
            key_mean=mean(key), key_sd=sd(key))
    return out


def main():
    out = {}
    for bench in ["normal", "hard"]:
        out[f"gates_{bench}"] = agg_gates(bench)
        out[f"sep_{bench}"] = agg_sep(bench)
        out[f"capacity_{bench}"] = agg_capacity(bench)
        out[f"wsgrid_{bench}"] = agg_wsgrid(bench)
    with open(os.path.join(MES, "synthese_followup3.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    for bench in ["normal", "hard"]:
        g = out[f"gates_{bench}"]
        print(f"== gates {bench} plain={g['plain_acc']:.3f} ensemble={g['ensemble_acc']:.3f}")
        for sig in SIGS:
            c = g["signals"][sig]
            print(f"  {sig:17s} " + " ".join(
                f"@{cov}:{c[cov]['accepted_acc']:.3f}/{c[cov]['abstention']:.2f}"
                for cov in ["1.0", "0.5", "0.25"]) +
                f" gated@.5={c['0.5']['gated_acc']:.3f}")
        s = out[f"sep_{bench}"]
        print(f"== sep {bench}")
        for mode in ["base", "aux_ce", "contrastive"]:
            d = s["modes"][mode]
            print(f"  {mode:11s} ver={d['version_acc']['mean']:.3f}±{d['version_acc']['sd']:.3f} "
                  f"verL2={d['version_acc_l2']['mean']:.3f} "
                  f"verZ={d['version_acc_zscore']['mean']:.3f} "
                  f"task={d['task_acc_mean']['mean']:.3f}±{d['task_acc_mean']['sd']:.3f} "
                  f"key={d['key_global']['mean']:.3f} "
                  f"dver={d['delta_version_vs_base']:+.3f} ({d['seeds_better_version']}/3)")
        c = out[f"capacity_{bench}"]
        print(f"== capacity {bench}")
        for m in ["h64_ws8", "h256_ws8", "h256_ws32"]:
            d = c["models"][m]
            print(f"  {m:10s} ver={d['version_acc']['mean']:.3f}±{d['version_acc']['sd']:.3f} "
                  f"verL2={d['version_acc_l2']['mean']:.3f} "
                  f"task={d['task_acc_mean']['mean']:.3f}±{d['task_acc_mean']['sd']:.3f} "
                  f"key={d['key_global']['mean']:.3f}")
        for m in ["h256_ws8", "h256_ws32"]:
            dm = c[f"delta_{m}_vs_h64_ws8"]
            print(f"  delta {m}-h64_ws8: ver={dm['version']:+.3f} ({dm['better']}/3) "
                  f"task={dm['task']:+.3f}")
            w = out[f"wsgrid_{bench}"]
            print(f"== wsgrid {bench}")
            for ws in ["ws8", "ws16", "ws32", "ws64"]:
                g = w["grid"][ws]
                print(f"  {ws:4s} h={g['h']:3d} params={g['params']:5d} ver={g['version_mean']:.3f}±{g['version_sd']:.3f} "
                      f"task={g['task_mean']:.3f}±{g['task_sd']:.3f} key={g['key_mean']:.3f}")


if __name__ == "__main__":
    main()
