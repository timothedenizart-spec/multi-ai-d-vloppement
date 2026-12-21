"""Aggregate suivi 6 : croisement ws64 x multi_dir et representation dediee."""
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


def main():
    out = {}
    for bench in ["normal", "hard"]:
        c = load(f"cross_{bench}")
        seeds = sorted(c)
        entry = {"seeds": len(seeds), "kinds": {}}
        for kind in ["single_shift", "multi_dir"]:
            ver = [c[s][kind]["version_acc"] for s in seeds]
            task = [c[s][kind]["task_acc_mean"] for s in seeds]
            key = [c[s][kind]["key_global"] for s in seeds]
            entry["kinds"][kind] = dict(
                version_mean=mean(ver), version_sd=sd(ver),
                task_mean=mean(task), key_mean=mean(key),
                h=c[seeds[0]][kind]["h"], params=c[seeds[0]][kind]["params"])
        entry["delta_version"] = mean(
            [c[s]["multi_dir"]["version_acc"] - c[s]["single_shift"]["version_acc"]
             for s in seeds])
        entry["seeds_better"] = sum(
            c[s]["multi_dir"]["version_acc"] > c[s]["single_shift"]["version_acc"]
            for s in seeds)
        out[f"cross_{bench}"] = entry

        r = load(f"rep_{bench}")
        rseeds = sorted(r)
        methods = ["baseline_mlp", "version_channels_logits", "version_channels_probs",
                   "fingerprint_sim", "fingerprint_sim_only"]
        rentry = {"seeds": len(rseeds), "methods": {}}
        for m in methods:
            xs = [r[s][m] for s in rseeds]
            d = dict(mean=mean(xs), sd=sd(xs))
            if m != "baseline_mlp":
                d["delta_vs_baseline"] = mean([r[s][m] - r[s]["baseline_mlp"] for s in rseeds])
                d["seeds_better"] = sum(r[s][m] > r[s]["baseline_mlp"] for s in rseeds)
            rentry["methods"][m] = d
        rentry["task_mean"] = mean([r[s]["task_acc_mean"] for s in rseeds])
        rentry["key_mean"] = mean([r[s]["key_global"] for s in rseeds])
        rentry["h"] = r[rseeds[0]]["h"]
        rentry["ws"] = r[rseeds[0]]["ws"]
        rentry["params"] = r[rseeds[0]]["params"]
        out[f"rep_{bench}"] = rentry

    with open(os.path.join(MES, "synthese_followup6.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    for bench in ["normal", "hard"]:
        c = out[f"cross_{bench}"]
        print(f"== cross {bench} (ws64, H={c['kinds']['multi_dir']['h']}, "
              f"params={c['kinds']['multi_dir']['params']})")
        for kind in ["single_shift", "multi_dir"]:
            d = c["kinds"][kind]
            print(f"  {kind:12s} ver={d['version_mean']:.3f}±{d['version_sd']:.3f} "
                  f"task={d['task_mean']:.3f} key={d['key_mean']:.3f}")
        print(f"  delta={c['delta_version']:+.3f} ({c['seeds_better']}/3)")
        r = out[f"rep_{bench}"]
        print(f"== rep {bench} (ws{r['ws']}, H={r['h']}, params={r['params']})")
        for m in ["baseline_mlp", "version_channels_logits", "version_channels_probs",
                  "fingerprint_sim", "fingerprint_sim_only"]:
            d = r["methods"][m]
            extra = "" if m == "baseline_mlp" else \
                f" d={d['delta_vs_baseline']:+.3f} ({d['seeds_better']}/3)"
            print(f"  {m:24s} {d['mean']:.3f}±{d['sd']:.3f}{extra}")
        print(f"  task={r['task_mean']:.3f} key={r['key_mean']:.3f}")


if __name__ == "__main__":
    main()
