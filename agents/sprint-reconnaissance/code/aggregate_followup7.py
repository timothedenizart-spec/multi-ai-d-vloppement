"""Aggregate suivi 7 : croisement multi_dir x canaux de version."""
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


def summarize(d):
    seeds = sorted(d)
    out = {"seeds": len(seeds), "methods": {}}
    for m in ["baseline_mlp", "version_channels_logits", "version_channels_probs"]:
        xs = [d[s][m] for s in seeds]
        entry = dict(mean=mean(xs), sd=sd(xs))
        if m != "baseline_mlp":
            entry["delta_vs_base"] = mean([d[s][m] - d[s]["baseline_mlp"] for s in seeds])
            entry["seeds_better"] = sum(d[s][m] > d[s]["baseline_mlp"] for s in seeds)
        out["methods"][m] = entry
    out["task_mean"] = mean([d[s]["task_acc_mean"] for s in seeds])
    out["task_sd"] = sd([d[s]["task_acc_mean"] for s in seeds])
    out["key_mean"] = mean([d[s]["key_global"] for s in seeds])
    out["key_sd"] = sd([d[s]["key_global"] for s in seeds])
    out["ws"] = d[seeds[0]]["ws"]
    out["h"] = d[seeds[0]]["h"]
    out["params"] = d[seeds[0]]["params"]
    return out


def main():
    out = {}
    files = {
        "normal": "cross_rep_normal",
        "hard": "cross_rep_hard",
        "normal_draw2": "cross_rep_normal_s2",
        "hard_draw2": "cross_rep_hard_s2",
    }
    for key, fname in files.items():
        path = os.path.join(MES, fname + ".json")
        if os.path.exists(path):
            out[key] = summarize(load(fname))
    with open(os.path.join(MES, "synthese_followup7.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    for key, r in out.items():
        print(f"== cross_rep {key} (ws{r['ws']}, H={r['h']}, params={r['params']})")
        for m in ["baseline_mlp", "version_channels_logits", "version_channels_probs"]:
            d = r["methods"][m]
            extra = "" if m == "baseline_mlp" else \
                f" d={d['delta_vs_base']:+.3f} ({d['seeds_better']}/{r['seeds']})"
            print(f"  {m:24s} {d['mean']:.3f}±{d['sd']:.3f}{extra}")
        print(f"  task={r['task_mean']:.3f}±{r['task_sd']:.3f} "
              f"key={r['key_mean']:.3f}±{r['key_sd']:.3f}")


if __name__ == "__main__":
    main()
