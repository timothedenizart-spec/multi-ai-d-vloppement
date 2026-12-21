"""Aggregate suivi 8 : 10 graines et ordres de taches."""
import json
import os
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
MES = os.path.join(HERE, "..", "mesures")


def load(name):
    with open(os.path.join(MES, name + ".json"), encoding="utf-8") as f:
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
        e = dict(mean=mean(xs), sd=sd(xs), min=min(xs), max=max(xs))
        if m != "baseline_mlp":
            e["delta_mean"] = mean([d[s][m] - d[s]["baseline_mlp"] for s in seeds])
            e["seeds_better"] = sum(d[s][m] > d[s]["baseline_mlp"] for s in seeds)
        out["methods"][m] = e
    out["task_mean"] = mean([d[s]["task_acc_mean"] for s in seeds])
    out["task_sd"] = sd([d[s]["task_acc_mean"] for s in seeds])
    out["key_mean"] = mean([d[s]["key_global"] for s in seeds])
    out["key_sd"] = sd([d[s]["key_global"] for s in seeds])
    return out


def main():
    files = ["cross_rep_normal_n10", "cross_rep_hard_n10",
             "cross_rep_normal", "cross_rep_hard",
             "cross_rep_normal_o_perm1", "cross_rep_normal_o_reverse",
             "cross_rep_hard_o_perm1", "cross_rep_hard_o_reverse"]
    out = {}
    for f in files:
        if os.path.exists(os.path.join(MES, f + ".json")):
            out[f] = summarize(load(f))
    with open(os.path.join(MES, "synthese_followup8.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    for key, r in out.items():
        b = r["methods"]["baseline_mlp"]
        c = r["methods"]["version_channels_logits"]
        print(f"== {key} ({r['seeds']} seeds) base={b['mean']:.3f}±{b['sd']:.3f} "
              f"chan_log={c['mean']:.3f}±{c['sd']:.3f} "
              f"delta={c['delta_mean']:+.3f} better={c['seeds_better']}/{r['seeds']} "
              f"min/max={c['min']:.3f}/{c['max']:.3f} "
              f"task={r['task_mean']:.3f} key={r['key_mean']:.3f}")


if __name__ == "__main__":
    main()
