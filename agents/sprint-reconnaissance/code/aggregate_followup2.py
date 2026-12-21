"""Aggregate follow-up 2: versions heads and confidence gate."""
import json
import os
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
MES = os.path.join(HERE, "..", "mesures")
REPS = ["linear_hidden", "mlp_hidden", "linear_input", "linear_input_hidden",
        "knn_hidden", "knn_input_hidden"]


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
        v = load(f"versions_{bench}")
        seeds = sorted(v)
        out[f"versions_{bench}"] = {"seeds": len(seeds), "heads": {}}
        for rep in REPS:
            xs = [v[s][rep] for s in seeds]
            out[f"versions_{bench}"]["heads"][rep] = dict(mean=mean(xs), sd=sd(xs))
        out[f"versions_{bench}"]["chance"] = 1.0 / 10
        gv = load(f"gate_versions_{bench}")
        gseeds = sorted(gv)
        out[f"gate_versions_{bench}"] = {
            "seeds": len(gseeds), "reps": {}}
        for rep in REPS:
            d = {}
            for key in ["gate_prec50", "gate_prec80", "gate_prec95"]:
                d[key] = {
                    "tau": mean([gv[s][rep][key]["tau"] for s in gseeds]),
                    "abstention": mean([gv[s][rep][key]["abstention"] for s in gseeds]),
                    "accepted_acc": mean([gv[s][rep][key]["accepted_acc"] for s in gseeds]),
                    "gated_acc": mean([gv[s][rep][key]["gated_acc"] for s in gseeds]),
                    "close_accepted_acc": mean([gv[s][rep][key]["close_accepted_acc"] for s in gseeds]),
                    "close_abstention": mean([gv[s][rep][key]["close_abstention"] for s in gseeds]),
                }
            d["key_acc_10way"] = mean([gv[s][rep]["key_acc_10way"] for s in gseeds])
            out[f"gate_versions_{bench}"]["reps"][rep] = d
    gt = load("gate_tasks")
    gs = sorted(gt)
    out["gate_tasks"] = {"seeds": len(gs)}
    for k in ["tau", "abstention", "router_global", "key_global", "gated_global",
              "router_pair01", "key_pair01", "gated_pair01"]:
        out["gate_tasks"][k] = mean([gt[s][k] for s in gs])

    with open(os.path.join(MES, "synthese_followup2.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    for bench in ["normal", "hard"]:
        print(f"== versions {bench} (3 seeds, 10 versions, chance 0.10)")
        for rep in REPS:
            d = out[f"versions_{bench}"]["heads"][rep]
            print(f"  {rep:20s} {d['mean']:.3f}±{d['sd']:.3f}")
        g = out[f"gate_versions_{bench}"]["reps"]["mlp_hidden"]
        print(f"  gate mlp_hidden key10={g['key_acc_10way']:.3f} "
              f"prec50: abst={g['gate_prec50']['abstention']:.3f} acc={g['gate_prec50']['accepted_acc']:.3f} "
              f"| prec80: abst={g['gate_prec80']['abstention']:.3f} acc={g['gate_prec80']['accepted_acc']:.3f} "
              f"gated={g['gate_prec80']['gated_acc']:.3f} close={g['gate_prec80']['close_accepted_acc']:.3f}/"
              f"{g['gate_prec80']['close_abstention']:.3f} "
              f"| prec95: abst={g['gate_prec95']['abstention']:.3f}")
    print("== gate tasks (3 seeds)")
    print("  " + " ".join(f"{k}={out['gate_tasks'][k]:.3f}" for k in
          ["tau", "abstention", "router_global", "key_global", "gated_global",
           "router_pair01", "key_pair01", "gated_pair01"]))


if __name__ == "__main__":
    main()
