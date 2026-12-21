"""Aggregate the sprint JSON files into a compact synthesis (means, paired deltas)."""
import json
import os
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
MES = os.path.join(HERE, "..", "mesures")


def load(name):
    with open(os.path.join(MES, f"{name}.json"), encoding="utf-8") as f:
        return json.load(f)


def mean(xs):
    return statistics.mean(xs)


def sd(xs):
    return statistics.stdev(xs) if len(xs) > 1 else 0.0


def main():
    seeds = ["0", "1", "2"]
    out = {}

    fn = load("first_neuron")["results"]
    rules = ["id", "random", "align_mean", "align_act"]
    out["first_neuron"] = {}
    for r in rules:
        accs = [fn[s][r]["task_acc"] for s in seeds]
        rout = [fn[s][r]["router"]["global_acc"] for s in seeds]
        pair = [fn[s][r]["router"]["pair01_acc"] for s in seeds]
        pur = [mean(list(fn[s][r]["tag_purity"].values())) for s in seeds]
        delta = [fn[s][r]["task_acc"] - fn[s]["id"]["task_acc"] for s in seeds]
        out["first_neuron"][r] = dict(
            task_acc_mean=mean(accs), task_acc_sd=sd(accs),
            router_mean=mean(rout), router_sd=sd(rout),
            pair01_mean=mean(pair), pair01_sd=sd(pair),
            purity_mean=mean(pur), purity_sd=sd(pur),
            delta_vs_id_mean=mean(delta), seeds_better_task_acc=sum(d > 0 for d in delta))

    rl = load("routing_layer")["results"]
    out["routing_layer"] = {}
    for arm in ["router_only", "recon_only", "router_plus_recon"]:
        g = [rl[s][arm]["global_acc"] for s in seeds]
        p = [rl[s][arm]["pair01_acc"] for s in seeds]
        out["routing_layer"][arm] = dict(
            global_mean=mean(g), global_sd=sd(g), pair01_mean=mean(p), pair01_sd=sd(p))
    out["routing_layer"]["recon_key_acc_mean"] = mean(
        [rl[s]["recon_key_acc"] for s in seeds])
    out["routing_layer"]["delta_recon_minus_router"] = mean(
        [rl[s]["recon_only"]["global_acc"] - rl[s]["router_only"]["global_acc"] for s in seeds])
    out["routing_layer"]["delta_recon_minus_router_pair01"] = mean(
        [rl[s]["recon_only"]["pair01_acc"] - rl[s]["router_only"]["pair01_acc"] for s in seeds])

    nb = load("neighbors")["results"]
    configs = list(nb["0"].keys())
    out["neighbors"] = {}
    for c in configs:
        allv = [nb[s][c]["acc_all"] for s in seeds]
        lastv = [nb[s][c]["acc_last"] for s in seeds]
        delta = [nb[s][c]["acc_all"] - nb[s]["off"]["acc_all"] for s in seeds]
        out["neighbors"][c] = dict(
            all_mean=mean(allv), all_sd=sd(allv),
            last_mean=mean(lastv), last_sd=sd(lastv),
            delta_vs_off_mean=mean(delta), seeds_better=sum(d > 0 for d in delta),
            k_win=nb["0"][c]["k_win"])

    ky = load("keys")["results"]
    out["keys"] = {}
    for mode in ["session", "cumulative", "neuron"]:
        out["keys"][mode] = dict(
            collisions=sum(1 for s in seeds if ky[s][mode]["collision"]),
            version_acc_mean=mean([ky[s][mode]["version_acc"] for s in seeds]),
            version_acc_sd=sd([ky[s][mode]["version_acc"] for s in seeds]),
            old_test_acc_mean=mean([ky[s][mode]["old_test_acc"] for s in seeds]),
            new_test_acc_mean=mean([ky[s][mode]["new_test_acc"] for s in seeds]),
            consistent_all=all(ky[s][mode]["consistent"] for s in seeds))

    walls = {n: load(n)["wall_sec"] for n in
             ["first_neuron", "routing_layer", "neighbors", "keys"]}
    rss = {n: load(n)["rss_mb"] for n in walls}
    out["cost"] = dict(wall_sec=walls, rss_mb=rss,
                       total_wall_sec=sum(walls.values()))

    with open(os.path.join(MES, "synthese.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print("== first_neuron (3 seeds)")
    for r in rules:
        d = out["first_neuron"][r]
        print(f"  {r:10s} acc={d['task_acc_mean']:.3f}±{d['task_acc_sd']:.3f} "
              f"router={d['router_mean']:.3f} pair01={d['pair01_mean']:.3f} "
              f"purity={d['purity_mean']:.3f} delta_id={d['delta_vs_id_mean']:+.3f} "
              f"better={d['seeds_better_task_acc']}/3")
    print("== routing_layer (3 seeds)")
    for arm in ["router_only", "recon_only", "router_plus_recon"]:
        d = out["routing_layer"][arm]
        print(f"  {arm:18s} global={d['global_mean']:.3f}±{d['global_sd']:.3f} "
              f"pair01={d['pair01_mean']:.3f}±{d['pair01_sd']:.3f}")
    print(f"  key_acc={out['routing_layer']['recon_key_acc_mean']:.3f} "
          f"delta_global={out['routing_layer']['delta_recon_minus_router']:+.3f}")
    print("== neighbors (3 seeds)")
    for c in configs:
        d = out["neighbors"][c]
        print(f"  {c:9s} all={d['all_mean']:.3f}±{d['all_sd']:.3f} "
              f"last={d['last_mean']:.3f} delta_off={d['delta_vs_off_mean']:+.3f} "
              f"better={d['seeds_better']}/3")
    print("== keys (3 seeds)")
    for m in ["session", "cumulative", "neuron"]:
        d = out["keys"][m]
        print(f"  {m:10s} collisions={d['collisions']}/3 "
              f"version_acc={d['version_acc_mean']:.3f}±{d['version_acc_sd']:.3f} "
              f"old_acc={d['old_test_acc_mean']:.3f} new_acc={d['new_test_acc_mean']:.3f}")
    print("== cost", walls, "total", round(out["cost"]["total_wall_sec"], 1), "s")


if __name__ == "__main__":
    main()
