"""Aggregate follow-up measurements (marking, fusion, keys10, hard)."""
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
    mk = load("marking")
    seeds = sorted(mk)
    strategies = list(mk[seeds[0]].keys())
    out["marking"] = {}
    for st in strategies:
        rg = [mk[s][st]["router_global"] for s in seeds]
        p1 = [mk[s][st]["router_pair01"] for s in seeds]
        vg = [mk[s][st]["marked_vote_global"] for s in seeds]
        pa = [mk[s][st]["purity_argmax"] for s in seeds]
        ta = [mk[s][st]["task_acc"] for s in seeds]
        dr = [mk[s][st]["router_global"] - mk[s]["all8"]["router_global"] for s in seeds]
        dp = [mk[s][st]["purity_argmax"] - mk[s]["all8"]["purity_argmax"] for s in seeds]
        out["marking"][st] = dict(
            n=len(seeds),
            router_mean=mean(rg), router_sd=sd(rg),
            pair01_mean=mean(p1), pair01_sd=sd(p1),
            vote_mean=mean(vg), vote_sd=sd(vg),
            purity_mean=mean(pa), purity_sd=sd(pa),
            task_acc_mean=mean(ta), task_acc_sd=sd(ta),
            delta_router_vs_all8=mean(dr), seeds_better_router=sum(d > 0 for d in dr),
            delta_purity_vs_all8=mean(dp), seeds_better_purity=sum(d > 0 for d in dp),
        )

    fu = load("fusion")
    fseeds = sorted(fu)
    out["fusion"] = {}
    arms = ["router_only", "key_only", "naive_sum", "learned_scalar", "learned_linear"]
    for a in arms:
        g = [fu[s][a]["global_acc"] for s in fseeds]
        p = [fu[s][a]["pair01_acc"] for s in fseeds]
        out["fusion"][a] = dict(n=len(fseeds), global_mean=mean(g), global_sd=sd(g),
                                pair01_mean=mean(p), pair01_sd=sd(p))
    out["fusion"]["delta_learned_scalar_vs_key_global"] = mean(
        [fu[s]["learned_scalar"]["global_acc"] - fu[s]["key_only"]["global_acc"] for s in fseeds])
    out["fusion"]["delta_learned_linear_vs_key_global"] = mean(
        [fu[s]["learned_linear"]["global_acc"] - fu[s]["key_only"]["global_acc"] for s in fseeds])
    out["fusion"]["delta_learned_pair01_vs_key"] = dict(
        scalar=mean([fu[s]["learned_scalar"]["pair01_acc"] - fu[s]["key_only"]["pair01_acc"] for s in fseeds]),
        linear=mean([fu[s]["learned_linear"]["pair01_acc"] - fu[s]["key_only"]["pair01_acc"] for s in fseeds]))
    out["fusion"]["scalar_params_mean"] = [
        mean([fu[s]["scalar_params"][0] for s in fseeds]),
        mean([fu[s]["scalar_params"][1] for s in fseeds])]

    k10 = load("keys10")
    kseeds = sorted(k10)
    out["keys10"] = {"n_versions": k10[kseeds[0]]["n_versions"], "seeds": len(kseeds)}
    for m in ["session", "cumulative", "neuron"]:
        out["keys10"][m] = dict(
            distinct_mean=mean([k10[s][m]["distinct_keys"] for s in kseeds]),
            collisions_mean=mean([k10[s][m]["collisions"] for s in kseeds]),
            unique_share_mean=mean([k10[s][m]["unique_share"] for s in kseeds]),
            version_acc_snapshot_mean=mean([k10[s][m]["version_acc_snapshot"] for s in kseeds]),
            version_acc_snapshot_sd=sd([k10[s][m]["version_acc_snapshot"] for s in kseeds]),
            version_acc_final_probe_mean=mean([k10[s][m]["version_acc_final_probe"] for s in kseeds]),
            global_latest_mean=mean([k10[s][m]["global_latest"] for s in kseeds]),
            global_old_mean=mean([k10[s][m]["global_old"] for s in kseeds]),
        )

    hd = load("hard")
    hseeds = sorted(hd)
    out["hard"] = {"seeds": len(hseeds), "arms": {}, "marking": {}}
    for a in ["router_only", "key_only", "naive_sum"]:
        g = [hd[s]["arms"][a]["global_acc"] for s in hseeds]
        p = [hd[s]["arms"][a]["pair01_acc"] for s in hseeds]
        out["hard"]["arms"][a] = dict(global_mean=mean(g), global_sd=sd(g),
                                      pair01_mean=mean(p), pair01_sd=sd(p))
    for st in ["all8", "top4", "contrast4"]:
        out["hard"]["marking"][st] = dict(
            router_mean=mean([hd[s]["marking"][st]["router_global"] for s in hseeds]),
            purity_mean=mean([hd[s]["marking"][st]["purity_argmax"] for s in hseeds]),
            task_acc_mean=mean([hd[s]["marking"][st]["task_acc"] for s in hseeds]))

    with open(os.path.join(MES, "synthese_followup.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print("== marking (5 seeds)")
    for st in strategies:
        d = out["marking"][st]
        print(f"  {st:16s} router={d['router_mean']:.3f}±{d['router_sd']:.3f} "
              f"pair01={d['pair01_mean']:.3f} vote={d['vote_mean']:.3f} "
              f"purity={d['purity_mean']:.3f}±{d['purity_sd']:.3f} "
              f"task={d['task_acc_mean']:.3f} d_router={d['delta_router_vs_all8']:+.3f} "
              f"({d['seeds_better_router']}/5) d_pur={d['delta_purity_vs_all8']:+.3f} "
              f"({d['seeds_better_purity']}/5)")
    print("== fusion (5 seeds)")
    for a in arms:
        d = out["fusion"][a]
        print(f"  {a:15s} global={d['global_mean']:.3f}±{d['global_sd']:.3f} "
              f"pair01={d['pair01_mean']:.3f}±{d['pair01_sd']:.3f}")
    print(f"  delta vs key global: scalar={out['fusion']['delta_learned_scalar_vs_key_global']:+.3f} "
          f"linear={out['fusion']['delta_learned_linear_vs_key_global']:+.3f}; "
          f"pair01={out['fusion']['delta_learned_pair01_vs_key']}; "
          f"params={out['fusion']['scalar_params_mean']}")
    print("== keys10 (10 versions, 3 seeds)")
    for m in ["session", "cumulative", "neuron"]:
        d = out["keys10"][m]
        print(f"  {m:10s} distinct={d['distinct_mean']:.1f}/10 collisions={d['collisions_mean']:.1f} "
              f"snap_acc={d['version_acc_snapshot_mean']:.3f}±{d['version_acc_snapshot_sd']:.3f} "
              f"final_probe={d['version_acc_final_probe_mean']:.3f} "
              f"latest={d['global_latest_mean']:.3f} old={d['global_old_mean']:.3f}")
    print("== hard (3 seeds)")
    for a in ["router_only", "key_only", "naive_sum"]:
        d = out["hard"]["arms"][a]
        print(f"  {a:12s} global={d['global_mean']:.3f}±{d['global_sd']:.3f} pair01={d['pair01_mean']:.3f}")
    for st in ["all8", "top4", "contrast4"]:
        d = out["hard"]["marking"][st]
        print(f"  marking {st:10s} router={d['router_mean']:.3f} purity={d['purity_mean']:.3f} "
              f"task={d['task_acc_mean']:.3f}")


if __name__ == "__main__":
    main()
