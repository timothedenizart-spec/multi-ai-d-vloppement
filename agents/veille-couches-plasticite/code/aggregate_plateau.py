"""Aggregate plateau measurements: adapter replacement, 10-version heads, calibration."""
from __future__ import annotations

import json
import os
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
MES = os.path.join(HERE, "..", "mesures")

ARMS = ["ctrl", "dense", "moe", "pkm", "pkm_cos"]
HEADS = ["linear_hidden", "mlp_hidden", "ridge_hidden", "ridge_rff256", "ridge_rff512"]
METHODS = ["raw", "temp_global", "temp_norm", "temp_margin", "platt_global", "risk_platt10"]
BENCHES = ["normal", "hard"]


def load(name):
    with open(os.path.join(MES, name), encoding="utf-8") as f:
        return json.load(f)


def mean(xs):
    return statistics.mean(xs) if xs else float("nan")


def sd(xs):
    return statistics.stdev(xs) if len(xs) > 1 else 0.0


def main():
    syn = {}

    # ---------------- Adapters ----------------
    ad = {}
    for arm in ARMS:
        path = os.path.join(MES, f"plateau_adapter_{arm}.json")
        if not os.path.exists(path):
            continue
        d = load(f"plateau_adapter_{arm}.json")
        r = d["results"]
        seeds = sorted(r)
        ad[arm] = dict(
            seeds=len(seeds),
            params=r[seeds[0]]["adapter_params"],
            macs_per_token=r[seeds[0]]["adapter_macs_per_token"],
            task_acc_full=mean([r[s]["task_acc_full"] for s in seeds]),
            task_acc_full_sd=sd([r[s]["task_acc_full"] for s in seeds]),
            pair01_full=mean([r[s]["pair01_full"] for s in seeds]),
            task_acc_marked=mean([r[s]["task_acc_marked"] for s in seeds]),
            router_global=mean([r[s]["router"]["global_acc"] for s in seeds]),
            router_pair01=mean([r[s]["router"]["pair01_acc"] for s in seeds]),
            purity=mean([r[s]["purity"] for s in seeds]),
            per_seed_full={s: r[s]["task_acc_full"] for s in seeds},
        )
        if arm in ("moe",):
            ad[arm].update(
                used_experts=[r[s]["routing"]["used_experts"] for s in seeds],
                dead_experts=[r[s]["routing"]["dead_experts_lt_0p5pct"] for s in seeds],
                max_expert_load=mean([r[s]["routing"]["max_expert_load"] for s in seeds]),
                load_norm_entropy=mean([r[s]["routing"]["load_norm_entropy"] for s in seeds]),
                per_task_top1_experts={s: r[s]["routing"]["per_task_top1_experts"] for s in seeds},
            )
        if arm in ("pkm", "pkm_cos"):
            ad[arm].update(
                used_top1_slots=[r[s]["routing"]["used_top1_slots"] for s in seeds],
                used_top1_share=mean([r[s]["routing"]["used_top1_share"] for s in seeds]),
                used_slots_any_topk=mean([r[s]["routing"]["used_slots_any_topk"] for s in seeds]),
                max_slot_load=mean([r[s]["routing"]["max_slot_load"] for s in seeds]),
                load_norm_entropy=mean([r[s]["routing"]["load_norm_entropy"] for s in seeds]),
            )
    syn["adapters"] = ad

    # Paired deltas vs dense and ctrl
    deltas = {}
    for base in ["dense", "ctrl"]:
        if base not in ad:
            continue
        for arm in ARMS:
            if arm not in ad or arm == base:
                continue
            common = sorted(set(ad[arm]["per_seed_full"]) & set(ad[base]["per_seed_full"]))
            d = [ad[arm]["per_seed_full"][s] - ad[base]["per_seed_full"][s] for s in common]
            deltas[f"{arm}_vs_{base}"] = dict(
                mean=mean(d), wins=sum(x > 0 for x in d), n=len(d), per_seed=d)
    syn["adapter_deltas_full_acc"] = deltas

    # ---------------- Versions 10-way + calibration ----------------
    ver = {}
    for bench in BENCHES:
        d = load(f"plateau_versions_{bench}.json")
        r = d["results"]
        seeds = sorted(r)
        heads = {}
        for h in HEADS:
            vals = [r[s]["heads"][h]["acc"] for s in seeds]
            heads[h] = dict(
                acc=mean(vals), sd=sd(vals), per_seed=vals,
                mean_abs_err=mean([r[s]["heads"][h]["mean_abs_err"] for s in seeds]),
                adj1_acc=mean([r[s]["heads"][h]["adj1_acc"] for s in seeds]),
            )
        pairs_heads = {}
        for a, b in [("mlp_hidden", "ridge_rff512"), ("ridge_rff512", "ridge_hidden"),
                     ("mlp_hidden", "linear_hidden")]:
            ds = [r[s]["heads"][a]["acc"] - r[s]["heads"][b]["acc"] for s in seeds]
            pairs_heads[f"{a}_minus_{b}"] = dict(mean=mean(ds), sd=sd(ds),
                                                 wins=sum(x > 0 for x in ds), n=len(ds))
        calib = {}
        for head in ["mlp_hidden", "ridge_rff512"]:
            mres = {}
            for m in METHODS:
                recs = [r[s]["calibration"][head][m] for s in seeds]
                entry = dict(
                    params=recs[0].get("params"),
                    mean_conf=mean([x["mean_conf"] for x in recs]),
                    ece=mean([x["ece"] for x in recs]),
                    brier=mean([x["brier"] for x in recs]),
                    auroc=mean([x["auroc"] for x in recs]),
                )
                for t in [50, 80, 95]:
                    g = f"gate{t}"
                    entry[g] = {
                        k: mean([x[g][k] for x in recs])
                        for k in ["abstention", "accepted_acc", "gated_acc",
                                  "accepted_frac", "close_abstention", "close_accepted_acc"]
                    }
                    entry[g]["tau"] = mean([x[g]["tau"] for x in recs])
                mres[m] = entry
            # Paired deltas at gate80 and ECE against raw
            for m in METHODS:
                if m == "raw":
                    continue
                a_ece = mean([r[s]["calibration"][head][m]["ece"] for s in seeds])
                b_ece = mean([r[s]["calibration"][head]["raw"]["ece"] for s in seeds])
                d_abst = [r[s]["calibration"][head][m]["gate80"]["abstention"]
                          - r[s]["calibration"][head]["raw"]["gate80"]["abstention"]
                          for s in seeds]
                d_acc = [r[s]["calibration"][head][m]["gate80"]["accepted_acc"]
                         - r[s]["calibration"][head]["raw"]["gate80"]["accepted_acc"]
                         for s in seeds]
                mres[m]["vs_raw"] = dict(
                    ece_ratio=mean([r[s]["calibration"][head]["raw"]["ece"] /
                                    max(1e-9, r[s]["calibration"][head][m]["ece"])
                                    for s in seeds]),
                    delta_abst80=mean(d_abst),
                    abst80_lower_count=sum(x < -1e-9 for x in d_abst),
                    abst80_equal_count=sum(abs(x) <= 1e-9 for x in d_abst),
                    delta_acc80=mean(d_acc),
                    acc80_higher_count=sum(x > 1e-9 for x in d_acc),
                    delta_ece=a_ece - b_ece,
                )
            calib[head] = dict(
                fit64_acc=mean([r[s]["calibration"][head]["raw"]["acc"] for s in seeds]),
                fit64_acc_per_seed=[r[s]["calibration"][head]["raw"]["acc"] for s in seeds],
                raw_gate_matches_sprint=all(r[s]["calibration"][head].get("raw_gate_matches_sprint", True)
                                            for s in seeds),
                methods=mres,
            )
        ver[bench] = dict(seeds=len(seeds), chance=0.1, heads=heads,
                          head_pairs=pairs_heads, calibration=calib)
    syn["versions"] = ver

    with open(os.path.join(MES, "synthese_plateau.json"), "w", encoding="utf-8") as f:
        json.dump(syn, f, indent=2)

    # ---------------- Print ----------------
    print("== ADAPTERS (5 seeds, bench 6 tasks, hidden 64; dense width 512)")
    for arm in ARMS:
        if arm not in ad:
            continue
        a = ad[arm]
        print(f"  {arm:8s} full={a['task_acc_full']:.4f}±{a['task_acc_full_sd']:.4f} "
              f"pair01={a['pair01_full']:.3f} marked={a['task_acc_marked']:.3f} "
              f"router={a['router_global']:.3f} purity={a['purity']:.3f} "
              f"params={a['params']} macs={a['macs_per_token']}")
        if arm == "moe":
            print(f"           experts_used={a['used_experts']} dead={a['dead_experts']} "
                  f"max_load={a['max_expert_load']:.3f} ent={a['load_norm_entropy']:.3f}")
        if arm in ("pkm", "pkm_cos"):
            print(f"           top1_slots={a['used_top1_slots']} "
                  f"used_any_topk={a['used_slots_any_topk']:.1f} "
                  f"max_load={a['max_slot_load']:.3f} ent={a['load_norm_entropy']:.3f}")
    for k, v in deltas.items():
        print(f"  delta {k}: {v['mean']:+.4f} ({v['wins']}/{v['n']} seeds >)")
    if "dense" in ad and "moe" in ad:
        print(f"  MACs dense/moe={ad['dense']['macs_per_token']/ad['moe']['macs_per_token']:.2f}x "
              f"dense/pkm={ad['dense']['macs_per_token']/ad['pkm']['macs_per_token']:.2f}x "
              f"dense/pkm_cos={ad['dense']['macs_per_token']/ad['pkm_cos']['macs_per_token']:.2f}x")

    for bench in BENCHES:
        v = ver[bench]
        print(f"== VERSIONS 10-way ({bench}, {v['seeds']} seeds, chance 0.10)")
        for h in HEADS:
            x = v["heads"][h]
            print(f"  {h:14s} acc={x['acc']:.4f}±{x['sd']:.4f} |err|={x['mean_abs_err']:.2f} "
                  f"adj1={x['adj1_acc']:.3f}")
        for k, x in v["head_pairs"].items():
            print(f"  {k}: {x['mean']:+.4f} ({x['wins']}/{x['n']} seeds >)")
        for head in ["mlp_hidden", "ridge_rff512"]:
            c = v["calibration"][head]
            print(f"  -- calibration {head} (fit64 acc={c['fit64_acc']:.3f}, "
                  f"sprint gate match={c['raw_gate_matches_sprint']})")
            for m in METHODS:
                x = c["methods"][m]
                g80, g50 = x["gate80"], x["gate50"]
                vr = x.get("vs_raw", {})
                extra = (f" | vs raw: ece/{vr['ece_ratio']:.1f} "
                         f"dAbst80={vr['delta_abst80']:+.3f} "
                         f"lower={vr['abst80_lower_count']}/eq={vr['abst80_equal_count']} "
                         f"dAcc80={vr['delta_acc80']:+.3f} "
                         f"higher={vr['acc80_higher_count']}") if vr else ""
                print(f"    {m:12s} p={x['params']} conf={x['mean_conf']:.3f} "
                      f"ece={x['ece']:.3f} brier={x['brier']:.3f} auroc={x['auroc']:.3f} | "
                      f"g80 abst={g80['abstention']:.3f} acc={g80['accepted_acc']:.3f} "
                      f"gated={g80['gated_acc']:.3f} | g50 abst={g50['abstention']:.3f} "
                      f"acc={g50['accepted_acc']:.3f}{extra}")


if __name__ == "__main__":
    main()
