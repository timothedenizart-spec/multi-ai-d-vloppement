"""Phase 3 aggregation: load-balancing sweep, capacity controls, real PULSE MACs.

Reads (from ../mesures):
  plateau_adapter_{ctrl,dense,dense134,dense460,moe}.json   (phase 2 + new dense134/dense460)
  plateau_moe_lb_{0p001,0p01,0p05}.json                     (new balanced aux, 5 seeds each)
  plateau_pulse_macs.json                                   (real PULSE forward MACs)
Writes ../mesures/synthese_step3.json and prints a compact summary.
No machine-time measurement.
"""
from __future__ import annotations

import json
import math
import os
import random
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
MES = os.path.abspath(os.path.join(HERE, "..", "mesures"))
SEEDS = [0, 1, 2, 3, 4]


def load(name):
    with open(os.path.join(MES, name), encoding="utf-8") as fh:
        return json.load(fh)


def mi_nmi(counts_t):
    n = sum(sum(r) for r in counts_t)
    pt = [sum(r) / n for r in counts_t]
    e = len(counts_t[0])
    pe = [sum(counts_t[k][j] for k in range(len(counts_t))) / n for j in range(e)]
    mi = 0.0
    for k, row in enumerate(counts_t):
        for j, c in enumerate(row):
            if c > 0:
                p = c / n
                mi += p * math.log(p / (pt[k] * pe[j]))
    h = -sum(p * math.log(p) for p in pt if p > 0)
    return mi, (mi / h if h > 0 else 0.0)


def spec_from_counts(counts_t, seed=0, n_perm=40):
    _, nmi = mi_nmi(counts_t)
    per_task = [[c / max(1, sum(row)) for c in row] for row in counts_t]
    maj = statistics.mean(max(row) for row in per_task)
    flat_tasks = [k for k, row in enumerate(counts_t) for _ in range(sum(row))]
    experts = [j for j in range(len(counts_t[0])) for _ in range(sum(counts_t[k][j] for k in range(len(counts_t))))]
    rng = random.Random(seed + 777)
    base = []
    for _ in range(n_perm):
        perm = flat_tasks[:]
        rng.shuffle(perm)
        e = len(counts_t[0])
        ct = [[0] * e for _ in range(len(counts_t))]
        for t, j in zip(perm, experts):
            ct[t][j] += 1
        _, n_i = mi_nmi(ct)
        base.append(n_i)
    return dict(nmi=nmi, majority_share=maj, chance_nmi=statistics.mean(base))


def pearson(xs, ys):
    n = len(xs)
    if n < 2:
        return 0.0
    mx, my = statistics.mean(xs), statistics.mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
    return num / den if den > 0 else 0.0


def paired(a, b):
    """a - b per seed: mean diff, wins (a>b), ties ignored."""
    diffs = [a[s] - b[s] for s in SEEDS]
    return dict(mean=statistics.mean(diffs), wins=sum(d > 1e-12 for d in diffs),
                n=len(SEEDS), per_seed=diffs)


def acc_seeds(d):
    return [d["results"][str(s)]["task_acc_full"] for s in SEEDS]


def main():
    arms = {}
    meta = {
        "ctrl": dict(label="sans adaptateur", params=0, macs=0, aux="none"),
        "dense": dict(label="dense 64->512->64", params=66112, macs=65536, aux="none"),
        "dense134": dict(label="dense 64->134->64 (memes MACs que MoE)", params=17350, macs=17152, aux="none"),
        "dense460": dict(label="dense 64->460->64 (memes params que MoE)", params=59404, macs=58880, aux="none"),
        "moe_legacy": dict(label="MoE 12 exp. phase 2 (Switch aux sans gradient)", params=59404, macs=17152, aux="none_effectif"),
    }
    for key in ("ctrl", "dense", "dense134", "dense460"):
        d = load(f"plateau_adapter_{key}.json")
        accs = acc_seeds(d)
        arms[key] = dict(
            **meta[key], source=f"plateau_adapter_{key}.json",
            task_acc_full=statistics.mean(accs),
            task_acc_full_sd=statistics.stdev(accs) if len(accs) > 1 else 0.0,
            per_seed_acc=accs,
            pair01_full=d["summary"]["pair01_full"],
            router_global=d["summary"]["router_global"],
            purity=d["summary"]["purity"],
        )

    # Legacy phase-2 MoE (detached aux): per-seed accuracy + specialisation from stored counts.
    d = load("plateau_adapter_moe.json")
    accs = acc_seeds(d)
    spec_legacy = []
    for s in SEEDS:
        r = d["results"][str(s)]["routing"]
        spec_legacy.append(spec_from_counts(r["per_task_top1_experts"], seed=s))
    arms["moe_legacy"] = dict(
        **meta["moe_legacy"], source="plateau_adapter_moe.json",
        task_acc_full=statistics.mean(accs),
        task_acc_full_sd=statistics.stdev(accs),
        per_seed_acc=accs,
        pair01_full=d["summary"]["pair01_full"],
        router_global=d["summary"]["router_global"],
        purity=d["summary"]["purity"],
        used_experts=d["summary"]["used_experts"],
        dead_experts=d["summary"]["dead_experts_lt_0p5pct"],
        max_expert_load=d["summary"]["max_expert_load"],
        load_norm_entropy=d["summary"]["load_norm_entropy"],
        soft_load_norm_entropy=None,
        task_expert_nmi=statistics.mean(x["nmi"] for x in spec_legacy),
        task_expert_nmi_chance=statistics.mean(x["chance_nmi"] for x in spec_legacy),
        per_task_majority_expert_share=statistics.mean(x["majority_share"] for x in spec_legacy),
    )

    # New balanced MoE arms
    lb = []
    for tag, lam in (("0p001", 0.001), ("0p01", 0.01), ("0p05", 0.05)):
        if not os.path.exists(os.path.join(MES, f"plateau_moe_lb_{tag}.json")):
            print(f"[warn] missing plateau_moe_lb_{tag}.json, skipped")
            continue
        d = load(f"plateau_moe_lb_{tag}.json")
        if d.get("seeds") != SEEDS:
            print(f"[warn] {tag}: seeds={d.get('seeds')} (attendu {SEEDS}) ; ignore (smoke incomplet)")
            continue
        s = d["summary"]
        key = f"moe_lb_{tag}"
        arms[key] = dict(
            label=f"MoE 12 exp. equilibre lambda={lam}", params=59404, macs=17152,
            aux=f"balanced lambda={lam}", source=f"plateau_moe_lb_{tag}.json",
            lam=lam,
            task_acc_full=s["task_acc_full"], task_acc_full_sd=s["task_acc_full_sd"],
            per_seed_acc=[d["results"][str(x)]["task_acc_full"] for x in SEEDS],
            pair01_full=s["pair01_full"], router_global=s["router_global"], purity=s["purity"],
            used_experts=s["used_experts"], used_experts_per_seed=s["used_experts_per_seed"],
            dead_experts=s["dead_experts"], max_expert_load=s["max_expert_load"],
            min_expert_load=s["min_expert_load"],
            load_norm_entropy=s["load_norm_entropy"],
            soft_load_norm_entropy=s["soft_load_norm_entropy"],
            task_expert_nmi=s["task_expert_nmi"],
            task_expert_nmi_chance=s["task_expert_nmi_chance"],
            per_task_majority_expert_share=s["per_task_majority_expert_share"],
            per_task_majority_expert_share_chance=s["per_task_majority_expert_share_chance"],
            expert_task_purity=s["expert_task_purity"],
            per_task_distinct_top1_experts=s["per_task_distinct_top1_experts"],
            last_aux=s["last_aux"],
        )
        lb.append(key)

    comp = {}
    comp["dense134 - dense512"] = paired(arms["dense134"]["per_seed_acc"], arms["dense"]["per_seed_acc"])
    comp["dense460 - dense512"] = paired(arms["dense460"]["per_seed_acc"], arms["dense"]["per_seed_acc"])
    comp["dense134 - ctrl"] = paired(arms["dense134"]["per_seed_acc"], arms["ctrl"]["per_seed_acc"])
    comp["dense460 - dense134"] = paired(arms["dense460"]["per_seed_acc"], arms["dense134"]["per_seed_acc"])
    comp["moe_legacy - dense134"] = paired(arms["moe_legacy"]["per_seed_acc"], arms["dense134"]["per_seed_acc"])
    comp["moe_legacy - dense460"] = paired(arms["moe_legacy"]["per_seed_acc"], arms["dense460"]["per_seed_acc"])
    comp["moe_legacy - dense512"] = paired(arms["moe_legacy"]["per_seed_acc"], arms["dense"]["per_seed_acc"])
    for key in lb:
        comp[f"{key} - moe_legacy"] = paired(arms[key]["per_seed_acc"], arms["moe_legacy"]["per_seed_acc"])
        comp[f"{key} - dense134"] = paired(arms[key]["per_seed_acc"], arms["dense134"]["per_seed_acc"])
        comp[f"{key} - dense460"] = paired(arms[key]["per_seed_acc"], arms["dense460"]["per_seed_acc"])
        comp[f"{key} - dense512"] = paired(arms[key]["per_seed_acc"], arms["dense"]["per_seed_acc"])

    # Across all MoE points (legacy + balanced): does more live experts mean more accuracy?
    points = []
    for s in SEEDS:
        points.append(dict(arm="moe_legacy", seed=s, acc=arms["moe_legacy"]["per_seed_acc"][s],
                           used=arms["moe_legacy"]["used_experts"] if isinstance(arms["moe_legacy"]["used_experts"], (int, float)) else None))
    # legacy used_experts is a scalar mean in summary; read per-seed routing again
    dleg = load("plateau_adapter_moe.json")
    for p in points:
        p["used"] = dleg["results"][str(p["seed"])]["routing"]["used_experts"]
        p["nmi"] = spec_from_counts(
            dleg["results"][str(p["seed"])]["routing"]["per_task_top1_experts"], seed=p["seed"])["nmi"]
    for key in lb:
        d = load(arms[key]["source"])
        for s in SEEDS:
            r = d["results"][str(s)]["routing"]
            points.append(dict(arm=key, seed=s, acc=arms[key]["per_seed_acc"][s],
                               used=r["used_experts"], nmi=r["task_expert_nmi"]))
    corr = dict(
        n_points=len(points),
        pearson_used_vs_acc=pearson([p["used"] for p in points], [p["acc"] for p in points]),
        pearson_nmi_vs_acc=pearson([p["nmi"] for p in points], [p["acc"] for p in points]),
    )

    pulse = load("plateau_pulse_macs.json")
    out = dict(
        phase="phase 3 - equilibrage MoE, controles de capacite, MACs PULSE",
        note="phase 2 : la perte Switch etait calculee sous no_grad -> gradient nul. "
             "La reference 'moe_legacy' est donc un MoE SANS equilibrage effectif.",
        arms=arms, comparisons=comp, correlations=corr, moe_points=points,
        pulse=pulse,
    )
    with open(os.path.join(MES, "synthese_step3.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)

    print("=== Armes (5 graines, exactitude pleine tete) ===")
    for k, a in arms.items():
        extra = ""
        if "used_experts" in a:
            extra = (f" | experts_vivants={a['used_experts']} morts={a['dead_experts']} "
                     f"max_load={a['max_expert_load']:.3f} ent={a['load_norm_entropy']:.3f} "
                     f"NMI={a['task_expert_nmi']:.3f} (hasard {a['task_expert_nmi_chance']:.3f}) "
                     f"maj={a['per_task_majority_expert_share']:.3f}")
            if a.get("soft_load_norm_entropy") is not None:
                extra += f" soft_ent={a['soft_load_norm_entropy']:.3f}"
        print(f"  {k:16s} acc={a['task_acc_full']:.4f} +/-{a['task_acc_full_sd']:.4f} "
              f"pair01={a['pair01_full']:.3f} router={a['router_global']:.3f} "
              f"purity={a['purity']:.3f} p={a['params']} macs={a['macs']}{extra}")
    print("=== Comparaisons appariees (a-b) ===")
    for k, v in comp.items():
        if k.startswith("moe_lb"):
            print(f"  {k:38s} {v['mean']:+.4f}  {v['wins']}/{v['n']} graines")
    for k in ("dense134 - dense512", "dense460 - dense512", "dense134 - ctrl",
              "dense460 - dense134", "moe_legacy - dense134", "moe_legacy - dense460",
              "moe_legacy - dense512"):
        v = comp[k]
        print(f"  {k:38s} {v['mean']:+.4f}  {v['wins']}/{v['n']} graines")
    print("=== Correlations sur les 20 points MoE ===")
    print(f"  vivants~exactitude r={corr['pearson_used_vs_acc']:+.3f} ; "
          f"NMI~exactitude r={corr['pearson_nmi_vs_acc']:+.3f}")
    print("=== PULSE socle reel ===")
    print(f"  params: {pulse['params']} ; MACs/jeton: {pulse['macs_per_token']}")
    for name in ("dense_4842_actuel", "moe_12_experts_top2", "moe_6_experts_top2",
                 "dense_134_memes_macs_que_moe12", "dense_460_memes_params_que_moe12",
                 "dense_262_memes_params_que_moe6"):
        v = pulse["variants"][name]
        print(f"  {name:34s} p_ad={v['adapter_params']:7d} p_tot={v['total_params']:7d} "
              f"macs_ad/j={v['adapter_macs_per_token']:.0f} macs_tot/j={v['total_macs_per_token']:.0f} "
              f"MACs x{v['total_macs_vs_current']:.3f} params x{v['params_vs_current']:.3f}")
    print("-> synthese_step3.json")


if __name__ == "__main__":
    main()
