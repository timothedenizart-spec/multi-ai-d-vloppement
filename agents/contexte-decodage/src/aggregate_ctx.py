"""Agrégat statistique apparié : deltas contre contrôle et référence v6 (ref)."""
from __future__ import annotations

import json
import math

from common import ROOT, save_json
from scipy import stats

BASE_ARMS = ["ctrl", "ref", "mtp"]
OPTIONAL_ARMS = ["mtp_detach"]


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def mean_sd(vals):
    n = len(vals)
    mean = sum(vals) / n
    var = sum((v - mean) ** 2 for v in vals) / (n - 1) if n > 1 else 0.0
    return mean, math.sqrt(var)


def paired(a_vals, b_vals):
    n = len(a_vals)
    deltas = [a - b for a, b in zip(a_vals, b_vals)]
    mean = sum(deltas) / n
    var = sum((d - mean) ** 2 for d in deltas) / (n - 1) if n > 1 else 0.0
    sd = math.sqrt(var)
    se = sd / math.sqrt(n)
    if se == 0.0:
        if abs(mean) < 1e-7:
            t, p = 0.0, 1.0
        else:
            t = float("inf") if mean > 0 else float("-inf")
            p = 0.0
    else:
        t = mean / se
        p = float(2.0 * stats.t.sf(abs(t), df=n - 1))
    return {"n": n, "mean": mean, "sd": sd, "se": se, "t": t, "p": p,
            "wins_lower": sum(1 for d in deltas if d < 0),
            "wins_higher": sum(1 for d in deltas if d > 0),
            "deltas": deltas}


def main() -> int:
    arms_present = [a for a in BASE_ARMS]
    seeds = [s for s in range(10) if all(
        (ROOT / "mesures" / f"arm_{a}_s{s}.json").exists() for a in arms_present)]
    if not seeds:
        raise SystemExit("no complete seeds")
    for a in OPTIONAL_ARMS:
        if all((ROOT / "mesures" / f"arm_{a}_s{seeds[0]}.json").exists() and
               (ROOT / "mesures" / f"arm_{a}_s{s}.json").exists() for s in seeds):
            arms_present.append(a)
    arms = arms_present
    per_arm = {a: {} for a in arms}
    metric_keys = ["val_full_bpc", "val_sub256_bpc", "test40_bpc", "test_large_bpc",
                   "test_ext_bpc", "val_full_top1", "val_sub256_top1", "test40_top1",
                   "test_large_top1", "test_ext_top1"]
    for a in arms:
        runs = [load_json(ROOT / "mesures" / f"arm_{a}_s{s}.json") for s in seeds]
        per_arm[a]["params"] = runs[0]["params"]
        per_arm[a]["train_peak_rss_gib"] = {
            "values": [r["totals"]["peak_rss_gib"] for r in runs],
            "mean": mean_sd([r["totals"]["peak_rss_gib"] for r in runs])[0],
            "sd": mean_sd([r["totals"]["peak_rss_gib"] for r in runs])[1],
        }
        for m in metric_keys:
            vals = [r["final"][m] for r in runs]
            mu, sd = mean_sd(vals)
            per_arm[a][m] = {"mean": mu, "sd": sd, "values": vals}

    decode = {}
    for s in seeds:
        dp = ROOT / "mesures" / f"decode_s{s}.json"
        if dp.exists():
            decode[s] = load_json(dp)
    if len(decode) == len(seeds):
        used_seeds = sorted(decode)
        for a in arms:
            if any(f"decode_s{s}.json" not in [f"decode_s{x}.json" for x in used_seeds]
                   for s in []):
                pass
            present = [s for s in used_seeds if a in decode[s]["arms"]]
            if len(present) != len(used_seeds):
                continue
            gv = [decode[s]["arms"][a]["greedy_tokens_per_s"] for s in used_seeds]
            mu, sd = mean_sd(gv)
            per_arm[a]["decode_greedy_tokens_per_s"] = {
                "mean": mu, "sd": sd, "values": gv, "seeds": used_seeds}
            gcv = [decode[s]["arms"][a]["greedy_cpu_tokens_per_s"] for s in used_seeds]
            mu, sd = mean_sd(gcv)
            per_arm[a]["decode_greedy_cpu_tokens_per_s"] = {
                "mean": mu, "sd": sd, "values": gcv, "seeds": used_seeds}
            if a in ("mtp", "mtp_detach"):
                sv = [decode[s]["arms"][a]["spec_tokens_per_s"] for s in used_seeds]
                mu, sd = mean_sd(sv)
                per_arm[a]["decode_tokens_per_s"] = {
                    "mean": mu, "sd": sd, "values": sv, "seeds": used_seeds}
                cv = [decode[s]["arms"][a]["spec_cpu_tokens_per_s"] for s in used_seeds]
                mu, sd = mean_sd(cv)
                per_arm[a]["decode_cpu_tokens_per_s"] = {
                    "mean": mu, "sd": sd, "values": cv, "seeds": used_seeds}
                rv = [decode[s]["arms"][a]["spec_rollforward_tokens_per_s"] for s in used_seeds]
                mu, sd = mean_sd(rv)
                per_arm[a]["decode_rollforward_tokens_per_s"] = {
                    "mean": mu, "sd": sd, "values": rv, "seeds": used_seeds}
                rcv = [decode[s]["arms"][a]["spec_rollforward_cpu_tokens_per_s"] for s in used_seeds]
                mu, sd = mean_sd(rcv)
                per_arm[a]["decode_rollforward_cpu_tokens_per_s"] = {
                    "mean": mu, "sd": sd, "values": rcv, "seeds": used_seeds}
                sp = [decode[s]["arms"][a]["spec_speedup_vs_own_greedy"] for s in used_seeds]
                per_arm[a]["decode_speedup_vs_own_greedy"] = {
                    "mean": sum(sp) / len(sp), "values": sp}
                pr = [decode[s]["arms"][a]["spec_rollforward_speedup_vs_own_greedy"] for s in used_seeds]
                per_arm[a]["decode_rollforward_speedup_vs_own_greedy"] = {
                    "mean": sum(pr) / len(pr), "values": pr}
                per_arm[a]["decode_accept_rate_per_draft"] = {
                    "mean": sum(decode[s]["arms"][a]["spec_accept_rate_per_draft"] for s in used_seeds) / len(used_seeds),
                    "values": [decode[s]["arms"][a]["spec_accept_rate_per_draft"] for s in used_seeds]}
                per_arm[a]["decode_mean_tokens_per_round"] = {
                    "mean": sum(decode[s]["arms"][a]["spec_mean_tokens_per_round"] for s in used_seeds) / len(used_seeds),
                    "values": [decode[s]["arms"][a]["spec_mean_tokens_per_round"] for s in used_seeds]}
                per_arm[a]["decode_exact_equal_greedy"] = {
                    s: decode[s]["arms"][a]["spec_exact_equal_greedy"] for s in used_seeds}
                per_arm[a]["decode_rss_gib"] = {
                    "mean": mean_sd([decode[s]["arms"][a]["peak_rss_gib"] for s in used_seeds])[0],
                    "values": [decode[s]["arms"][a]["peak_rss_gib"] for s in used_seeds]}
            else:
                per_arm[a]["decode_tokens_per_s"] = {
                    "mean": per_arm[a]["decode_greedy_tokens_per_s"]["mean"],
                    "sd": per_arm[a]["decode_greedy_tokens_per_s"]["sd"],
                    "values": gv, "seeds": used_seeds,
                    "kind": "greedy"}
                per_arm[a]["decode_cpu_tokens_per_s"] = {
                    "mean": per_arm[a]["decode_greedy_cpu_tokens_per_s"]["mean"],
                    "sd": per_arm[a]["decode_greedy_cpu_tokens_per_s"]["sd"],
                    "values": gcv, "seeds": used_seeds,
                    "kind": "greedy"}
            per_arm[a]["decode_rss_gib"] = {
                "mean": mean_sd([decode[s]["arms"][a]["peak_rss_gib"] for s in used_seeds])[0],
                "values": [decode[s]["arms"][a]["peak_rss_gib"] for s in used_seeds]}

    comparisons = {}
    pairs = [("mtp", "ctrl"), ("mtp", "ref"), ("ref", "ctrl")]
    if "mtp_detach" in arms:
        pairs += [("mtp_detach", "ctrl"), ("mtp_detach", "ref"), ("mtp_detach", "mtp")]
    for hi, lo in pairs:
        key = f"{hi}_minus_{lo}"
        comp = {}
        for m in metric_keys:
            comp[m] = paired(per_arm[hi][m]["values"], per_arm[lo][m]["values"])
        comp["train_peak_rss_gib"] = paired(per_arm[hi]["train_peak_rss_gib"]["values"],
                                            per_arm[lo]["train_peak_rss_gib"]["values"])
        if "decode_tokens_per_s" in per_arm[hi] and "decode_tokens_per_s" in per_arm[lo]:
            comp["tokens_per_s"] = paired(per_arm[hi]["decode_tokens_per_s"]["values"],
                                          per_arm[lo]["decode_tokens_per_s"]["values"])
            comp["cpu_tokens_per_s"] = paired(per_arm[hi]["decode_cpu_tokens_per_s"]["values"],
                                              per_arm[lo]["decode_cpu_tokens_per_s"]["values"])
            comp["decode_rss_gib"] = paired(per_arm[hi]["decode_rss_gib"]["values"],
                                            per_arm[lo]["decode_rss_gib"]["values"])
        if "decode_rollforward_tokens_per_s" in per_arm[hi] and "decode_tokens_per_s" in per_arm[lo]:
            comp["rollforward_tokens_per_s"] = paired(
                per_arm[hi]["decode_rollforward_tokens_per_s"]["values"],
                per_arm[lo]["decode_tokens_per_s"]["values"])
            comp["rollforward_cpu_tokens_per_s"] = paired(
                per_arm[hi]["decode_rollforward_cpu_tokens_per_s"]["values"],
                per_arm[lo]["decode_cpu_tokens_per_s"]["values"])
        if hi in ("mtp", "mtp_detach") and "decode_tokens_per_s" in per_arm[hi]:
            comp["tokens_per_s_vs_own_greedy"] = paired(
                per_arm[hi]["decode_tokens_per_s"]["values"],
                per_arm[hi]["decode_greedy_tokens_per_s"]["values"])
            comp["cpu_tokens_per_s_vs_own_greedy"] = paired(
                per_arm[hi]["decode_cpu_tokens_per_s"]["values"],
                per_arm[hi]["decode_greedy_cpu_tokens_per_s"]["values"])
            comp["rollforward_tokens_per_s_vs_own_greedy"] = paired(
                per_arm[hi]["decode_rollforward_tokens_per_s"]["values"],
                per_arm[hi]["decode_greedy_tokens_per_s"]["values"])
            comp["rollforward_cpu_tokens_per_s_vs_own_greedy"] = paired(
                per_arm[hi]["decode_rollforward_cpu_tokens_per_s"]["values"],
                per_arm[hi]["decode_greedy_cpu_tokens_per_s"]["values"])
        comparisons[key] = comp

    out = {"seeds": seeds, "arms": per_arm, "comparisons": comparisons,
           "decode_bench": {"n_prompts": 6, "prompt_len": 32, "gen_tokens": 48,
                            "total_tokens_per_arm_seed": 288, "threads": 1}}
    save_json(ROOT / "mesures" / "resume_ctx.json", out)

    print("== MOYENNES (ecart-type) ==")
    for a in arms:
        print(f"{a:11s} params {per_arm[a]['params']}")
        for m in ("val_full_bpc", "test40_bpc", "test_large_bpc", "test_ext_bpc",
                  "val_full_top1", "test_large_top1", "test_ext_top1"):
            v = per_arm[a][m]
            print(f"   {m:16s} {v['mean']:.6f} (sd {v['sd']:.6f})")
        if "decode_tokens_per_s" in per_arm[a]:
            v = per_arm[a]["decode_tokens_per_s"]
            vc = per_arm[a]["decode_cpu_tokens_per_s"]
            print(f"   tokens/s         {v['mean']:.2f} (sd {v['sd']:.2f})  values {[round(x,1) for x in v['values']]}")
            print(f"   cpu tokens/s     {vc['mean']:.2f} (sd {vc['sd']:.2f})  values {[round(x,1) for x in vc['values']]}")
            if a in ("mtp", "mtp_detach"):
                print(f"   greedy tokens/s  {per_arm[a]['decode_greedy_tokens_per_s']['mean']:.2f} cpu {per_arm[a]['decode_greedy_cpu_tokens_per_s']['mean']:.2f}")
                print(f"   rollfwd tokens/s {per_arm[a]['decode_rollforward_tokens_per_s']['mean']:.2f} cpu {per_arm[a]['decode_rollforward_cpu_tokens_per_s']['mean']:.2f}")
                print(f"   accept/draft     {per_arm[a]['decode_accept_rate_per_draft']['mean']:.3f}")
                print(f"   tok/round        {per_arm[a]['decode_mean_tokens_per_round']['mean']:.2f}")
                print(f"   exact_equal      {per_arm[a]['decode_exact_equal_greedy']}")
    print("== COMPARAISONS APPARIEES (X - Y) ==")
    for key, comp in comparisons.items():
        print(f"-- {key} --")
        for m, v in comp.items():
            if isinstance(v, dict) and "mean" in v and "p" in v:
                lower_better = ("bpc" in m) or ("rss" in m)
                wins = v["wins_lower"] if lower_better else v["wins_higher"]
                sens = "plus bas" if lower_better else "plus haut"
                print(f"   {m:22s} mean {v['mean']:+.6f} SE {v['se']:.6f} "
                      f"gagnants {wins}/{v['n']} ({sens}) t {v['t']:+.2f} p {v['p']:.4g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
