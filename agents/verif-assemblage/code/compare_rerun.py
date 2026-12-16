"""Compare fresh-clone seed-0 reruns (Windows) with published seed-0 JSONs."""
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
V6 = REPO / "agents" / "assemblage-v6"
V5 = REPO / "agents" / "assemblage-v5"
HERE = Path(__file__).resolve().parents[1]
RERUN = HERE / "mesures" / "rerun_seed0"
OUT = HERE / "mesures" / "rerun_comparison.json"
KEYS = ("test_bpc_large", "test_bpc_ext", "val_bpc_full", "val_bpc_sub256", "test_bpc_e10")


def published(arm):
    if arm == "d_mlp":
        d = json.load(open(V6 / "mesures" / f"arm_{arm}_s0.json", encoding="utf-8"))
        f = d["final"]
        return {"metrics": {k: f[k] for k in KEYS}, "params": d["params"],
                "peak_rss_gib": d["totals"]["peak_rss_gib"],
                "seconds": d["totals"]["seconds"], "source": "v6 arm_d_mlp_s0.json"}
    d = json.load(open(V5 / "mesures" / f"arm_{arm}_s0.json", encoding="utf-8"))
    ext = json.load(open(V6 / "mesures" / f"testext_v5_{arm}_s0.json", encoding="utf-8"))
    f = d["final"]
    return {"metrics": {**{k: f[k] for k in KEYS if k != "test_bpc_ext"},
                        "test_bpc_ext": ext["test_bpc_ext"]},
            "params": d["params"], "peak_rss_gib": d["totals"]["peak_rss_gib"],
            "seconds": d["totals"]["seconds"],
            "source": f"v5 arm_{arm}_s0.json + testext_v5_{arm}_s0.json"}


def main():
    out = {}
    for arm in ("ctrl", "b", "d", "d_mlp"):
        d = json.load(open(RERUN / f"arm_{arm}_s0.json", encoding="utf-8"))
        f = d["final"]
        rer = {"metrics": {k: f[k] for k in KEYS}, "params": d["params"],
               "peak_rss_gib": d["totals"]["peak_rss_gib"],
               "peak_rss_gib_proc": d["totals"]["peak_rss_gib_proc"],
               "seconds": d["totals"]["seconds"]}
        pub = published(arm)
        out[arm] = {
            "rerun": rer, "published": pub,
            "delta_rerun_minus_published": {k: rer["metrics"][k] - pub["metrics"][k]
                                            for k in KEYS},
            "params_equal": rer["params"] == pub["params"],
            "peak_rss_delta_gib": rer["peak_rss_gib"] - pub["peak_rss_gib"],
            "seconds_delta": rer["seconds"] - pub["seconds"],
        }
    base_path = RERUN / "base_s0_metrics.json"
    if base_path.exists():
        out["base_s0"] = json.load(open(base_path, encoding="utf-8"))
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for arm in ("ctrl", "b", "d", "d_mlp"):
        r = out[arm]
        print(f"=== {arm} ===")
        print("  rerun    ", {k: round(r["rerun"]["metrics"][k], 6) for k in KEYS})
        print("  published", {k: round(r["published"]["metrics"][k], 6) for k in KEYS})
        print("  delta    ", {k: round(v, 8) for k, v in r["delta_rerun_minus_published"].items()})
        print(f"  params equal {r['params_equal']} | RSS rerun {r['rerun']['peak_rss_gib']:.3f} "
              f"GiB published {r['published']['peak_rss_gib']:.3f} GiB "
              f"(delta {r['peak_rss_delta_gib']:+.3f}) | seconds rerun "
              f"{r['rerun']['seconds']:.1f} published {r['published']['seconds']:.1f} "
              f"(delta {r['seconds_delta']:+.1f})")
    if "base_s0" in out:
        print("base_s0:", {k: out["base_s0"].get(k) for k in
                           ("step", "params", "val_bpc_full", "test_bpc", "elapsed_s",
                            "peak_rss_gib", "seed", "threads")})


if __name__ == "__main__":
    main()
