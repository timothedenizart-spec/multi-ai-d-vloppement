"""Génère les tableaux Markdown par graine et les agrégats appariés à partir des JSON."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
AGENT_DIR = HERE.parent
MES = AGENT_DIR / "mesures"
sys.path.insert(0, str(HERE))
from aggregate import paired_stats  # noqa: E402

SEEDS6 = [0, 1, 2, 3, 4, 5]


def load(arm: str, seed: int, prefix: str = "") -> dict | None:
    p = MES / f"proto_{prefix}{arm}_s{seed}.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def fmt(x: float, n: int = 6) -> str:
    return f"{x:.{n}f}"


def per_seed_table(arms: list[str], seeds: list[int], ref: str = "base384",
                   ref_prefix: str = "") -> str:
    lines = ["| graine | bras | wiki_ext (bpc) | wiki_large (bpc) | Δ ext vs " + ref +
             " | Δ large vs " + ref + " |",
             "|---:|---|---:|---:|---:|---:|"]
    for s in seeds:
        r = load(ref, s, ref_prefix)
        for arm in arms:
            a = load(arm, s)
            if a is None:
                continue
            if arm == ref and ref_prefix == "":
                d_ext = d_large = 0.0
            elif r is None:
                d_ext = d_large = float("nan")
            else:
                d_ext = a["eval"]["wiki_ext"]["bpc"] - r["eval"]["wiki_ext"]["bpc"]
                d_large = a["eval"]["wiki_large"]["bpc"] - r["eval"]["wiki_large"]["bpc"]
            mark = "**" if arm == ref else ""
            lines.append(f"| {s} | {mark}{arm}{mark} | {fmt(a['eval']['wiki_ext']['bpc'])} | "
                         f"{fmt(a['eval']['wiki_large']['bpc'])} | {d_ext:+.6f} | {d_large:+.6f} |")
    return "\n".join(lines)


def agg_table(comparisons: list[tuple[str, str, str, list[int], str, str]]) -> str:
    """comparisons : (label, arm_pattern, ctrl_pattern, seeds, arm_dir_name, ctrl_dir_name)."""
    lines = ["| comparaison | banc | n | Δ moyen | SE | t | p | gagnantes | contrôle | bras |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for label, ap, cp, seeds, ad, cd in comparisons:
        if not all((MES / ap.format(seed=s)).exists() for s in seeds):
            continue
        if not all((MES / cp.format(seed=s)).exists() for s in seeds):
            continue
        summ = paired_stats(MES, ap, MES, cp, seeds, ["wiki_ext", "wiki_large"], label)
        for m in ("wiki_ext", "wiki_large"):
            g = summ["aggregate"][m]
            p = g["p"]
            ps = "<0,0001" if p < 1e-4 else f"{p:.4f}"
            lines.append(f"| {label} | {m} | {g['n']} | {g['delta_mean']:+.6f} | {g['se']:.6f} | "
                         f"{g['t']:.2f} | {ps} | {g['wins']}/{g['n']} | {g['ctrl_mean']:.6f} | "
                         f"{g['arm_mean']:.6f} |")
    return "\n".join(lines)


def main() -> int:
    print("Utiliser les fonctions per_seed_table / agg_table depuis un script de rapport.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
