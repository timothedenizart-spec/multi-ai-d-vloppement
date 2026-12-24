"""Génère mesures/RESUME.md : tous les tableaux par graine et agrégats appariés."""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
AGENT_DIR = HERE.parent
MES = AGENT_DIR / "mesures"
sys.path.insert(0, str(HERE))
from aggregate import paired_stats  # noqa: E402
from tables import agg_table, per_seed_table, fmt  # noqa: E402

CONCEPTS = ["sursaut", "vital", "nab"]
SCREEN = ["nab_mask", "nab_256_64", "nab_tied", "nab_block", "nab_hybrid", "nab_late",
          "nab_512_256"]
FINAL = ["vital", "nab_tied", "nab_512_256"]  # mis à jour après le criblage


def main() -> int:
    out = []
    out.append("# Résumé chiffré — amélioration des concepts de calcul\n")
    out.append("Tous les chiffres sont produits par les JSON de `mesures/` "
               "(protocole 400 pas gelés, socle `base_s{seed}.pt`, lr 3e-3, lissage 0,05, "
               "1 thread ; éval CE non lissée sur `wiki_ext` et `wiki_large`).\n")

    costs = json.loads((MES / "couts.json").read_text(encoding="utf-8"))
    out.append("## Coûts (params, MACs/jeton forward)\n")
    out.append("| bras | params pont | params total | MACs pont/jeton | MACs total/jeton | ratio vs v7 | Δparams vs base384 |")
    out.append("|---|---:|---:|---:|---:|---:|---:|")
    for arm, r in costs["rows"].items():
        out.append(f"| {arm} | {r['params_bridge']} | {r['params_total']} | "
                   f"{r['macs_bridge_per_token']} | {r['macs_total_per_token']:.1f} | "
                   f"×{r['ratio_vs_v7_macs']:.4f} | {r['delta_params_vs_base384']:+d} |")

    out.append("\n## Contrôle base384 (ls005), 6 graines\n")
    out.append("| graine | wiki_ext | wiki_large |")
    out.append("|---:|---:|---:|")
    for s in range(6):
        d = json.loads((MES / f"proto_base384_s{s}.json").read_text(encoding="utf-8"))
        out.append(f"| {s} | {fmt(d['eval']['wiki_ext']['bpc'])} | "
                   f"{fmt(d['eval']['wiki_large']['bpc'])} |")

    out.append("\n## Concepts SURSAUT et VITAL contre base384 (3 graines)\n")
    comps = [(f"{a} − base384", f"proto_{a}_s{{seed}}.json", "proto_base384_s{seed}.json",
              [0, 1, 2], "", "") for a in ("sursaut", "vital", "nab")]
    out.append(agg_table(comps))
    out.append("\n## Comparaisons entre concepts (3 graines)\n")
    comps2 = [
        ("VITAL − NAB", "proto_vital_s{seed}.json", "proto_nab_s{seed}.json", [0, 1, 2], "", ""),
        ("SURSAUT − NAB", "proto_sursaut_s{seed}.json", "proto_nab_s{seed}.json", [0, 1, 2], "", ""),
    ]
    out.append(agg_table(comps2))
    out.append("\n### Tableaux par graine — SURSAUT, VITAL, NAB\n")
    out.append(per_seed_table(["sursaut", "vital", "nab"], [0, 1, 2], ref="base384"))
    out.append("\n### Diagnostics\n")
    out.append("| bras | graine | porte(s) | entropie routage | morts | beta | L_aux | écart NLL sélectionnés |")
    out.append("|---|---:|---|---:|---:|---:|---:|---:|")
    for a in ("sursaut", "vital", "nab"):
        for s in [0, 1, 2]:
            p = MES / f"proto_{a}_s{s}.json"
            if not p.exists():
                continue
            d = json.loads(p.read_text(encoding="utf-8"))
            r = d.get("router", {})
            g = d.get("gates", {})
            diag = d.get("diagnostics", {}).get("sursaut_selection_wiki_ext", {})
            out.append(f"| {a} | {s} | {json.dumps(g)} | "
                       f"{r.get('load_entropy_norm', float('nan')):.4f} | "
                       f"{r.get('dead_fraction', float('nan')):.4f} | "
                       f"{g.get('beta', float('nan')):.4f} | "
                       f"{r.get('aux_mean', float('nan')):.4f} | "
                       f"{diag.get('relative_gap', float('nan')):.4f} |")

    out.append("\n## Criblage des variantes NAB (2 graines 0–1)\n")
    have_screen = [a for a in SCREEN
                   if all((MES / f"proto_{a}_s{s}.json").exists() for s in (0, 1))]
    out.append(per_seed_table(have_screen, [0, 1], ref="base384"))
    out.append("\n")
    comps_screen = [(f"{a} − base384 (n=2)", f"proto_{a}_s{{seed}}.json",
                     "proto_base384_s{seed}.json", [0, 1], "", "") for a in have_screen]
    out.append(agg_table(comps_screen))
    if have_screen:
        out.append("\n### Variantes vs NAB (2 graines 0–1)\n")
        comps_screen_nab = [(f"{a} − nab (n=2)", f"proto_{a}_s{{seed}}.json",
                             "proto_nab_s{seed}.json", [0, 1], "", "") for a in have_screen]
        out.append(agg_table(comps_screen_nab))

    out.append("\n## Confirmation 6 graines des variantes retenues\n")
    for a in FINAL:
        if not all((MES / f"proto_{a}_s{s}.json").exists() for s in range(6)):
            out.append(f"- {a} : pas encore 6 graines.")
            continue
        out.append(f"\n### {a} — 6 graines\n")
        out.append(per_seed_table([a], list(range(6)), ref="base384"))
        out.append("\n" + agg_table([
            (f"{a} − base384", f"proto_{a}_s{{seed}}.json", "proto_base384_s{seed}.json",
             list(range(6)), "", ""),
            (f"{a} − nab", f"proto_{a}_s{{seed}}.json", "proto_nab_s{seed}.json",
             list(range(6)), "", ""),
        ]))

    chronos = sorted(MES.glob("chrono_*.json"))
    if chronos:
        out.append("\n## Chrono mural (200 pas chronométrés par bras)\n")
        out.append("| bras | moyenne ms | médiane ms | p90 ms | 50 premiers ms | 50 derniers ms | total 200 pas (s) |")
        out.append("|---|---:|---:|---:|---:|---:|---:|")
        for c in chronos:
            d = json.loads(c.read_text(encoding="utf-8"))
            if d.get("steps_chrono") != 200:
                continue
            out.append(f"| {d['arm']} | {d['mean_ms']:.1f} | {d['median_ms']:.1f} | "
                       f"{d['p90_ms']:.1f} | {d['first50_mean_ms']:.1f} | "
                       f"{d['last50_mean_ms']:.1f} | {d['total_chrono_s']:.2f} |")

    text = "\n".join(out) + "\n"
    (MES / "RESUME.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
