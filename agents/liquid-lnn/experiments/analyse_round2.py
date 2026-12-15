"""Lit les CSV de la passe 2 et applique le critère écrit (docs/CRITERIA_ROUND2.md).

  python3 -m experiments.analyse_round2

Aucune valeur n'est calculée à la main : tout vient des CSV produits par les runs.
"""

from __future__ import annotations

import csv
import statistics as st

BPC_GAIN = 0.05   # bit, exigé
ACC_GAIN = 3.0    # points, exigés
BASE_GATE = 0.560  # la tâche doit dépasser ce niveau pour valider le protocole


def load(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> None:
    comp = {(r["arm"], int(r["seed"])): r for r in load("results/comprehension_r2.csv")}
    dec = {(r["arm"], int(r["seed"])): r for r in load("results/decision_r2.csv")}
    rob = {(r["arm"], int(r["seed"])): r for r in load("results/robustness_r2.csv")}
    cmp_ = {(r["arm"], int(r["seed"])): r for r in load("results/compute_r2.csv")}
    seeds = sorted({s for (_, s) in comp})

    print("BPC test (bit/char) : moyenne ± écart (min-max)")
    for arm in ("base", "placebo", "read4"):
        vals = [float(comp[(arm, s)]["bpc_test"]) for s in seeds]
        print(f"  {arm:8s} {st.mean(vals):.4f}  min {min(vals):.4f} max {max(vals):.4f} "
              f"écart {max(vals) - min(vals):.4f}")

    print("\nDécision — deux continuations (hasard 0,500) :")
    for arm in ("base", "placebo", "read4"):
        vals = [float(dec[(arm, s)]["acc_pair"]) for s in seeds]
        print(f"  {arm:8s} {st.mean(vals):.4f}  min {min(vals):.4f} max {max(vals):.4f} "
              f"écart {max(vals) - min(vals):.4f}")

    print("\nDécision — rappel différé 4 candidats (hasard 0,250) :")
    for arm in ("base", "placebo", "read4"):
        vals = [float(dec[(arm, s)]["acc_recall4"]) for s in seeds]
        print(f"  {arm:8s} {st.mean(vals):.4f}  min {min(vals):.4f} max {max(vals):.4f}")

    print("\nPar graine : read4 − placebo")
    wins_bpc = wins_acc = 0
    for s in seeds:
        db = float(comp[("placebo", s)]["bpc_test"]) - float(comp[("read4", s)]["bpc_test"])
        da = 100 * (float(dec[("read4", s)]["acc_pair"]) - float(dec[("placebo", s)]["acc_pair"]))
        ok_b, ok_a = db >= BPC_GAIN, da >= ACC_GAIN
        wins_bpc += ok_b
        wins_acc += ok_a
        print(f"  seed {s}: Δbpc {db:+.4f} bit (seuil {BPC_GAIN}) "
              f"{'OK' if ok_b else 'non'} | Δacc {da:+.2f} pts (seuil {ACC_GAIN}) "
              f"{'OK' if ok_a else 'non'}")

    print("\nRobustesse (dégradation relative %, exactitude propre entre parenthèses) :")
    for arm in ("base", "placebo", "read4"):
        v = [float(rob[(arm, s)]["acc_clean"]) for s in seeds]
        row = {k: st.mean([float(rob[(arm, s)][k]) for s in seeds])
               for k in ("degr_noise15_pct", "degr_trunc30_pct",
                         "degr_ctx_short_pct", "degr_ctx_long_pct")}
        print(f"  {arm:8s} clean {st.mean(v):.4f} | " +
              " ".join(f"{k.replace('degr_', '').replace('_pct', '')} {x:+.1f}%" for k, x in row.items()))

    print("\nCoût (médiane des 3 graines) :")
    for arm in ("base", "placebo", "read4"):
        sp = [float(cmp_[(arm, s)]["sec_per_step_median"]) for s in seeds]
        rss = [float(cmp_[(arm, s)]["peak_rss_mb"]) for s in seeds]
        g = [float(cmp_[(arm, s)]["grad_norm_max"]) for s in seeds]
        div = any(cmp_[(arm, s)]["diverged"] == "True" for s in seeds)
        print(f"  {arm:8s} {st.mean(sp):.3f} s/pas  RSS {st.mean(rss):.0f} Mo  "
              f"grad max {max(g):.2f}  divergence {div}")

    base_acc = st.mean([float(dec[("base", s)]["acc_pair"]) for s in seeds])
    print(f"\nContrôle bloquant : base {base_acc:.4f} sur deux continuations "
          f"(seuil {BASE_GATE}) → {'protocole valide' if base_acc > BASE_GATE else 'TÂCHE CASSÉE'}")

    retenu = wins_bpc >= 2 and wins_acc >= 2
    print(f"Graines gagnantes sur BPC : {wins_bpc}/3 ; sur décision : {wins_acc}/3")
    print(f"VERDICT PAR CRITÈRE : {'RETENU' if retenu else 'REJETÉ'}")


if __name__ == "__main__":
    main()
