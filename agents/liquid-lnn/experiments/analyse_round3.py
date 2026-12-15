"""Passe 3 : effet de taille contre effet d'adaptateur.

Lit results/comprehension_r2.csv (base, placebo, read4 + nouveaux bras wide et
placebo_half), results/decision_r2.csv et results/decision_r3.csv, puis applique le
critère écrit dans docs/CRITERIA_ROUND3.md. Aucune valeur calculée à la main.
"""

from __future__ import annotations

import csv
import statistics as st

SEEDS = (1234, 2345, 3456)
BPC_GAIN = 0.05
ACC_GAIN = 3.0


def load(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> None:
    comp = {(r["arm"], int(r["seed"])): r for r in load("results/comprehension_r2.csv")}
    dec = {(r["arm"], int(r["seed"])): r for r in load("results/decision_r2.csv")}
    dec.update({(r["arm"], int(r["seed"])): r for r in load("results/decision_r3.csv")})
    cmp_ = {(r["arm"], int(r["seed"])): r for r in load("results/compute_r2.csv")}

    arms = ["base", "wide", "placebo_half", "placebo"]
    print("BPC test par graine (bit/caractère, plus bas = mieux)")
    print("  bras          " + "".join(f"{s:>10}" for s in SEEDS) + "      moyenne   écart")
    for a in arms:
        v = [float(comp[(a, s)]["bpc_test"]) for s in SEEDS]
        print(f"  {a:12s}  " + "".join(f"{x:10.4f}" for x in v) +
              f"   {st.mean(v):8.4f}  {max(v) - min(v):.4f}")

    print("\nDécision — deux continuations par graine (hasard 0,500)")
    for a in arms:
        v = [float(dec[(a, s)]["acc_pair"]) for s in SEEDS]
        print(f"  {a:12s}  " + "".join(f"{x:10.4f}" for x in v) +
              f"   {st.mean(v):8.4f}  {max(v) - min(v):.4f}")

    print("\nRappel différé 4 candidats par graine (hasard 0,250)")
    for a in arms:
        v = [float(dec[(a, s)]["acc_recall4"]) for s in SEEDS]
        print(f"  {a:12s}  " + "".join(f"{x:10.4f}" for x in v) +
              f"   {st.mean(v):8.4f}")

    def paired(a: str, b: str) -> None:
        print(f"\nÉcarts appariés {a} − {b} (positif = {a} meilleur)")
        win_b = win_a = 0
        for s in SEEDS:
            db = float(comp[(b, s)]["bpc_test"]) - float(comp[(a, s)]["bpc_test"])
            da = 100 * (float(dec[(a, s)]["acc_pair"]) - float(dec[(b, s)]["acc_pair"]))
            ok_b, ok_a = db >= BPC_GAIN, da >= ACC_GAIN
            win_b += ok_b
            win_a += ok_a
            print(f"  seed {s}: Δbpc {db:+.4f} bit | Δacc {da:+.2f} pts    "
                  f"({'OK' if ok_b else 'non'}) / ({'OK' if ok_a else 'non'})")
        print(f"  → graines au seuil BPC : {win_b}/3 ; au seuil décision : {win_a}/3")

    paired("placebo", "wide")
    paired("placebo", "base")
    paired("wide", "base")
    paired("placebo_half", "wide")

    print("\nCoût (moyenne des 3 graines)")
    for a in arms:
        sp = [float(cmp_[(a, s)]["sec_per_step_median"]) for s in SEEDS]
        rss = [float(cmp_[(a, s)]["peak_rss_mb"]) for s in SEEDS]
        g = max(float(cmp_[(a, s)]["grad_norm_max"]) for s in SEEDS)
        div = any(cmp_[(a, s)]["diverged"] == "True" for s in SEEDS)
        print(f"  {a:12s}  params {int(comp[(a, SEEDS[0])]['params']):>7}  "
              f"{st.mean(sp):.3f} s/pas  RSS {st.mean(rss):.0f} Mo  grad max {g:.2f}  "
              f"divergence {div}")

    wb = wa = 0
    for s in SEEDS:
        db = float(comp[("wide", s)]["bpc_test"]) - float(comp[("placebo", s)]["bpc_test"])
        da = 100 * (float(dec[("placebo", s)]["acc_pair"]) - float(dec[("wide", s)]["acc_pair"]))
        wb += db >= BPC_GAIN
        wa += da >= ACC_GAIN
    retenu = (wb >= 2) or (wa >= 2)
    print(f"\nAdaptateur : seuil BPC atteint sur {wb}/3 graines, "
          f"seuil décision sur {wa}/3")
    print(f"VERDICT : adaptateur {'RETENU' if retenu else 'REJETÉ (effet de taille)'}")


if __name__ == "__main__":
    main()
