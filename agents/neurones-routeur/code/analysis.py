"""Build the aggregate tables in docs/TABLES.md and results/aggregate.csv from the raw CSVs."""
import collections
import csv
import os
import statistics

R = "results"


def load(name):
    with open(os.path.join(R, f"{name}.csv")) as f:
        return list(csv.DictReader(f))


def mean(xs):
    return sum(xs) / len(xs)


def main():
    summary = load("summary")
    learn = load("learning")
    keep = load("retention")
    rout = load("routing")
    geo = load("geometry")
    cost = load("costs")

    arms = ["full", "no_halo", "halo50", "no_comm", "no_growth", "mono"]
    seeds = sorted({r["seed"] for r in summary})
    out = []
    w = out.append

    w("# P.U.L.S.E. — tables générées par `analysis.py`\n")
    w(f"Graines : {', '.join(seeds)}. Chaque chiffre vient des CSV de `results/`.\n")
    w("## 1. Résumé par bras (moyenne sur les graines, plage entre crochets)\n")
    w("| bras | H final | params | ms/pas | RSS max (MB) | acc. test min à l'apprentissage | "
      "perte T1-T3 | perte 8 tâches | rétention T1-T3 | pire tâche | part activée |")
    w("|---|---|---|---|---|---|---|---|---|---|---|")
    for a in arms:
        s = [r for r in summary if r["arm"] == a]
        f = lambda k: (mean([float(r[k]) for r in s]), min(float(r[k]) for r in s),
                       max(float(r[k]) for r in s))
        h = f("h_final"); p = f("params"); sp = f("sec_per_step"); m = f("peak_rss_mb")
        mn = f("min_task_acc"); l3 = f("loss_first3"); la = f("loss_all")
        fi = f("final_first3"); wo = f("worst_final"); ac = f("mean_active_frac")
        w(f"| `{a}` | {h[0]:.0f} | {p[0]:.0f} | {sp[0]*1000:.2f} | {m[0]:.0f} | "
          f"{mn[0]:.3f} [{mn[1]:.3f}; {mn[2]:.3f}] | {l3[0]:+.4f} | {la[0]:.4f} | "
          f"{fi[0]:.3f} | {wo[0]:.3f} | {ac[0]:.3f} |")
    w("")
    w("`perte T1-T3` = moyenne(T1,T2,T3) de (exactitude juste après apprentissage − exactitude finale).")
    w("`perte 8 tâches` = la même moyenne sur les 8 tâches.\n")

    w("## 2. Courbe de rétention, tâche par tâche (exactitude finale, moyenne sur les graines)\n")
    w("| bras | T1 | T2 | T3 | T4 | T5 | T6 | T7 | T8 | moyenne |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    for a in arms:
        s = [r for r in keep if r["arm"] == a]
        vals = []
        for t in range(1, 9):
            v = [float(r["acc_final"]) for r in s if int(r["task"]) == t]
            vals.append(mean(v))
        w(f"| `{a}` | " + " | ".join(f"{v:.3f}" for v in vals) + f" | {mean(vals):.3f} |")
    w("")

    w("## 3. Exactitude de test au moment de l'apprentissage (moyenne sur les graines)\n")
    w("| bras | T1 | T2 | T3 | T4 | T5 | T6 | T7 | T8 |")
    w("|---|---|---|---|---|---|---|---|---|")
    for a in arms:
        s = [r for r in learn if r["arm"] == a]
        vals = []
        for t in range(1, 9):
            v = [float(r["test_acc"]) for r in s if int(r["task"]) == t]
            vals.append(mean(v))
        w(f"| `{a}` | " + " | ".join(f"{v:.3f}" for v in vals) + " |")
    w("")

    w("## 4. Croissance : neurones ajoutés et utilisés par tâche (bras `full`)\n")
    w("| graine | ajoutés T1..T8 | total H | pas T1..T8 | actifs T1..T8 |")
    w("|---|---|---|---|---|")
    for sd in seeds:
        s = sorted([r for r in learn if r["arm"] == "full" and r["seed"] == sd],
                   key=lambda r: int(r["task"]))
        w(f"| {sd} | {[int(r['grown']) for r in s]} | {s[-1]['neurons']} | "
          f"{[int(r['steps']) for r in s]} | {[int(r['active']) for r in s]} |")
    tot = [int(sorted([r for r in learn if r["arm"] == "full" and r["seed"] == sd],
                      key=lambda r: int(r["task"]))[-1]["neurons"]) for sd in seeds]
    w(f"\nTotal : {min(tot)}–{max(tot)} neurones sur un plafond dur de 160 "
      f"(départ 16, blocs de 8).\n")

    w("## 5. Balayage du halo (moyenne sur les graines)\n")
    w("| halo | perte T1-T3 | perte 8 tâches | rétention moyenne | pire tâche | part activée par tâche |")
    w("|---|---|---|---|---|---|")
    for a, lab in [("no_halo", "0 %"), ("full", "25 %"), ("halo50", "50 %")]:
        s = [r for r in summary if r["arm"] == a]
        k = [r for r in keep if r["arm"] == a]
        vals = [mean([float(x["acc_final"]) for x in k if int(x["task"]) == t]) for t in range(1, 9)]
        w(f"| {lab} | {mean([float(r['loss_first3']) for r in s]):+.4f} | "
          f"{mean([float(r['loss_all']) for r in s]):.4f} | {mean(vals):.3f} | "
          f"{mean([float(r['worst_final']) for r in s]):.3f} | "
          f"{mean([float(r['mean_active_frac']) for r in s]):.3f} |")
    w("")

    w("## 6. Routeur (séparé du réseau principal)\n")
    w("| bras | exactitude symbole | tâches mal routées |")
    w("|---|---|---|")
    for a in arms:
        s = [r for r in rout if r["arm"] == a]
        ok = sum(1 for r in s if r["correct"] == "True")
        w(f"| `{a}` | {mean([float(r['router_acc']) for r in s]):.3f} | {len(s) - ok} / {len(s)} |")
    w("")

    w("## 7. Proximité et communication (bras `full`, graine 0)\n")
    w("| tâche | distance 2D moyenne | p(d) moyen | actifs / neurones |")
    w("|---|---|---|---|")
    for r in sorted([g for g in geo if g["arm"] == "full" and g["seed"] == "0"],
                    key=lambda r: int(r["task"])):
        w(f"| T{r['task']} | {float(r['mean_dist']):.3f} | {float(r['mean_p']):.3f} | "
          f"{r['active']} / {r['neurons']} |")
    w("")

    w("## 8. Coût par bras (graine 0)\n")
    w("| bras | paramètres | ms/pas | RSS max (MB) | durée du run (s) | H final |")
    w("|---|---|---|---|---|---|")
    for a in arms:
        s = [r for r in cost if r["arm"] == a and r["seed"] == "0"]
        if not s:
            continue
        r = s[0]
        w(f"| `{a}` | {r['params']} | {float(r['sec_per_step'])*1000:.2f} | "
          f"{float(r['peak_rss_mb']):.0f} | {float(r['wall_s']):.1f} | {r['h_final']} |")
    w("")

    text = "\n".join(out) + "\n"
    with open(os.path.join("docs", "TABLES.md"), "w") as f:
        f.write(text)
    print(text)

    with open(os.path.join(R, "aggregate.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["arm", "loss_first3", "loss_all", "final_first3", "mean_active_frac",
                     "router_acc", "h_final", "params", "sec_per_step", "rss_mb"])
        for a in arms:
            s = [r for r in summary if r["arm"] == a]
            wr.writerow([a] + [f"{mean([float(r[k]) for r in s]):.6f}" for k in
                               ("loss_first3", "loss_all", "final_first3",
                                "mean_active_frac", "router_acc", "h_final",
                                "params", "sec_per_step", "peak_rss_mb")])


if __name__ == "__main__":
    main()
