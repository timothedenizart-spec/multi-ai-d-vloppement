"""Aggregate phase-2 results, apply the pre-registered criterion, write docs/TABLES_V2.md."""
import collections
import csv
import os

R = "results_v2"


def load(name):
    with open(os.path.join(R, f"{name}.csv")) as f:
        return list(csv.DictReader(f))


def mean(xs):
    return sum(xs) / len(xs)


def main():
    summary = load("summary_v2")
    tasks = load("phase2_tasks")
    ret = load("retention_v2")
    router = load("router_v2")
    curves = load("curves_v2")
    costs = load("costs_v2")

    arms = ["A_all", "B_new", "C_top10", "D_top25", "E_rand25", "F_near25"]
    seeds = sorted({r["seed"] for r in summary})
    out = []
    w = out.append

    w("# P.U.L.S.E. v2 — tables générées par `analysis_phase2.py`\n")
    w(f"Graines : {', '.join(seeds)}. Tous les chiffres viennent de `results_v2/*.csv`.\n")

    w("## 1. Résumé par bras (moyenne sur les graines)\n")
    w("| bras | exactitude P2 | rétention P1 | ms/pas | params mis à jour | neurones entraînés | "
      "neurones ajoutés P2 | H final |")
    w("|---|---|---|---|---|---|---|---|")
    for a in arms:
        s = [r for r in summary if r["arm"] == a]
        f = lambda k: mean([float(r[k]) for r in s])
        w(f"| `{a}` | {f('phase2_acc'):.3f} | {f('phase1_retention'):.3f} | "
          f"{f('ms_per_step'):.2f} | {f('frac_params'):.2f} | {f('frac_neurons'):.2f} | "
          f"{f('grown_p2'):.0f} | {f('h_final'):.0f} |")
    w("")

    w("## 2. Exactitude de test par tâche de phase 2 (moyenne sur les graines)\n")
    w("| bras | T9 count7 | T10 count8 | T11 shapes3n | T12 shapes3nn | moyenne |")
    w("|---|---|---|---|---|---|")
    for a in arms:
        s = [r for r in tasks if r["arm"] == a and int(r["task"]) >= 9]
        vals = []
        for t in range(9, 13):
            v = [float(r["test_acc"]) for r in s if int(r["task"]) == t]
            vals.append(mean(v))
        w(f"| `{a}` | " + " | ".join(f"{v:.3f}" for v in vals) + f" | {mean(vals):.3f} |")
    w("")

    w("## 3. Rétention des 8 tâches de phase 1 (moyenne sur les graines)\n")
    w("| bras | T1 | T2 | T3 | T4 | T5 | T6 | T7 | T8 | moyenne |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    for a in arms:
        s = [r for r in ret if r["arm"] == a and r["phase"] == "1"]
        vals = []
        for t in range(1, 9):
            v = [float(r["acc"]) for r in s if int(r["task"]) == t]
            vals.append(mean(v))
        w(f"| `{a}` | " + " | ".join(f"{v:.3f}" for v in vals) + f" | {mean(vals):.3f} |")
    w("")

    w("## 4. Courbe : exactitude en phase 2 contre nombre de pas (moyenne des 4 tâches et des graines)\n")
    w("Toutes les tâches ont au moins 150 pas ; au-delà, seules certaines continuent (la moyenne")
    w("ne porte donc plus sur le même sous-ensemble).\n")
    w("| bras | 25 pas | 50 | 75 | 100 | 150 | 300 | final |")
    w("|---|---|---|---|---|---|---|---|")
    checkpoints = [25, 50, 75, 100, 150, 300]
    per_task = collections.defaultdict(dict)
    for r in curves:
        key = (r["arm"], r["seed"], r["task"])
        per_task[key][int(r["step"])] = float(r["acc"])
    for a in arms:
        vals = []
        for cp in checkpoints:
            got = []
            for (arm, seed, task), c in per_task.items():
                if arm != a:
                    continue
                steps = sorted(c)
                if steps[-1] < cp:
                    continue
                hit = [s for s in steps if s >= cp]
                got.append(c[hit[0]])
            vals.append(mean(got) if got else float("nan"))
        fin = [float(r["phase2_acc"]) for r in summary if r["arm"] == a]
        w(f"| `{a}` | " + " | ".join(f"{v:.3f}" for v in vals) + f" | {mean(fin):.3f} |")
    w("")

    w("## 5. Vitesse de convergence : pas nécessaires pour atteindre 0,80 sur la tâche\n")
    w("| bras | pas moyens | temps / temps de A | tâches < 0,80 |")
    w("|---|---|---|---|")
    ms = {(r["arm"], r["seed"]): float(r["ms_per_step"]) for r in summary}
    for a in arms:
        steps_hit, ratios, missed = [], [], 0
        for (arm, seed, task), c in per_task.items():
            if arm != a:
                continue
            st = sorted(c)
            hit = [s for s in st if c[s] >= 0.80]
            if not hit:
                missed += 1
                continue
            steps_hit.append(hit[0])
            a_key = ("A_all", seed, task)
            ca = per_task.get(a_key, {})
            sa = sorted(ca)
            ha = [s for s in sa if ca[s] >= 0.80]
            if ha:
                ratios.append((hit[0] * ms[(a, seed)]) /
                              (ha[0] * ms[("A_all", seed)]))
        w(f"| `{a}` | {mean(steps_hit):.0f} | {mean(ratios):.2f}× | "
          f"{missed} / {sum(1 for k in per_task if k[0] == a)} |")
    w("")

    w("## 6. Routeur sur les paires ambiguës (moyenne sur les graines)\n")
    w("| paire | exactitude | seuil 0,90 |")
    w("|---|---|---|")
    for pair in ["all", "T9_T10", "T11_T12", "T3_T11"]:
        v = [float(r["pair_acc"]) for r in router if r["pair"] == pair]
        label = "global (12 tâches)" if pair == "all" else pair.replace("_", " / ")
        w(f"| {label} | {mean(v):.3f} | {'oui' if mean(v) >= 0.9 else 'NON'} |")
    w("")
    w("Exactitude du routeur tâche par tâche (moyenne sur les graines) :\n")
    w("| tâche | " + " | ".join(f"T{k}" for k in range(1, 13)) + " |")
    w("|---|" + "---|" * 12)
    vals = []
    for k in range(1, 13):
        v = [float(r["pair_acc"]) for r in router if r["pair"] == f"T{k}"]
        vals.append(f"{mean(v):.3f}" if v else "—")
    w("| exactitude | " + " | ".join(vals) + " |")
    w("")

    # ---------------- criterion
    A = [r for r in summary if r["arm"] == "A_all"]
    E = [r for r in summary if r["arm"] == "E_rand25"]
    a_ms = mean([float(r["ms_per_step"]) for r in A])
    a_ret = mean([float(r["phase1_retention"]) for r in A])
    e_acc = mean([float(r["phase2_acc"]) for r in E])

    w("## 7. Application du critère (écrit dans PROTOCOL_V2 §6)\n")
    w(f"Référence A : {a_ms:.2f} ms/pas, rétention P1 {a_ret:.3f}. Hasard E : exactitude P2 {e_acc:.3f}.\n")
    w("| bras | 1. ms/pas ≤ 0,70×A | 2. rétention ≥ A−0,02 | 3. ≥ E+0,05 | 4. écart graines < gain | verdict |")
    w("|---|---|---|---|---|---|")
    verdicts = {}
    for a in ["C_top10", "D_top25", "F_near25"]:
        s = [r for r in summary if r["arm"] == a]
        acc = mean([float(r["phase2_acc"]) for r in s])
        msp = mean([float(r["ms_per_step"]) for r in s])
        rt = mean([float(r["phase1_retention"]) for r in s])
        spread = max(float(r["phase2_acc"]) for r in s) - min(float(r["phase2_acc"]) for r in s)
        gain = acc - e_acc
        c1 = msp <= 0.70 * a_ms
        c2 = rt >= a_ret - 0.02
        c3 = acc >= e_acc + 0.05
        c4 = spread < gain
        ok = c1 and c2 and c3 and c4
        verdicts[a] = ok
        mark = lambda b: "oui" if b else "**non**"
        w(f"| `{a}` | {mark(c1)} ({msp:.2f}) | {mark(c2)} ({rt:.3f}) | {mark(c3)} "
          f"({acc:.3f}) | {mark(c4)} ({spread:.3f} vs {gain:+.3f}) | "
          f"{'**RETENU**' if ok else 'REJETÉ'} |")
    w("")

    text = "\n".join(out) + "\n"
    with open(os.path.join("docs", "TABLES_V2.md"), "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
