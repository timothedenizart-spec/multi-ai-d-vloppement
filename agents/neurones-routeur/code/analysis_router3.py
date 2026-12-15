"""Aggregate router results, apply the v3 criterion, write docs/TABLES_V3.md."""
import collections
import csv
import os

R = "results_v3"


def load():
    with open(os.path.join(R, "route3.csv")) as f:
        return list(csv.DictReader(f))


def mean(xs):
    return sum(xs) / len(xs)


def spread(xs):
    return max(xs) - min(xs)


def main():
    rows = load()
    arms = ["R0_v2", "R1_rich", "R2_fewshot", "R3_contrastive"]
    labels = {"R0_v2": "R0 référence (52 valeurs)", "R1_rich": "R1 description riche (97)",
              "R2_fewshot": "R2 K exemples étiquetés", "R3_contrastive": "R3 contrastif + 1-PPV"}
    groups = collections.defaultdict(list)
    for r in rows:
        groups[(r["arm"], int(r["n_examples"]))].append(r)

    out = []
    w = out.append
    w("# P.U.L.S.E. v3 — routeur : tables générées par `analysis_router3.py`\n")
    w("3 graines, 12 lots de test indépendants par tâche (144 décisions par bras).\n")
    w("## 1. Exactitude par bras et par nombre d'exemples\n")
    w("| bras | exemples | global | T11/T12 | T3/T11 | écart graines (global) |")
    w("|---|---|---|---|---|---|")
    for a in arms:
        for n in sorted(k[1] for k in groups if k[0] == a):
            g = groups[(a, n)]
            gl = [float(r["acc_global"]) for r in g]
            p1 = [float(r["acc_T11_T12"]) for r in g]
            p2 = [float(r["acc_T3_T11"]) for r in g]
            w(f"| `{a}` | {n} | {mean(gl):.3f} | {mean(p1):.3f} | {mean(p2):.3f} | "
              f"{spread(gl):.3f} |")
    w("")

    ref = groups[("R0_v2", 64)]
    ref_gl = mean([float(r["acc_global"]) for r in ref])
    ref_pair = mean([float(r["acc_T11_T12"]) for r in ref])

    w("## 2. Application du critère (PROTOCOL_V3 §4)\n")
    w(f"Référence R0 (64 exemples, routeur v2) : global {ref_gl:.3f}, paire T11/T12 "
      f"{ref_pair:.3f}.\n")
    w("| bras | meilleur réglage | global | T11/T12 | ≥ 0,90 paire | ≥ 0,90 global | "
      "écart < gain | verdict |")
    w("|---|---|---|---|---|---|---|---|")
    verdicts = {}
    for a in ["R1_rich", "R2_fewshot", "R3_contrastive"]:
        best = None
        for (arm, n), g in groups.items():
            if arm != a:
                continue
            p = mean([float(r["acc_T11_T12"]) for r in g])
            gl = mean([float(r["acc_global"]) for r in g])
            if best is None or (p + gl) > best[0]:
                best = (p + gl, n, p, gl, g)
        _, n, p, gl, g = best
        gain = gl - ref_gl
        sd = spread([float(r["acc_global"]) for r in g])
        c1 = p >= 0.90
        c2 = gl >= 0.90
        c3 = sd < gain
        ok = c1 and c2 and c3
        verdicts[a] = ok
        mark = lambda b: "oui" if b else "**non**"
        w(f"| `{a}` | {n} | {gl:.3f} | {p:.3f} | {mark(c1)} | {mark(c2)} | "
          f"{mark(c3)} ({sd:.3f} < {gain:.3f}) | {'**RETENU**' if ok else 'REJETÉ'} |")
    w("")
    w("Note : la référence R0 elle-même passe le critère dès 256 exemples "
      "(voir §1), avec le même score que R1 au même nombre d'exemples. ")
    w("Le gain vient donc du nombre d'exemples, pas de la richesse du descripteur.\n")

    w("## 3. Coût\n")
    w("| bras | paramètres | ms par décision | exemples nécessaires | étiquette |")
    w("|---|---|---|---|---|")
    for a in ["R0_v2", "R1_rich", "R2_fewshot", "R3_contrastive"]:
        g = [r for (arm, n), v in groups.items() if arm == a for r in v]
        params = sorted({int(r["params"]) for r in g})
        ms = sorted({float(r["ms_decision"]) for r in g})
        need = sorted({int(r["n_examples"]) for r in g})
        lab = "oui" if any(r["labelled"] == "1" for r in g) else "non"
        w(f"| `{a}` | {params} | {ms[0]:.2f}–{ms[-1]:.2f} | {need} | {lab} |")
    w("")

    text = "\n".join(out) + "\n"
    with open(os.path.join("docs", "TABLES_V3.md"), "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
