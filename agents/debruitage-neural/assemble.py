"""Assemble les resultats bruts (results/*.json) en un seul results/resultats.json et imprime les tableaux."""
import json
import os

from config import RESULTS_DIR
import signals

CONDS = signals.CONDITIONS


def load(name):
    path = os.path.join(RESULTS_DIR, name)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def g(metrics_cond):
    return metrics_cond["gain"]["moyenne"]


def main():
    stages = load("stages.json")
    single = load("single.json")
    diag = load("diag.json")
    compare = load("compare.json")

    final = {
        "conditions": CONDS,
        "snr_nominal_db": signals.NOMINAL_SNR,
        "info_modele": compare["info_modele"] if compare else (stages or {}).get("info_modele"),
        "etapes": stages,
        "single": single,
        "diagonale": diag,
        "comparaison": compare,
    }
    out = {}
    if stages:
        out["instantanes_etapes"] = {k: v["eval_test"] for k, v in stages["etapes"].items()}
    if single:
        out["single_total"] = single["eval_test"]
    if diag:
        out["diagonale"] = {k: v["eval_test"] for k, v in diag.items()}
    if compare:
        for name, d in compare["classiques"].items():
            out[name] = d["metriques"]
        out["cascade_complete"] = compare["cascade_complete"]
        out["cascade_anticipee"] = compare["cascade_anticipee"]

    with open(os.path.join(RESULTS_DIR, "resultats.json"), "w", encoding="utf-8") as f:
        json.dump(final, f, indent=2, ensure_ascii=False)

    # ---- tableaux texte ----
    def table(title, rows):
        print("\n### " + title)
        print("| methode | " + " | ".join(CONDS) + " |")
        print("|---|" + "---|" * len(CONDS))
        for label, m in rows:
            if m is None:
                continue
            cells = []
            for c in CONDS:
                if c in m:
                    cells.append(f"{g(m[c]):+.2f} ± {m[c]['gain']['ecart_type']:.2f}")
                else:
                    cells.append("n/a")
            print(f"| {label} | " + " | ".join(cells) + " |")

    rows = []
    if stages:
        for k in ["etape1", "etape2", "etape3"]:
            if k in stages["etapes"]:
                rows.append((f"{k} (fin)", stages["etapes"][k]["eval_test"]))
    if single:
        rows.append(("single_total (750 pas)", single["eval_test"]))
    if diag:
        for k in sorted(diag):
            rows.append((k, diag[k]["eval_test"]))
    table("Gain de SNR (dB) sur le test, moyenne ± ecart-type sur 3 graines", rows)

    rows = []
    if compare:
        for name, d in compare["classiques"].items():
            rows.append((name, d["metriques"]))
        rows.append(("cascade complete", compare["cascade_complete"]))
        rows.append(("cascade sortie anticipee", compare["cascade_anticipee"]))
    table("Classiques et cascade", rows)

    print("\n### RMSE sur le test (moyenne sur 3 graines)")
    rows = []
    if stages:
        for k in ["etape1", "etape2", "etape3"]:
            if k in stages["etapes"]:
                rows.append((f"{k} (fin)", stages["etapes"][k]["eval_test"]))
    if single:
        rows.append(("single_total", single["eval_test"]))
    if compare:
        for name, d in compare["classiques"].items():
            rows.append((name, d["metriques"]))
    print("| methode | " + " | ".join(CONDS) + " |")
    print("|---|" + "---|" * len(CONDS))
    for label, m in rows:
        if m is None:
            continue
        print(f"| {label} | " + " | ".join(f"{m[c]['rmse']['moyenne']:.4f}" for c in CONDS) + " |")

    print("\n[ecrit] results/resultats.json")


if __name__ == "__main__":
    main()
