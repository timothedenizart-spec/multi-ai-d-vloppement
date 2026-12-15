"""Rassemble les mesures des trois axes dans mesures/ et calcule l'invariance.

Usage : python collecter.py --runs /tmp/mt_etapes_runs --out mesures
"""
import argparse
import csv
import json
import os
import shutil
import struct

import bootstrap
from brique_etapes import (DECL_MEM_BPU, GUARD_BYTES, REC_MEM, compare_M,
                           compare_R, compare_T)


def jload(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="/tmp/mt_etapes_runs")
    ap.add_argument("--out", default="mesures")
    a = ap.parse_args()
    R = os.path.abspath(a.runs)
    O = os.path.abspath(a.out)
    os.makedirs(O, exist_ok=True)

    dirs = {
        ("M", "normal"): (R + "/normal_M", "metrics.json"),
        ("M", "etapes"): (R + "/stages_M/resultats", "metrics.json"),
        ("M", "paquets_p64"): (R + "/packets_M_p64", "metrics.json"),
        ("M", "paquets_defaut"): (R + "/packets_M_def", "metrics.json"),
        ("M", "paquets_4096"): (R + "/packets_M_scale", "metrics.json"),
        ("R", "normal"): (R + "/normal_R", "metrics.json"),
        ("R", "etapes"): (R + "/stages_R/resultats", "metrics.json"),
        ("R", "paquets_p16"): (R + "/packets_R_p16", "metrics.json"),
        ("R", "paquets_defaut"): (R + "/packets_R_def", "metrics.json"),
        ("T", "normal"): (R + "/normal_T", "metrics.json"),
        ("T", "etapes"): (R + "/stages_T/resultats", "metrics.json"),
        ("T", "paquets_p4"): (R + "/packets_T_p4", "metrics.json"),
        ("T", "paquets_defaut"): (R + "/packets_T_def", "metrics.json"),
    }
    met = {}
    for k, (d, fn) in dirs.items():
        p = os.path.join(d, fn)
        if os.path.exists(p):
            met[k] = jload(p)
            shutil.copy(p, os.path.join(O, f"{k[0]}_{k[1]}_metrics.json"))
    # tables et traces
    for axe in ("M", "R", "T"):
        src = R + f"/stages_{axe}/resultats/stages.csv"
        if os.path.exists(src):
            shutil.copy(src, os.path.join(O, f"etapes_{axe}_stages.csv"))
        tr = R + f"/stages_{axe}/resultats/trace.jsonl"
        if os.path.exists(tr):
            shutil.copy(tr, os.path.join(O, f"etapes_{axe}_trace.jsonl"))
    for axe, names in (("M", ("p64", "defaut")), ("R", ("p16", "defaut")), ("T", ("p4", "defaut"))):
        for n in names:
            d = {"M": {"p64": "packets_M_p64", "defaut": "packets_M_def"},
                 "R": {"p16": "packets_R_p16", "defaut": "packets_R_def"},
                 "T": {"p4": "packets_T_p4", "defaut": "packets_T_def"}}[axe][n]
            base = os.path.join(R, d)
            for f in ("parts.csv", "events.csv", "paquets.json"):
                p = os.path.join(base, f)
                if os.path.exists(p) and os.path.getsize(p) < 2_000_000:
                    shutil.copy(p, os.path.join(O, f"paquets_{axe}_{n}_{f}"))

    # invariance
    inv = {"M": {}, "R": {}, "T": {}}
    cmp_M = {"normal_vs_etapes": ("normal_M", "stages_M/resultats"),
             "normal_vs_paquets_p64": ("normal_M", "packets_M_p64"),
             "normal_vs_paquets_defaut": ("normal_M", "packets_M_def")}
    for name, (da, db) in cmp_M.items():
        inv["M"][name] = compare_M(os.path.join(R, da), os.path.join(R, db))
    # essai d'échelle : même opération, N=4096, un seul paquet (pas de référence normale à N=4096)
    inv["M"]["echelle_4096"] = {
        "n_ctx": 4096,
        "records_sha256": compare_M(os.path.join(R, "packets_M_scale"),
                                    os.path.join(R, "packets_M_scale"))["records_sha256_a"],
    }
    cmp_R = {"normal_vs_etapes": ("normal_R", "stages_R/resultats"),
             "normal_vs_paquets_p16": ("normal_R", "packets_R_p16"),
             "normal_vs_paquets_defaut": ("normal_R", "packets_R_def")}
    for name, (da, db) in cmp_R.items():
        inv["R"][name] = compare_R(os.path.join(R, da), os.path.join(R, db))
    cmp_T = {"normal_vs_etapes": ("normal_T", "stages_T/resultats"),
             "normal_vs_paquets_p4": ("normal_T", "packets_T_p4"),
             "normal_vs_paquets_defaut": ("normal_T", "packets_T_def")}
    for name, (da, db) in cmp_T.items():
        inv["T"][name] = compare_T(os.path.join(R, da), os.path.join(R, db))

    def ok_axe(axe):
        if axe == "M":
            return all(v["records_identiques"] and v["state_M_identique"] and v["state_S_identique"]
                       for k, v in inv[axe].items() if k != "echelle_4096")
        if axe == "R":
            return all(v["state_dict_identique"] and v["metrics_max_abs_diff"] == 0.0
                       for v in inv[axe].values())
        return all(v["records_identiques"] and v["state_V_identique"] for v in inv[axe].values())

    inv["resume"] = {
        "M_invariance_exacte": ok_axe("M"),
        "R_invariance_exacte": ok_axe("R"),
        "T_invariance_exacte": ok_axe("T"),
    }
    with open(os.path.join(O, "invariance.json"), "w", encoding="utf-8") as f:
        json.dump(inv, f, indent=1, ensure_ascii=False, default=str)

    # synthèse tabulaire
    rows = [["axe", "mode", "detail", "unites", "paquets", "pic_RSS_Mo", "vmhwm_Mo",
             "temps_wall_s", "temps_calcul_s", "marge_garde_Mo", "sha_sortie"]]
    for k, m in met.items():
        axe, mode = k
        vmh = m.get("vmhwm_Mo", (m.get("vmhwm_bytes", 0) or 0) / 1e6)
        pic = m.get("pic_RSS_Mo", m.get("peak_rss_Mo", m.get("rss_peak_sampled_Mo", vmh)))
        wall = m.get("wall_s")
        calc = m.get("compute_s", wall)
        if axe == "R":
            units = m.get("units_total", 3 * m.get("steps", 0))
        else:
            units = m.get("units_total", m.get("n_ctx", m.get("n_blocks", m.get("steps"))))
        sha = m.get("records_sha256", m.get("output_sha256", ""))
        if axe == "R":
            import hashlib
            import torch
            base = {"normal": "normal_R", "etapes": "stages_R/resultats",
                    "paquets_p16": "packets_R_p16", "paquets_defaut": "packets_R_def"}.get(mode)
            p = os.path.join(R, base or "", "model_state.pt")
            if os.path.exists(p):
                sd = torch.load(p, map_location="cpu", weights_only=False)
                h = hashlib.sha256()
                for kname in sorted(sd):
                    h.update(kname.encode("utf-8"))
                    h.update(sd[kname].detach().cpu().contiguous().numpy().tobytes())
                sha = h.hexdigest()
        ports = m.get("packets", m.get("stages"))
        rows.append([axe, mode, m.get("motif", ""), units, ports,
                     round(pic, 2) if pic is not None else "",
                     round(vmh, 2) if vmh else "",
                     round(wall, 3) if wall is not None else "",
                     round(calc, 3) if calc is not None else "",
                     round((GUARD_BYTES - (pic or 0) * 1e6) / 1e6, 1),
                     sha])
    with open(os.path.join(O, "synthese.csv"), "w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows(rows)

    # capacité sous la garde 5,80 Go
    ver = jload(os.path.join(O, "verifs.json")) if os.path.exists(os.path.join(O, "verifs.json")) else {}
    ms = met.get(("M", "paquets_4096"), {})
    cap = {
        "garde_octets": GUARD_BYTES,
        "budget_gouverneur_octets": int(0.80 * GUARD_BYTES),
        "bpu_declare_octets": DECL_MEM_BPU,
        "record_disque_octets": REC_MEM,
        "gros_paquet_info": ver.get("gros_paquet", {}),
    }
    if ms:
        usable = min(0.80 * GUARD_BYTES - ms["rss_start_Mo"] * 1e6,
                     0.80 * 8_321_654_784) - 2 * 64 * 1024 * 1024
        bpu_eff = ms["bytes_per_unit_effective"]
        cap.update({
            "essai_4096": {
                "contextes": ms["n_ctx"], "paquets": ms["packets"],
                "pic_RSS_Mo": ms["rss_peak_sampled_Mo"],
                "temps_s": ms["wall_s"], "sortie_disque_Mo": ms["disk_output_bytes"] / 1e6,
                "bpu_effectif_octets": bpu_eff,
                "octets_par_contexte_mesures": (ms["rss_peak_sampled_Mo"] - ms["rss_start_Mo"])
                * 1e6 / ms["n_ctx"],
            },
            "budget_utile_octets": usable,
            "capacite_contextes_par_paquet_declare": int(usable // DECL_MEM_BPU),
            "capacite_contextes_par_paquet_effectif": int(usable // bpu_eff),
            "disque_disponible_mesure_octets": ms.get("disk_checked_available_start", 0),
            "capacite_contextes_sur_disque": int(ms.get("disk_checked_available_start", 0) // REC_MEM),
        })
    with open(os.path.join(O, "capacite.json"), "w", encoding="utf-8") as f:
        json.dump(cap, f, indent=1, ensure_ascii=False)
    print(json.dumps({"invariance": inv["resume"], "capacite": cap}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
