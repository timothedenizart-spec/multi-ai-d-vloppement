"""Agrege les mesures JSON/CSV et verifie les egalites, produit mesures/synthese.{json,csv}."""
from __future__ import annotations

import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
M = HERE.parent / "mesures"


def lire(nom):
    p = M / nom
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def main():
    ref = lire("reference.json")
    va = lire("ventilation_accelere.json")
    ver = lire("verification.json")
    ab = lire("avant_apres.json")
    p2r = lire("palier2_ref.json")
    p2a = lire("palier2_acc.json")
    p2rep = lire("palier2_acc_reprise.json")
    ve = lire("verification_eval.json")
    mc = ver["modele_complet"]
    reprise = ver["reprise"]
    p2_paires = list(zip(p2r["rows"], p2a["rows"]))
    p2_rep_paire = (p2a["rows"][-1], p2rep["rows"][0])
    synthese = {
        "identite": {
            "lots_FluxLots": ver["lots"]["egal"],
            "delta_isole_sortie_grads": all([ver["delta_isole"]["sortie_egale"],
                                             ver["delta_isole"]["grad_x_egal"],
                                             ver["delta_isole"]["grads_params_egaux"]]),
            "modele_50_pas_pertes_egales": mc["pertes_egales"],
            "modele_50_pas_gnorms_egaux": mc["gnorms_egaux"],
            "modele_50_pas_hash_modele_egal": mc["hash_modele_egal"],
            "modele_50_pas_hash_opt_egal": mc["hash_opt_egal"],
            "modele_50_pas_hash_grads_egal": mc["hash_grads_egal"],
            "nb_pas_verifies": mc["pas"],
            "hash_modele_48_pas_avant_apres": ab["identite"]["hash_modele_egal"],
            "eval_val_512_fenetres_egales": ver["evaluation"]["val_metriques_egales"],
            "eval_phrases40_egales": ver["evaluation"]["phrases40_egales"],
            "eval_avant_apres_val_512_egales": ab["evaluation"]["metriques_egales"],
            "eval_test40_egales": ve["test40"]["egales"] if ve else None,
            "eval_test_large_egales": ve["test_large"]["egales"] if ve else None,
            "eval_test_ext_462_egales": ve["test_ext"]["egales"] if ve else None,
            "reprise_socle_pertes_egales": reprise["pertes_reprise_egales"],
            "reprise_socle_hash_modele_egal": reprise["hash_modele_egal"],
            "reprise_socle_hash_opt_egal": reprise["hash_opt_egal"],
            "palier2_pertes_ce_kd_gnorm_egales": all(
                (r["ce"], r["kd"], r["loss"], r["grad_norm"])
                == (a["ce"], a["kd"], a["loss"], a["grad_norm"]) for r, a in p2_paires
            ),
            "palier2_hash_modele_egal": p2r["hash_modele"] == p2a["hash_modele"],
            "palier2_hash_opt_egal": p2r["hash_opt"] == p2a["hash_opt"],
            "palier2_hash_teacher_egal": p2r["hash_teacher"] == p2a["hash_teacher"],
            "palier2_reprise_pertes_egales": all(
                (r["ce"], r["kd"], r["loss"], r["grad_norm"])
                == (a["ce"], a["kd"], a["loss"], a["grad_norm"]) for r, a in [p2_rep_paire]
            ),
            "palier2_reprise_hash_modele_egal": p2a["hash_modele"] == p2rep["hash_modele"],
            "palier2_reprise_hash_opt_egal": p2a["hash_opt"] == p2rep["hash_opt"],
        },
        "reference": {
            "pas": ref["run_reference"]["pas"],
            "total_s": ref["run_reference"]["total_s"],
            "s_par_pas_median": ref["run_reference"]["s_par_pas_median"],
            "s_par_pas_moyen": ref["run_reference"]["s_par_pas_moyen"],
            "rss_pic_gib": ref["run_reference"]["rss_pic_gib"],
            "ventilation_ms_median": {k: v["median_ms"] for k, v in
                                      ref["ventilation_pas"]["parties"].items()},
            "checkpoint": ref["checkpoint"],
            "eval_512_s": ref["evaluation"]["secondes_ref"],
            "eval_val_512_loss": ref["evaluation"]["val_loss"],
            "hash_modele": ref["run_reference"]["hash_modele"],
        },
        "avant_apres": {
            "pas_par_mode": ab["ref"]["pas"],
            "ref_total_wall_s": ab["ref"]["s_total_wall"],
            "acc_total_wall_s": ab["acc"]["s_total_wall"],
            "ref_ms_pas_median_wall": ab["ref"]["ms_pas_median_wall"],
            "acc_ms_pas_median_wall": ab["acc"]["ms_pas_median_wall"],
            "ref_ms_pas_median_cpu": ab["ref"]["ms_pas_median_cpu"],
            "acc_ms_pas_median_cpu": ab["acc"]["ms_pas_median_cpu"],
            "acceleration_wall_median": ab["acceleration"]["wall_median"],
            "acceleration_wall_total": ab["acceleration"]["wall_total"],
            "acceleration_cpu_median": ab["acceleration"]["cpu_median"],
            "rss_pic_gib_processus": ab["rss_pic_processus_gib"],
            "rss_avant_gib": ref["run_reference"]["rss_pic_gib"],
            "rss_apres_gib": ver["modele_complet"]["rss_pic_acc_gib"],
            "eval_512_ref_s": ab["evaluation"]["ref_secondes"],
            "eval_512_acc_chaud_s": ab["evaluation"]["acc_chaud_secondes"],
            "eval_512_acceleration": ab["evaluation"]["acceleration_eval_chaud"],
            "checkpoint_octets": ab["disque"]["ref"]["checkpoint_octets"],
            "corpus_octets": ab["disque"]["corpus_octets"],
        },
        "palier2": {
            "pas_par_mode": 2,
            "ref_total_wall_s": p2r["total_s_wall"],
            "acc_total_wall_s": p2a["total_s_wall"],
            "acceleration_wall": p2r["total_s_wall"] / p2a["total_s_wall"],
            "ref_s_wall": [r["s_wall"] for r in p2r["rows"]],
            "acc_s_wall": [r["s_wall"] for r in p2a["rows"]],
            "ref_rss_pic_gib": p2r["rss_pic_gib"],
            "acc_rss_pic_gib": p2a["rss_pic_gib"],
            "hash_modele": p2a["hash_modele"],
            "checkpoint_octets": p2a.get("checkpoint_octets"),
            "checkpoint_save_ms": p2a.get("checkpoint_save_ms"),
        },
        "ventilation_accelere_ms_median": {k: v["median_ms"] for k, v in
                                          va["ventilation_pas"]["parties"].items()},
    }
    (M / "synthese.json").write_text(json.dumps(synthese, ensure_ascii=False, indent=2),
                                     encoding="utf-8")
    lignes = [
        ("identite_tous_verifiee", all(v for k, v in synthese["identite"].items()
                                       if isinstance(v, bool))),
        ("ref_pas", synthese["reference"]["pas"]),
        ("ref_s_par_pas", synthese["reference"]["s_par_pas_median"]),
        ("acc_s_par_pas", synthese["avant_apres"]["acc_ms_pas_median_wall"] / 1000),
        ("acceleration_wall_median", synthese["avant_apres"]["acceleration_wall_median"]),
        ("acceleration_cpu_median", synthese["avant_apres"]["acceleration_cpu_median"]),
        ("acceleration_palier2", synthese["palier2"]["acceleration_wall"]),
        ("rss_ref_gib", synthese["reference"]["rss_pic_gib"]),
        ("rss_acc_gib", synthese["avant_apres"]["rss_apres_gib"]),
        ("eval_512_ref_s", synthese["avant_apres"]["eval_512_ref_s"]),
        ("eval_512_acc_s", synthese["avant_apres"]["eval_512_acc_chaud_s"]),
        ("eval_acceleration", synthese["avant_apres"]["eval_512_acceleration"]),
        ("checkpoint_octets", synthese["avant_apres"]["checkpoint_octets"]),
    ]
    with (M / "synthese.csv").open("w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["cle", "valeur"])
        wr.writerows(lignes)
    print(json.dumps(synthese["identite"], indent=2))
    print("synthese:", dict(lignes))


if __name__ == "__main__":
    main()
