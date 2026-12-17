"""Chiffrage paramètres et temps de la couche SG-JEPA (conception, formules exécutées).

Écrit mesures/chiffrage.json et chiffrage.csv. Les temps sont soit mesurés
(sources citées dans mesures), soit estimés par dérivation explicite ; aucun
temps estimé n'est présenté comme mesuré.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
AGENT = HERE.parent
MES = AGENT / "mesures"


def lin(i, o, b=True):
    return i * o + (o if b else 0)


# --- composants -------------------------------------------------------------
D_SOCLE = 48
D_Z = 256
D_PRED = 128
N_ACTIONS = 16
N_GRAV = 24          # 4 champs catégoriels one-hot (8+8+4+4)
D_COND = N_ACTIONS + N_GRAV

encoder = {
    "LayerNorm(48)": 2 * D_SOCLE,
    "Linear(48->256)": lin(D_SOCLE, D_Z),
    "Linear(256->256)": lin(D_Z, D_Z),
}
encoder_total = sum(encoder.values())

bridge = {
    "Linear(256->48)": lin(D_Z, D_SOCLE),
    "gate(48)": D_SOCLE,
}
bridge_total = sum(bridge.values())

action_enc = {
    "Conv1d(k=3, 40->128)": D_COND * 128 * 3 + 128,
    "Linear(128->256)": lin(128, D_Z),
}
action_total = sum(action_enc.values())

# GRU : 2 couches résiduelles, largeur 128.
# Chaque couche : prep = Linear(512->128) (latent 256 + condition 256), SiLU,
# GRU(128->128), résidu h + sortie. Tête d'entrée 256->128 et sortie 128->256.
gru_layer = lin(D_Z + D_Z, D_PRED) + 3 * (D_PRED * D_PRED + D_PRED * D_PRED + 2 * D_PRED)
gru = {
    "in_proj(256->128)": lin(D_Z, D_PRED),
    "2 x couche(prep 512->128 + GRU 128)": 2 * gru_layer,
    "out_proj(128->256)": lin(D_PRED, D_Z),
}
gru_total = sum(gru.values())

# SSM : même profondeur/largeur ; prep 512->128 + projection dt 128->128,
# B,C 128->16 chacune, A,D, out 128->128 par couche ; entrée/sortie comme GRU.
ssm_layer = (lin(D_Z + D_Z, D_PRED) + lin(D_PRED, D_PRED)
             + 2 * lin(D_PRED, 16, b=True) + 2 * D_PRED + lin(D_PRED, D_PRED))
ssm = {
    "in_proj(256->128)": lin(D_Z, D_PRED),
    "2 x couche(prep 512->128 + SSM selectif)": 2 * ssm_layer,
    "out_proj(128->256)": lin(D_PRED, D_Z),
}
ssm_total = sum(ssm.values())

# Transformer : 2 couches, d=128, 4 têtes, MLP 256, condition c_t concaténée
# dans l'entrée du MLP (384->256->128).
tf_layer = (4 * D_PRED * D_PRED) + lin(D_Z + D_PRED, 256) + lin(256, D_PRED) + 2 * D_PRED
tf = {
    "in_proj(256->128)": lin(D_Z, D_PRED),
    "2 x couche(attention 4x128 + MLP 384->256->128)": 2 * tf_layer,
    "out_proj(128->256)": lin(D_PRED, D_Z),
}
tf_total = sum(tf.values())

totals = {
    "encodeur_mot": encoder_total,
    "pont_injection": bridge_total,
    "encodeur_action_gravite": action_total,
    "predicteur_GRU": gru_total,
    "sg_jepa_GRU_total": encoder_total + bridge_total + action_total + gru_total,
    "predicteur_SSM": ssm_total,
    "sg_jepa_SSM_total": encoder_total + bridge_total + action_total + ssm_total,
    "predicteur_Transformer": tf_total,
    "sg_jepa_Transformer_total": encoder_total + bridge_total + action_total + tf_total,
}
SOCLE = 605538
totals["socle_plus_sg_jepa_GRU"] = SOCLE + totals["sg_jepa_GRU_total"]
totals["reference_d_mlp384"] = 642978
totals["d_mlp384_pont_seul"] = 642978 - SOCLE

# --- temps : sources mesurées ------------------------------------------------
mesures = {
    "socle_base_s0": {"s": 2499.2, "pas": 2800, "source": "repo/agents/assemblage-v7/work/base/base_s0_metrics.json : elapsed_s / 2800"},
    "socle_base_s1": {"s": 2488.3, "pas": 2800, "source": "base_s1_metrics.json"},
    "socle_base_s2": {"s": 2488.3, "pas": 2800, "source": "base_s2_metrics.json"},
    "accelerateur_abba_median_wall": {"s": 0.5381487, "pas": 1, "source": "accelerateur-exec/mesures/synthese.json : avant_apres.acc_ms_pas_median_wall / 1000 (40 pas)"},
    "accelerateur_abba_median_cpu": {"s": 0.515625, "pas": 1, "source": "synthese.json : acc_ms_pas_median_cpu / 1000"},
    "reference_abba_median_wall": {"s": 0.6650575, "pas": 1, "source": "synthese.json : ref_ms_pas_median_wall / 1000"},
    "verification_50pas_acc": {"s": 0.5097, "pas": 1, "source": "accelerateur-exec/RAPPORT.md §4 : médiane 509,7 ms acc sur 50 pas réels"},
    "verification_50pas_ref": {"s": 0.6315, "pas": 1, "source": "accelerateur-exec/RAPPORT.md §4 : médiane 631,5 ms réf"},
    "palier2_frozen": {"s": 2305.398, "pas": 400, "source": "work10/agents/etape10-palier2/work/run_palier2/trace.jsonl : socle_r1_s0_frozen wall_s / 400 (lot effectif 64, rejeu 20%, KD)"},
    "palier2_joint": {"s": 4000.198, "pas": 600, "source": "trace.jsonl : socle_r1_s0_joint compute_s / 600 (lot effectif 64)"},
    "ctrl_v7_joint": {"s": (551.0 + 466.6 + 481.9) / 3, "pas": 600, "source": "assemblage-v7 mesures/arm_ctrl_s{0,1,2}.json stages.joint.train_seconds (moyenne)"},
    "d_mlp384_v7_joint": {"s": (564.0 + 488.0 + 437.1) / 3, "pas": 600, "source": "assemblage-v7 mesures/arm_d_mlp384_s{0,1,2}.json stages.joint.train_seconds (moyenne)"},
    "d_mlp384_v7_frozen": {"s": (332.9 + 371.8 + 272.9) / 3, "pas": 800, "source": "assemblage-v7 ... stages.frozen.train_seconds (moyenne)"},
    "rss_socle_max": {"gib": 0.645050048828125, "source": "base_s0..s2_metrics.json peak_rss_gib (max 0,645)"},
    "rss_d_mlp384_max": {"gib": 1.200, "source": "assemblage-v7 RAPPORT.md : pic 1,200 GiB (d_mlp384 s1)"},
}

# --- temps : estimations dérivées -------------------------------------------
# Hypothèse explicite : le surcoût par pas de la couche (pooling mots + MLP
# encodeur + conv action + GRU sur ~64 mots par lot) est estimé à +15 à +30 %
# du temps d'un pas socle accéléré ; à remplacer par une mesure de 50 pas
# (script bench_sg_jepa.py de l'agent d'exécution) avant tout run long.
acc = mesures["accelerateur_abba_median_wall"]["s"]       # 0.538 s/pas
ref = mesures["socle_base_s0"]["s"] / 2800               # 0.8926 s/pas
cout_joint_hyp = {f"{pct}%": round(acc * (1 + pct / 100), 3) for pct in (15, 30)}
est = {
    "pas_socle_acc_mesure_s": round(acc, 3),
    "pas_socle_direct_mesure_s": round(ref, 3),
    "pas_sg_jepa_hypothese_s": cout_joint_hyp,
    "run_600_joint_sg_jepa_min_hyp": {k: round(600 * v / 60, 1) for k, v in cout_joint_hyp.items()},
    "run_600_joint_ctrl_min_mesure": round(mesures["ctrl_v7_joint"]["s"] / 60, 1),
    "run_600_joint_d_mlp384_min_mesure": round(mesures["d_mlp384_v7_joint"]["s"] / 60, 1),
    "run_800_frozen_d_mlp384_min_mesure": round(mesures["d_mlp384_v7_frozen"]["s"] / 60, 1),
    "granularite_palier2_socle_pas_s": round(mesures["palier2_frozen"]["s"] / mesures["palier2_frozen"]["pas"], 2),
    "note": "estimations dérivées ; le coût réel par pas doit être mesuré sur 50 pas avant les runs complets",
}

budget = [
    # bras, graines, pas_joint, pas_gele, temps_par_graine_min (hyp), source_temps
    {"bras": "ctrl (socle seul)", "graines": 3, "pas_joint": 600, "pas_gele": 0,
     "min_par_graine": round((mesures["ctrl_v7_joint"]["s"] + 115) / 60, 1), "source": "mesuré v7 (train + éval ~115 s)"},
    {"bras": "d_mlp384 (référence)", "graines": 3, "pas_joint": 600, "pas_gele": 800,
     "min_par_graine": round((mesures["d_mlp384_v7_joint"]["s"] + mesures["d_mlp384_v7_frozen"]["s"] + 115) / 60, 1),
     "source": "mesuré v7 (train + éval ~115 s)"},
    {"bras": "sg-jepa GRU (SIGReg + composition)", "graines": 3, "pas_joint": 600, "pas_gele": 800,
     "min_par_graine": round((600 * cout_joint_hyp["30%"] + 800 * 0.30 + 115) / 60, 1),
     "source": "estimé : +30 % par pas joint, 0,30 s/pas gelé, éval 115 s"},
    {"bras": "sg-jepa sans SIGReg (ablation)", "graines": 3, "pas_joint": 600, "pas_gele": 800,
     "min_par_graine": round((600 * cout_joint_hyp["30%"] + 800 * 0.30 + 115) / 60, 1),
     "source": "estimé, même coût que le bras principal"},
    {"bras": "sg-jepa sans composition (ablation)", "graines": 3, "pas_joint": 600, "pas_gele": 800,
     "min_par_graine": round((600 * cout_joint_hyp["30%"] + 800 * 0.30 + 115) / 60, 1),
     "source": "estimé, même coût que le bras principal"},
    {"bras": "sg-jepa SSM ou Transformer (variante)", "graines": 3, "pas_joint": 600, "pas_gele": 800,
     "min_par_graine": round((600 * cout_joint_hyp["30%"] + 800 * 0.30 + 115) / 60, 1),
     "source": "estimé, même coût que le bras principal"},
]
total_core_min = sum(b["min_par_graine"] * b["graines"] for b in budget[:3])
total_all_min = sum(b["min_par_graine"] * b["graines"] for b in budget)
budget_summary = {
    "coeur_3_bras_3_graines_h": round(total_core_min / 60, 1),
    "total_avec_ablations_et_variante_h": round(total_all_min / 60, 1),
    "workers_conseilles_pendant_palier2": 2,
    "note": "heures machine séquentielles 1 thread ; à 2 workers en parallèle le temps mural est divisé par ~2 si la RAM libre le permet",
}

MES.mkdir(parents=True, exist_ok=True)
out = {
    "parametres": {
        "encodeur_mot": encoder, "encodeur_mot_total": encoder_total,
        "pont_injection": bridge, "pont_injection_total": bridge_total,
        "encodeur_action_gravite": action_enc, "encodeur_action_gravite_total": action_total,
        "predicteur_GRU": gru, "predicteur_GRU_total": gru_total,
        "predicteur_SSM": ssm, "predicteur_SSM_total": ssm_total,
        "predicteur_Transformer": tf, "predicteur_Transformer_total": tf_total,
        "totaux": totals,
    },
    "temps_mesures": mesures,
    "temps_estimes": est,
    "budget": budget,
    "budget_resume": budget_summary,
}
(MES / "chiffrage.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

with (AGENT / "chiffrage.csv").open("w", newline="", encoding="utf-8") as fh:
    wr = csv.writer(fh)
    wr.writerow(["categorie", "composant", "valeur", "source"])
    for k, v in encoder.items():
        wr.writerow(["parametres", f"encodeur_mot::{k}", v, "formule"])
    for k, v in bridge.items():
        wr.writerow(["parametres", f"pont::{k}", v, "formule"])
    for k, v in action_enc.items():
        wr.writerow(["parametres", f"action::{k}", v, "formule"])
    for k, v in gru.items():
        wr.writerow(["parametres", f"GRU::{k}", v, "formule"])
    for k, v in ssm.items():
        wr.writerow(["parametres", f"SSM::{k}", v, "formule"])
    for k, v in tf.items():
        wr.writerow(["parametres", f"Transformer::{k}", v, "formule"])
    for k, v in totals.items():
        wr.writerow(["parametres", k, v, "formule"])
    for k, v in mesures.items():
        wr.writerow(["temps_mesure", k, v.get("s", v.get("gib")), v["source"]])
    for k, v in est.items():
        if isinstance(v, dict):
            for kk, vv in v.items():
                wr.writerow(["temps_estime", f"{k}::{kk}", vv, "estimation dérivée"])
        else:
            wr.writerow(["temps_estime", k, v, "estimation dérivée"])
    for b in budget:
        wr.writerow(["budget", b["bras"], b["min_par_graine"], b["source"]])
    for k, v in budget_summary.items():
        wr.writerow(["budget_resume", k, v, "dérivé"])

print(json.dumps(out["parametres"]["totaux"], indent=1))
print(json.dumps(est, indent=1))
print(json.dumps(budget_summary, indent=1))
print("budget par bras:", [(b["bras"], b["min_par_graine"]) for b in budget])
