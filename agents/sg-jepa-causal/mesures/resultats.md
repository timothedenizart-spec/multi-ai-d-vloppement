# Resultats SG-JEPA (genere par src/aggregate_sgjepa.py)

## Moyennes par bras (moyenne ± ecart-type ddof=0, n=3)

| metrique | ctrl | d_mlp384 | sgjepa_gru |
|---|---|---|---|
| bpc_large | 1.869615 ± 0.003001 | 1.856749 ± 0.002854 | 1.866861 ± 0.004696 |
| bpc_ext | 2.022815 ± 0.008991 | 2.011557 ± 0.008519 | 2.018512 ± 0.009437 |
| val_bpc_full | 1.921774 ± 0.004267 | 1.910766 ± 0.003610 | 1.916408 ± 0.004472 |
| val_bpc_sub256 | 1.893176 ± 0.003980 | 1.882645 ± 0.002991 | 1.887911 ± 0.004242 |
| retrieval_train_global | 0.074074 ± 0.007554 | 0.074074 ± 0.007554 | 0.002963 ± 0.002095 |
| retrieval_G1 | 0.037500 ± 0.005893 | 0.037500 ± 0.005893 | 0.037500 ± 0.003402 |
| retrieval_G2 | 0.816667 ± 0.062361 | 0.816667 ± 0.062361 | 0.100000 ± 0.040825 |
| retrieval_analogie | 0.238994 ± 0.037997 | 0.238994 ± 0.037997 | 0.015723 ± 0.011766 |
| retrieval_transformation | 0.009091 ± 0.007423 | 0.009091 ± 0.007423 | 0.015152 ± 0.004285 |
| retrieval_temps | 0.266667 ± 0.058926 | 0.266667 ± 0.058926 | 0.233333 ± 0.023570 |
| retrieval_negation | 0.958333 ± 0.029463 | 0.958333 ± 0.029463 | 0.229167 ± 0.058926 |
| retrieval_categorie | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 | 0.016949 ± 0.013839 |
| probe_categorie | 0.203704 ± 0.052378 | 0.203704 ± 0.052378 | 0.240741 ± 0.069290 |
| probe_ordre | 1.000000 ± 0.000000 | 1.000000 ± 0.000000 | 1.000000 ± 0.000000 |
| probe_temps | 1.000000 ± 0.000000 | 1.000000 ± 0.000000 | 0.923077 ± 0.062807 |
| probe_negation | 1.000000 ± 0.000000 | 1.000000 ± 0.000000 | 1.000000 ± 0.000000 |
| composition_mse | n/a | n/a | 0.001423 ± 0.000349 |
| inverse_mse | n/a | n/a | 0.034164 ± 0.005645 |
| noncomm_diff | n/a | n/a | 0.249046 ± 0.098086 |
| pertes_latentes_mse | n/a | n/a | 0.059529 ± 0.014267 |

## Hasards calcules

```json
{
  "retrieval": {
    "train_global": {
      "n": 221,
      "candidats": 225,
      "hasard_exact_tirage_uniforme": 0.006656611362493717,
      "hasard_aleatoire_10000": 0.0066131221719457015,
      "hasard_aleatoire_10000_std": 0.005480005573721646
    },
    "analogie": {
      "n": 53,
      "candidats": 106,
      "hasard_exact_tirage_uniforme": 0.018867924528301886,
      "hasard_aleatoire_10000": 0.018683018867924527,
      "hasard_aleatoire_10000_std": 0.01864112710630773
    },
    "transformation": {
      "n": 57,
      "candidats": 110,
      "hasard_exact_tirage_uniforme": 0.017543859649122806,
      "hasard_aleatoire_10000": 0.01786140350877193,
      "hasard_aleatoire_10000_std": 0.01750146095999051
    },
    "temps": {
      "n": 40,
      "candidats": 40,
      "hasard_exact_tirage_uniforme": 0.025,
      "hasard_aleatoire_10000": 0.0252725,
      "hasard_aleatoire_10000_std": 0.024410310193645635
    },
    "negation": {
      "n": 16,
      "candidats": 16,
      "hasard_exact_tirage_uniforme": 0.0625,
      "hasard_aleatoire_10000": 0.06194375,
      "hasard_aleatoire_10000_std": 0.059961601971073954
    },
    "categorie": {
      "n": 55,
      "candidats": 59,
      "hasard_exact_tirage_uniforme": 0.018181818181818174,
      "hasard_aleatoire_10000": 0.018565454545454548,
      "hasard_aleatoire_10000_std": 0.01799591128952618
    },
    "G1": {
      "n": 238,
      "candidats": 240,
      "hasard_exact_tirage_uniforme": 0.02713585434173669,
      "hasard_aleatoire_10000": 0.02702310924369748,
      "hasard_aleatoire_10000_std": 0.010460166311631996
    },
    "G1_analogie": {
      "n": 119,
      "candidats": 240,
      "hasard_exact_tirage_uniforme": 0.02706582633053221,
      "hasard_aleatoire_10000": 0.02720420168067227,
      "hasard_aleatoire_10000_std": 0.014742065235066555
    },
    "G1_transformation": {
      "n": 119,
      "candidats": 240,
      "hasard_exact_tirage_uniforme": 0.027205882352941167,
      "hasard_aleatoire_10000": 0.027085714285714282,
      "hasard_aleatoire_10000_std": 0.014726712162812612
    },
    "G1_temps": null,
    "G1_negation": null,
    "G1_categorie": null,
    "G2": {
      "n": 20,
      "candidats": 20,
      "hasard_exact_tirage_uniforme": 0.08000000000000002,
      "hasard_aleatoire_10000": 0.07905,
      "hasard_aleatoire_10000_std": 0.060560692697491494
    },
    "G2_analogie": {
      "n": 6,
      "candidats": 12,
      "hasard_exact_tirage_uniforme": 0.16666666666666666,
      "hasard_aleatoire_10000": 0.16666666666666666,
      "hasard_aleatoire_10000_std": 0.15260697523012798
    },
    "G2_transformation": {
      "n": 6,
      "candidats": 12,
      "hasard_exact_tirage_uniforme": 0.16666666666666666,
      "hasard_aleatoire_10000": 0.16556666666666664,
      "hasard_aleatoire_10000_std": 0.15232972643432258
    },
    "G2_temps": null,
    "G2_negation": null,
    "G2_categorie": {
      "n": 8,
      "candidats": 8,
      "hasard_exact_tirage_uniforme": 0.125,
      "hasard_aleatoire_10000": 0.12305,
      "hasard_aleatoire_10000_std": 0.11658933270243896
    },
    "G3": null,
    "G3_analogie": null,
    "G3_transformation": null,
    "G3_temps": null,
    "G3_negation": null,
    "G3_categorie": null
  },
  "probes": {
    "categorie": {
      "n_train": 37,
      "n_test": 18,
      "n_classes_train": 10,
      "classes_train": [
        "adjectif",
        "adverbe",
        "animal",
        "batiment",
        "couleur",
        "jour",
        "meuble",
        "mois",
        "preposition",
        "verbe"
      ],
      "majorite_train": 0.13513513513513514,
      "majorite_test": 0.16666666666666666,
      "uniforme": 0.1,
      "hasard_aleatoire_10000": 0.10114444444444445,
      "hasard_aleatoire_10000_std": 0.07136274142854611,
      "sonde_degeneree_une_classe": false,
      "compteurs_train": {
        "animal": 5,
        "meuble": 4,
        "batiment": 4,
        "couleur": 4,
        "jour": 5,
        "mois": 5,
        "verbe": 2,
        "adjectif": 2,
        "adverbe": 3,
        "preposition": 3
      },
      "compteurs_test": {
        "animal": 3,
        "meuble": 2,
        "batiment": 2,
        "couleur": 2,
        "jour": 2,
        "mois": 2,
        "verbe": 2,
        "adjectif": 1,
        "adverbe": 1,
        "preposition": 1
      }
    },
    "ordre": {
      "n_train": 15,
      "n_test": 15,
      "n_classes_train": 1,
      "classes_train": [
        "correct"
      ],
      "majorite_train": 1.0,
      "majorite_test": 1.0,
      "uniforme": 1.0,
      "hasard_aleatoire_10000": 1.0,
      "hasard_aleatoire_10000_std": 0.0,
      "sonde_degeneree_une_classe": true,
      "compteurs_train": {
        "correct": 15
      },
      "compteurs_test": {
        "correct": 15
      }
    },
    "temps": {
      "n_train": 27,
      "n_test": 13,
      "n_classes_train": 2,
      "classes_train": [
        "present_futur",
        "present_imparfait"
      ],
      "majorite_train": 0.5185185185185185,
      "majorite_test": 0.5384615384615384,
      "uniforme": 0.5,
      "hasard_aleatoire_10000": 0.49903076923076933,
      "hasard_aleatoire_10000_std": 0.13980208411140904,
      "sonde_degeneree_une_classe": false,
      "compteurs_train": {
        "present_futur": 13,
        "present_imparfait": 14
      },
      "compteurs_test": {
        "present_futur": 7,
        "present_imparfait": 6
      }
    },
    "negation": {
      "n_train": 11,
      "n_test": 5,
      "n_classes_train": 1,
      "classes_train": [
        "affirmative_negative"
      ],
      "majorite_train": 1.0,
      "majorite_test": 1.0,
      "uniforme": 1.0,
      "hasard_aleatoire_10000": 1.0,
      "hasard_aleatoire_10000_std": 0.0,
      "sonde_degeneree_une_classe": true,
      "compteurs_train": {
        "affirmative_negative": 11
      },
      "compteurs_test": {
        "affirmative_negative": 5
      }
    }
  },
  "methode": "retrieval : tirage uniforme parmi les latents candidats, hasard exact + moyenne sur 10000 tirages ; sondes : majorite train/test, uniforme, tirage aleatoire 10000 ; seuils a p + 2*SE_binomiale"
}
```

## Ecarts apparies (delta = X - Y, SE, gagnantes, t, p bilateral)

### d_mlp384_minus_ctrl

| metrique | delta | SE | gagnantes | t | p | par graine |
|---|---:|---:|---:|---:|---:|---|
| bpc_large | -0.012866 | 0.000190 | 3/3 | -67.84 | 0.0002172 | -0.012508, -0.013153, -0.012936 |
| bpc_ext | -0.011259 | 0.000741 | 3/3 | -15.20 | 0.004302 | -0.009777, -0.011996, -0.012003 |
| val_bpc_full | -0.011009 | 0.000590 | 3/3 | -18.67 | 0.002856 | -0.010026, -0.012064, -0.010936 |
| val_bpc_sub256 | -0.010531 | 0.000805 | 3/3 | -13.09 | 0.005788 | -0.009274, -0.012030, -0.010289 |
| retrieval_train_global | +0.000000 | 0.000000 | 0/3 | n/a | n/a | +0.000000, +0.000000, +0.000000 |
| retrieval_G1 | +0.000000 | 0.000000 | 0/3 | n/a | n/a | +0.000000, +0.000000, +0.000000 |
| retrieval_G2 | +0.000000 | 0.000000 | 0/3 | n/a | n/a | +0.000000, +0.000000, +0.000000 |
| retrieval_analogie | +0.000000 | 0.000000 | 0/3 | n/a | n/a | +0.000000, +0.000000, +0.000000 |
| retrieval_transformation | +0.000000 | 0.000000 | 0/3 | n/a | n/a | +0.000000, +0.000000, +0.000000 |
| retrieval_temps | +0.000000 | 0.000000 | 0/3 | n/a | n/a | +0.000000, +0.000000, +0.000000 |
| retrieval_negation | +0.000000 | 0.000000 | 0/3 | n/a | n/a | +0.000000, +0.000000, +0.000000 |
| retrieval_categorie | +0.000000 | 0.000000 | 0/3 | n/a | n/a | +0.000000, +0.000000, +0.000000 |
| probe_categorie | +0.000000 | 0.000000 | 0/3 | n/a | n/a | +0.000000, +0.000000, +0.000000 |
| probe_ordre | +0.000000 | 0.000000 | 0/3 | n/a | n/a | +0.000000, +0.000000, +0.000000 |
| probe_temps | +0.000000 | 0.000000 | 0/3 | n/a | n/a | +0.000000, +0.000000, +0.000000 |
| probe_negation | +0.000000 | 0.000000 | 0/3 | n/a | n/a | +0.000000, +0.000000, +0.000000 |

### sgjepa_gru_minus_ctrl

| metrique | delta | SE | gagnantes | t | p | par graine |
|---|---:|---:|---:|---:|---:|---|
| bpc_large | -0.002754 | 0.001318 | 3/3 | -2.09 | 0.1719 | -0.004691, -0.000236, -0.003334 |
| bpc_ext | -0.004303 | 0.000517 | 3/3 | -8.32 | 0.01415 | -0.003877, -0.003699, -0.005333 |
| val_bpc_full | -0.005366 | 0.000171 | 3/3 | -31.38 | 0.001014 | -0.005303, -0.005107, -0.005689 |
| val_bpc_sub256 | -0.005265 | 0.000309 | 3/3 | -17.04 | 0.003426 | -0.004959, -0.004952, -0.005883 |
| retrieval_train_global | -0.071111 | 0.006789 | 0/3 | -10.47 | 0.008992 | -0.062222, -0.084444, -0.066667 |
| retrieval_G1 | +0.000000 | 0.002406 | 1/3 | 0.00 | 1 | -0.004167, +0.004167, +0.000000 |
| retrieval_G2 | -0.716667 | 0.060093 | 0/3 | -11.93 | 0.006958 | -0.600000, -0.750000, -0.800000 |
| retrieval_analogie | -0.223270 | 0.034591 | 0/3 | -6.45 | 0.02317 | -0.188679, -0.292453, -0.188679 |
| retrieval_transformation | +0.006061 | 0.008017 | 2/3 | 0.76 | 0.5286 | +0.018182, +0.009091, -0.009091 |
| retrieval_temps | -0.033333 | 0.036324 | 1/3 | -0.92 | 0.4557 | -0.100000, +0.025000, -0.025000 |
| retrieval_negation | -0.729167 | 0.055120 | 0/3 | -13.23 | 0.005666 | -0.750000, -0.812500, -0.625000 |
| retrieval_categorie | +0.016949 | 0.009786 | 2/3 | 1.73 | 0.2254 | +0.000000, +0.016949, +0.033898 |
| probe_categorie | +0.037037 | 0.066769 | 1/3 | 0.55 | 0.6349 | +0.000000, -0.055556, +0.166667 |
| probe_ordre | +0.000000 | 0.000000 | 0/3 | n/a | n/a | +0.000000, +0.000000, +0.000000 |
| probe_temps | -0.076923 | 0.044412 | 0/3 | -1.73 | 0.2254 | -0.153846, +0.000000, -0.076923 |
| probe_negation | +0.000000 | 0.000000 | 0/3 | n/a | n/a | +0.000000, +0.000000, +0.000000 |

### sgjepa_gru_minus_d_mlp384

| metrique | delta | SE | gagnantes | t | p | par graine |
|---|---:|---:|---:|---:|---:|---|
| bpc_large | +0.010111 | 0.001494 | 0/3 | 6.77 | 0.02115 | +0.007816, +0.012917, +0.009601 |
| bpc_ext | +0.006956 | 0.000706 | 0/3 | 9.85 | 0.01016 | +0.005900, +0.008297, +0.006671 |
| val_bpc_full | +0.005642 | 0.000675 | 0/3 | 8.36 | 0.014 | +0.004723, +0.006957, +0.005247 |
| val_bpc_sub256 | +0.005266 | 0.000906 | 0/3 | 5.81 | 0.02835 | +0.004315, +0.007078, +0.004407 |
| retrieval_train_global | -0.071111 | 0.006789 | 0/3 | -10.47 | 0.008992 | -0.062222, -0.084444, -0.066667 |
| retrieval_G1 | +0.000000 | 0.002406 | 1/3 | 0.00 | 1 | -0.004167, +0.004167, +0.000000 |
| retrieval_G2 | -0.716667 | 0.060093 | 0/3 | -11.93 | 0.006958 | -0.600000, -0.750000, -0.800000 |
| retrieval_analogie | -0.223270 | 0.034591 | 0/3 | -6.45 | 0.02317 | -0.188679, -0.292453, -0.188679 |
| retrieval_transformation | +0.006061 | 0.008017 | 2/3 | 0.76 | 0.5286 | +0.018182, +0.009091, -0.009091 |
| retrieval_temps | -0.033333 | 0.036324 | 1/3 | -0.92 | 0.4557 | -0.100000, +0.025000, -0.025000 |
| retrieval_negation | -0.729167 | 0.055120 | 0/3 | -13.23 | 0.005666 | -0.750000, -0.812500, -0.625000 |
| retrieval_categorie | +0.016949 | 0.009786 | 2/3 | 1.73 | 0.2254 | +0.000000, +0.016949, +0.033898 |
| probe_categorie | +0.037037 | 0.066769 | 1/3 | 0.55 | 0.6349 | +0.000000, -0.055556, +0.166667 |
| probe_ordre | +0.000000 | 0.000000 | 0/3 | n/a | n/a | +0.000000, +0.000000, +0.000000 |
| probe_temps | -0.076923 | 0.044412 | 0/3 | -1.73 | 0.2254 | -0.153846, +0.000000, -0.076923 |
| probe_negation | +0.000000 | 0.000000 | 0/3 | n/a | n/a | +0.000000, +0.000000, +0.000000 |

## Verdict

```json
{
  "applicable": true,
  "critere_bpc_sg_vs_ctrl": {
    "delta_large": -0.002754017916970423,
    "se_large": 0.0013183070127311758,
    "delta_ext": -0.004303112199058656,
    "se_ext": 0.0005174669217772253,
    "p_large": 0.17190579482875926,
    "p_ext": 0.014154741494096719,
    "reussi_bpc_2se": true,
    "degrade_plus_1se_ext": false
  },
  "critere_bpc_sg_vs_dmlp": {
    "delta_large": 0.010111489746844985,
    "se_large": 0.001494263405867596,
    "delta_ext": 0.006955652536035621,
    "se_ext": 0.0007064356280353731,
    "p_large": 0.021148258199939485,
    "p_ext": 0.010158100863832906,
    "reussi_bpc_2se": false,
    "degrade_plus_1se_ext": true
  },
  "logique_detail": [
    {
      "metric": "retrieval_train_global",
      "sgjepa_mean": 0.002962962962962963,
      "n_eval": 221,
      "se_accuracy": 0.0036561383414937406,
      "ctrl_mean": 0.07407407407407407,
      "delta_vs_ctrl": -0.07111111111111111,
      "se_vs_ctrl": 0.006789001029564209,
      "hasard": 0.006656611362493717,
      "hasard_aleatoire_10000": 0.0066131221719457015,
      "sonde_degeneree": false,
      "above_chance_2se": false,
      "above_ctrl_2se": false
    },
    {
      "metric": "retrieval_G1",
      "sgjepa_mean": 0.0375,
      "n_eval": 238,
      "se_accuracy": 0.012314804576797225,
      "ctrl_mean": 0.0375,
      "delta_vs_ctrl": 0.0,
      "se_vs_ctrl": 0.00240562612162344,
      "hasard": 0.02713585434173669,
      "hasard_aleatoire_10000": 0.02702310924369748,
      "sonde_degeneree": false,
      "above_chance_2se": false,
      "above_ctrl_2se": false
    },
    {
      "metric": "retrieval_G2",
      "sgjepa_mean": 0.10000000000000002,
      "n_eval": 20,
      "se_accuracy": 0.0670820393249937,
      "ctrl_mean": 0.8166666666666668,
      "delta_vs_ctrl": -0.7166666666666668,
      "se_vs_ctrl": 0.06009252125773317,
      "hasard": 0.08000000000000002,
      "hasard_aleatoire_10000": 0.07905,
      "sonde_degeneree": false,
      "above_chance_2se": false,
      "above_ctrl_2se": false
    },
    {
      "metric": "retrieval_analogie",
      "sgjepa_mean": 0.015723270440251572,
      "n_eval": 53,
      "se_accuracy": 0.017088034656810153,
      "ctrl_mean": 0.23899371069182393,
      "delta_vs_ctrl": -0.2232704402515723,
      "se_vs_ctrl": 0.03459119496855345,
      "hasard": 0.018867924528301886,
      "hasard_aleatoire_10000": 0.018683018867924527,
      "sonde_degeneree": false,
      "above_chance_2se": false,
      "above_ctrl_2se": false
    },
    {
      "metric": "retrieval_transformation",
      "sgjepa_mean": 0.015151515151515152,
      "n_eval": 57,
      "se_accuracy": 0.01617988069487847,
      "ctrl_mean": 0.00909090909090909,
      "delta_vs_ctrl": 0.006060606060606061,
      "se_vs_ctrl": 0.008017428215347244,
      "hasard": 0.017543859649122806,
      "hasard_aleatoire_10000": 0.01786140350877193,
      "sonde_degeneree": false,
      "above_chance_2se": false,
      "above_ctrl_2se": false
    },
    {
      "metric": "retrieval_temps",
      "sgjepa_mean": 0.2333333333333333,
      "n_eval": 40,
      "se_accuracy": 0.06687467549246293,
      "ctrl_mean": 0.26666666666666666,
      "delta_vs_ctrl": -0.033333333333333326,
      "se_vs_ctrl": 0.03632415786283894,
      "hasard": 0.025,
      "hasard_aleatoire_10000": 0.0252725,
      "sonde_degeneree": false,
      "above_chance_2se": true,
      "above_ctrl_2se": false
    },
    {
      "metric": "retrieval_negation",
      "sgjepa_mean": 0.22916666666666666,
      "n_eval": 16,
      "se_accuracy": 0.10507417188454174,
      "ctrl_mean": 0.9583333333333334,
      "delta_vs_ctrl": -0.7291666666666666,
      "se_vs_ctrl": 0.05511981898051231,
      "hasard": 0.0625,
      "hasard_aleatoire_10000": 0.06194375,
      "sonde_degeneree": false,
      "above_chance_2se": false,
      "above_ctrl_2se": false
    },
    {
      "metric": "retrieval_categorie",
      "sgjepa_mean": 0.01694915254237288,
      "n_eval": 55,
      "se_accuracy": 0.017405265018727814,
      "ctrl_mean": 0.0,
      "delta_vs_ctrl": 0.01694915254237288,
      "se_vs_ctrl": 0.009785597782875013,
      "hasard": 0.018181818181818174,
      "hasard_aleatoire_10000": 0.018565454545454548,
      "sonde_degeneree": false,
      "above_chance_2se": false,
      "above_ctrl_2se": false
    },
    {
      "metric": "probe_categorie",
      "sgjepa_mean": 0.24074074625968933,
      "n_eval": 18,
      "se_accuracy": 0.10077054225373637,
      "ctrl_mean": 0.20370371143023172,
      "delta_vs_ctrl": 0.0370370348294576,
      "se_vs_ctrl": 0.0667694723500546,
      "hasard": 0.16666666666666666,
      "hasard_aleatoire_10000": 0.10114444444444445,
      "sonde_degeneree": false,
      "above_chance_2se": false,
      "above_ctrl_2se": false
    },
    {
      "metric": "probe_ordre",
      "sgjepa_mean": 1.0,
      "n_eval": 15,
      "se_accuracy": 0.0,
      "ctrl_mean": 1.0,
      "delta_vs_ctrl": 0.0,
      "se_vs_ctrl": 0.0,
      "hasard": 1.0,
      "hasard_aleatoire_10000": 1.0,
      "sonde_degeneree": true,
      "above_chance_2se": null,
      "above_ctrl_2se": false
    },
    {
      "metric": "probe_temps",
      "sgjepa_mean": 0.9230769276618958,
      "n_eval": 13,
      "se_accuracy": 0.07390529973719019,
      "ctrl_mean": 1.0,
      "delta_vs_ctrl": -0.07692307233810425,
      "se_vs_ctrl": 0.044411556521297545,
      "hasard": 0.5384615384615384,
      "hasard_aleatoire_10000": 0.49903076923076933,
      "sonde_degeneree": false,
      "above_chance_2se": true,
      "above_ctrl_2se": false
    },
    {
      "metric": "probe_negation",
      "sgjepa_mean": 1.0,
      "n_eval": 5,
      "se_accuracy": 0.0,
      "ctrl_mean": 1.0,
      "delta_vs_ctrl": 0.0,
      "se_vs_ctrl": 0.0,
      "hasard": 1.0,
      "hasard_aleatoire_10000": 1.0,
      "sonde_degeneree": true,
      "above_chance_2se": null,
      "above_ctrl_2se": false
    }
  ],
  "logique_succes": [],
  "logique_au_dessus_hasard_2se": [
    "retrieval_temps",
    "probe_temps"
  ],
  "composition_dans_critere": false,
  "composition_note": "pas de reference ctrl (couche absente) ni de hasard explicite : composition hors critere de succes",
  "verdict": "echoue",
  "regle_plan_5_4": "reussi = (bpc_large <= -2 SE vs ctrl ET bpc_ext <= +1 SE vs ctrl) ET au moins une tache logique > hasard + 2 SE(d'accuracy) ET >= ctrl + 2 SE(appariees) ; partiel = taches logiques au-dessus du hasard mais bpc non significatif ou degrade de <= 1 SE ; echoue = bpc degrade > 1 SE ou taches au niveau du hasard ; sondes degenerees (1 classe) et G3 non calculable exclus ; composition sans controle ctrl hors critere.",
  "note": "n=3 graines ; hasards retrieval explicites (tirage uniforme + 10 000 tirages) ; sondes avec majorite test, uniforme et tirage aleatoire 10 000 ; seuils de hasard a p + 2 SE binomiale ; G3 non calculable (une seule gravite dans le train)."
}
```
