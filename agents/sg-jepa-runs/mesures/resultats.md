# Resultats SG-JEPA (genere par src/aggregate_sgjepa.py)

## Moyennes par bras (moyenne ± ecart-type ddof=0, n=3)

| metrique | ctrl | d_mlp384 | sgjepa_gru |
|---|---|---|---|
| bpc_large | 1.869615 ± 0.003001 | 1.856749 ± 0.002854 | 1.800065 ± 0.006636 |
| bpc_ext | 2.022815 ± 0.008991 | 2.011557 ± 0.008519 | 1.889829 ± 0.010664 |
| val_bpc_full | 1.921774 ± 0.004267 | 1.910766 ± 0.003610 | 1.719062 ± 0.003373 |
| val_bpc_sub256 | 1.893176 ± 0.003980 | 1.882645 ± 0.002991 | 1.695746 ± 0.002871 |
| retrieval_train_global | 0.074074 ± 0.007554 | 0.074074 ± 0.007554 | 0.004444 ± 0.000000 |
| retrieval_G1 | 0.037500 ± 0.005893 | 0.037500 ± 0.005893 | 0.052778 ± 0.019345 |
| retrieval_G2 | 0.816667 ± 0.062361 | 0.816667 ± 0.062361 | 0.133333 ± 0.023570 |
| retrieval_analogie | 0.238994 ± 0.037997 | 0.238994 ± 0.037997 | 0.015723 ± 0.008894 |
| retrieval_transformation | 0.009091 ± 0.007423 | 0.009091 ± 0.007423 | 0.006061 ± 0.008571 |
| retrieval_temps | 0.266667 ± 0.058926 | 0.266667 ± 0.058926 | 0.241667 ± 0.042492 |
| retrieval_negation | 0.958333 ± 0.029463 | 0.958333 ± 0.029463 | 0.333333 ± 0.058926 |
| retrieval_categorie | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 | 0.005650 ± 0.007990 |
| probe_categorie | 0.203704 ± 0.052378 | 0.203704 ± 0.052378 | 0.111111 ± 0.000000 |
| probe_ordre | 1.000000 ± 0.000000 | 1.000000 ± 0.000000 | 1.000000 ± 0.000000 |
| probe_temps | 1.000000 ± 0.000000 | 1.000000 ± 0.000000 | 0.974359 ± 0.036262 |
| probe_negation | 1.000000 ± 0.000000 | 1.000000 ± 0.000000 | 1.000000 ± 0.000000 |
| composition_mse | n/a | n/a | 0.001826 ± 0.000154 |
| inverse_mse | n/a | n/a | 0.048896 ± 0.012091 |
| noncomm_diff | n/a | n/a | 0.283712 ± 0.066307 |
| pertes_latentes_mse | n/a | n/a | 0.058963 ± 0.004954 |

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
| bpc_large | -0.069550 | 0.004283 | 3/3 | -16.24 | 0.00377 | -0.061221, -0.071984, -0.075445 |
| bpc_ext | -0.132986 | 0.008750 | 3/3 | -15.20 | 0.004302 | -0.115506, -0.142454, -0.141000 |
| val_bpc_full | -0.202713 | 0.005350 | 3/3 | -37.89 | 0.0006958 | -0.199952, -0.213045, -0.195140 |
| val_bpc_sub256 | -0.197430 | 0.004764 | 3/3 | -41.44 | 0.0005818 | -0.194610, -0.206723, -0.190958 |
| retrieval_train_global | -0.069630 | 0.005342 | 0/3 | -13.04 | 0.005834 | -0.062222, -0.080000, -0.066667 |
| retrieval_G1 | +0.015278 | 0.009722 | 2/3 | 1.57 | 0.2567 | +0.033333, +0.012500, +0.000000 |
| retrieval_G2 | -0.683333 | 0.044096 | 0/3 | -15.50 | 0.004138 | -0.600000, -0.700000, -0.750000 |
| retrieval_analogie | -0.223270 | 0.029998 | 0/3 | -7.44 | 0.01758 | -0.188679, -0.283019, -0.198113 |
| retrieval_transformation | -0.003030 | 0.008017 | 1/3 | -0.38 | 0.7418 | +0.000000, +0.009091, -0.018182 |
| retrieval_temps | -0.025000 | 0.014434 | 0/3 | -1.73 | 0.2254 | -0.050000, +0.000000, -0.025000 |
| retrieval_negation | -0.625000 | 0.062500 | 0/3 | -10.00 | 0.009852 | -0.562500, -0.750000, -0.562500 |
| retrieval_categorie | +0.005650 | 0.005650 | 1/3 | 1.00 | 0.4226 | +0.000000, +0.000000, +0.016949 |
| probe_categorie | -0.092593 | 0.037037 | 0/3 | -2.50 | 0.1296 | -0.055556, -0.166667, -0.055556 |
| probe_ordre | +0.000000 | 0.000000 | 0/3 | n/a | n/a | +0.000000, +0.000000, +0.000000 |
| probe_temps | -0.025641 | 0.025641 | 0/3 | -1.00 | 0.4226 | -0.076923, +0.000000, +0.000000 |
| probe_negation | +0.000000 | 0.000000 | 0/3 | n/a | n/a | +0.000000, +0.000000, +0.000000 |

### sgjepa_gru_minus_d_mlp384

| metrique | delta | SE | gagnantes | t | p | par graine |
|---|---:|---:|---:|---:|---:|---|
| bpc_large | -0.056685 | 0.004125 | 3/3 | -13.74 | 0.005253 | -0.048713, -0.058831, -0.062509 |
| bpc_ext | -0.121728 | 0.008011 | 3/3 | -15.20 | 0.004303 | -0.105729, -0.130458, -0.128996 |
| val_bpc_full | -0.191704 | 0.004924 | 3/3 | -38.93 | 0.000659 | -0.189926, -0.200981, -0.184205 |
| val_bpc_sub256 | -0.186899 | 0.004123 | 3/3 | -45.33 | 0.0004863 | -0.185336, -0.194693, -0.180669 |
| retrieval_train_global | -0.069630 | 0.005342 | 0/3 | -13.04 | 0.005834 | -0.062222, -0.080000, -0.066667 |
| retrieval_G1 | +0.015278 | 0.009722 | 2/3 | 1.57 | 0.2567 | +0.033333, +0.012500, +0.000000 |
| retrieval_G2 | -0.683333 | 0.044096 | 0/3 | -15.50 | 0.004138 | -0.600000, -0.700000, -0.750000 |
| retrieval_analogie | -0.223270 | 0.029998 | 0/3 | -7.44 | 0.01758 | -0.188679, -0.283019, -0.198113 |
| retrieval_transformation | -0.003030 | 0.008017 | 1/3 | -0.38 | 0.7418 | +0.000000, +0.009091, -0.018182 |
| retrieval_temps | -0.025000 | 0.014434 | 0/3 | -1.73 | 0.2254 | -0.050000, +0.000000, -0.025000 |
| retrieval_negation | -0.625000 | 0.062500 | 0/3 | -10.00 | 0.009852 | -0.562500, -0.750000, -0.562500 |
| retrieval_categorie | +0.005650 | 0.005650 | 1/3 | 1.00 | 0.4226 | +0.000000, +0.000000, +0.016949 |
| probe_categorie | -0.092593 | 0.037037 | 0/3 | -2.50 | 0.1296 | -0.055556, -0.166667, -0.055556 |
| probe_ordre | +0.000000 | 0.000000 | 0/3 | n/a | n/a | +0.000000, +0.000000, +0.000000 |
| probe_temps | -0.025641 | 0.025641 | 0/3 | -1.00 | 0.4226 | -0.076923, +0.000000, +0.000000 |
| probe_negation | +0.000000 | 0.000000 | 0/3 | n/a | n/a | +0.000000, +0.000000, +0.000000 |

## Verdict

```json
{
  "applicable": true,
  "critere_bpc_sg_vs_ctrl": {
    "delta_large": -0.06955008655431616,
    "se_large": 0.004282743221524536,
    "delta_ext": -0.13298643144793165,
    "se_ext": 0.008750316362821083,
    "p_large": 0.0037703972702343687,
    "p_ext": 0.0043015362983905205,
    "reussi_bpc_2se": true,
    "degrade_plus_1se_ext": false
  },
  "critere_bpc_sg_vs_dmlp": {
    "delta_large": -0.05668457889050075,
    "se_large": 0.004124657912238618,
    "delta_ext": -0.12172766671283737,
    "se_ext": 0.00801054697355694,
    "p_large": 0.005253072861097725,
    "p_ext": 0.004302647497173682,
    "reussi_bpc_2se": true,
    "degrade_plus_1se_ext": false
  },
  "logique_detail": [
    {
      "metric": "retrieval_train_global",
      "sgjepa_mean": 0.0044444444444444444,
      "std_ddof1": 0.0,
      "ctrl_mean": 0.07407407407407407,
      "delta_vs_ctrl": -0.06962962962962964,
      "se_vs_ctrl": 0.005341557445131837,
      "hasard_majorite": null,
      "sonde_degeneree_une_classe": false,
      "above_chance_2se": null,
      "above_ctrl_2se": false
    },
    {
      "metric": "retrieval_G1",
      "sgjepa_mean": 0.05277777777777778,
      "std_ddof1": 0.023692669596155527,
      "ctrl_mean": 0.0375,
      "delta_vs_ctrl": 0.015277777777777777,
      "se_vs_ctrl": 0.009722222222222222,
      "hasard_majorite": null,
      "sonde_degeneree_une_classe": false,
      "above_chance_2se": null,
      "above_ctrl_2se": false
    },
    {
      "metric": "retrieval_analogie",
      "sgjepa_mean": 0.015723270440251572,
      "std_ddof1": 0.010893401305464637,
      "ctrl_mean": 0.23899371069182393,
      "delta_vs_ctrl": -0.2232704402515723,
      "se_vs_ctrl": 0.029998088094872498,
      "hasard_majorite": null,
      "sonde_degeneree_une_classe": false,
      "above_chance_2se": null,
      "above_ctrl_2se": false
    },
    {
      "metric": "retrieval_transformation",
      "sgjepa_mean": 0.006060606060606061,
      "std_ddof1": 0.01049727762162956,
      "ctrl_mean": 0.00909090909090909,
      "delta_vs_ctrl": -0.0030303030303030303,
      "se_vs_ctrl": 0.008017428215347244,
      "hasard_majorite": null,
      "sonde_degeneree_une_classe": false,
      "above_chance_2se": null,
      "above_ctrl_2se": false
    },
    {
      "metric": "probe_categorie",
      "sgjepa_mean": 0.1111111119389534,
      "std_ddof1": 0.0,
      "ctrl_mean": 0.20370371143023172,
      "delta_vs_ctrl": -0.09259259949127834,
      "se_vs_ctrl": 0.03703703979651134,
      "hasard_majorite": 0.13513513513513514,
      "sonde_degeneree_une_classe": false,
      "above_chance_2se": false,
      "above_ctrl_2se": false
    },
    {
      "metric": "probe_ordre",
      "sgjepa_mean": 1.0,
      "std_ddof1": 0.0,
      "ctrl_mean": 1.0,
      "delta_vs_ctrl": 0.0,
      "se_vs_ctrl": 0.0,
      "hasard_majorite": 1.0,
      "sonde_degeneree_une_classe": true,
      "above_chance_2se": false,
      "above_ctrl_2se": true
    },
    {
      "metric": "probe_temps",
      "sgjepa_mean": 0.9743589758872986,
      "std_ddof1": 0.044411556521297545,
      "ctrl_mean": 1.0,
      "delta_vs_ctrl": -0.025641024112701416,
      "se_vs_ctrl": 0.02564102411270142,
      "hasard_majorite": 0.5185185185185185,
      "sonde_degeneree_une_classe": false,
      "above_chance_2se": true,
      "above_ctrl_2se": false
    },
    {
      "metric": "probe_negation",
      "sgjepa_mean": 1.0,
      "std_ddof1": 0.0,
      "ctrl_mean": 1.0,
      "delta_vs_ctrl": 0.0,
      "se_vs_ctrl": 0.0,
      "hasard_majorite": 1.0,
      "sonde_degeneree_une_classe": true,
      "above_chance_2se": false,
      "above_ctrl_2se": true
    }
  ],
  "logique_succes": [],
  "logique_au_dessus_ctrl_2se": false,
  "verdict": "partiel",
  "note": "regle PLAN §5.4 ; n=3 graines, un gain non significatif a 2 SE est dit non significatif ; sondes ordre/negation degenerees (une seule classe dans le train) exclues du critere de succes ; G3 non calculable (une seule gravite dans le train) ; retrieval compte vs ctrl seulement (hasard non explicite dans le JSON)"
}
```
