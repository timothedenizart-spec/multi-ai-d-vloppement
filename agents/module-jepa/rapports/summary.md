## (a) Langue — bits par caractère (plus bas = mieux)

| bras | params LM | params total | val bpc | test bpc | graines |
|---|---|---|---|---|---|
| base | 182336 | 182336 | 2.1566 ± 0.0038 | 2.2129 ± 0.0037 | 2 |
| base_wide | 275072 | 275072 | 2.0979 ± 0.0198 | 2.1615 ± 0.0167 | 2 |
| aux | 182336 | 291392 | 2.1566 ± 0.0038 | 2.2129 ± 0.0037 | 2 |
| aux_sh | 182336 | 250784 | 2.2513 ± 0.0123 | 2.3064 ± 0.0083 | 2 |
| inject | 182336 | 295704 | 2.2240 ± 0.0387 | 2.2752 ± 0.0375 | 2 |

Écarts test (base - bras), positif = mieux : aux +0.0000, aux_sh -0.0935, inject -0.0623; vs base_wide : aux -0.0514, aux_sh -0.1449, inject -0.1137.


## (b) Représentations — sonde linéaire gelée + prédiction de visée

| bras | sonde POS (acc) | classe majoritaire | cos prédiction | cos copie naïve |
|---|---|---|---|---|
| base | 0.8862 ± 0.0000 | 0.4201 | - | - |
| base_wide | 0.9073 ± 0.0067 | 0.4201 | - | - |
| aux | 0.8862 ± 0.0000 | 0.4201 | 0.4505 | 0.3860 |
| aux_sh | 0.8984 ± 0.0117 | 0.4201 | 0.5293 | 0.5412 |
| inject | 0.8180 ± 0.0155 | 0.4201 | 0.3327 | 0.2196 |

Sonde : écart vs base (points d'exactitude) — base +0.0000, base_wide +0.0211, aux +0.0000, aux_sh +0.0122, inject -0.0683

## (c) Effondrement et stabilité (latents de l'encodeur cible)

| bras | graine | pas | rang eff. | rang/dim | var moy. | std min | dim mortes | cos préd. | cos copie |
|---|---|---|---|---|---|---|---|---|---|
| aux | 0 | 0 | 37.09 | 0.77 | 0.0170 | 0.0985 | 0.00 | -0.023 | 0.813 |
| aux | 0 | 1000 | 4.96 | 0.10 | 0.1135 | 0.0207 | 0.00 | 0.337 | 0.251 |
| aux | 0 | 2000 | 5.26 | 0.11 | 0.1944 | 0.0494 | 0.00 | 0.189 | 0.311 |
| aux | 0 | 4000 | 5.88 | 0.12 | 0.1858 | 0.0924 | 0.00 | 0.398 | 0.336 |
| aux | 1 | 0 | 37.33 | 0.78 | 0.0173 | 0.0864 | 0.00 | -0.198 | 0.716 |
| aux | 1 | 1000 | 3.55 | 0.07 | 0.0570 | 0.0051 | 0.00 | 0.477 | 0.391 |
| aux | 1 | 2000 | 3.18 | 0.07 | 0.1303 | 0.0102 | 0.00 | 0.401 | 0.340 |
| aux | 1 | 4000 | 3.51 | 0.07 | 0.1149 | 0.0163 | 0.00 | 0.503 | 0.436 |
| aux_sh | 0 | 0 | 36.80 | 0.77 | 0.0217 | 0.1208 | 0.00 | -0.031 | 0.856 |
| aux_sh | 0 | 1000 | 7.60 | 0.16 | 0.1375 | 0.0260 | 0.00 | 0.717 | 0.580 |
| aux_sh | 0 | 2000 | 6.03 | 0.13 | 0.2914 | 0.0300 | 0.00 | 0.408 | 0.445 |
| aux_sh | 0 | 4000 | 6.62 | 0.14 | 0.3662 | 0.0616 | 0.00 | 0.481 | 0.482 |
| aux_sh | 1 | 0 | 36.85 | 0.77 | 0.0256 | 0.1050 | 0.00 | 0.020 | 0.844 |
| aux_sh | 1 | 1000 | 7.38 | 0.15 | 0.1065 | 0.1257 | 0.00 | 0.671 | 0.626 |
| aux_sh | 1 | 2000 | 7.66 | 0.16 | 0.2168 | 0.2017 | 0.00 | 0.625 | 0.582 |
| aux_sh | 1 | 4000 | 8.42 | 0.18 | 0.2728 | 0.1450 | 0.00 | 0.577 | 0.600 |
| inject | 0 | 0 | 37.09 | 0.77 | 0.0170 | 0.0985 | 0.00 | -0.023 | 0.813 |
| inject | 0 | 1000 | 3.85 | 0.08 | 0.0727 | 0.0068 | 0.00 | 0.325 | 0.171 |
| inject | 0 | 2000 | 3.71 | 0.08 | 0.1225 | 0.0057 | 0.00 | 0.262 | 0.114 |
| inject | 0 | 4000 | 4.21 | 0.09 | 0.1701 | 0.0101 | 0.00 | 0.266 | 0.132 |
| inject | 1 | 0 | 37.33 | 0.78 | 0.0173 | 0.0864 | 0.00 | -0.198 | 0.716 |
| inject | 1 | 1000 | 4.61 | 0.10 | 0.0949 | 0.0260 | 0.00 | 0.502 | 0.372 |
| inject | 1 | 2000 | 4.31 | 0.09 | 0.1113 | 0.0340 | 0.00 | 0.349 | 0.237 |
| inject | 1 | 4000 | 4.49 | 0.09 | 0.1576 | 0.1158 | 0.00 | 0.399 | 0.307 |

aux final : rang effectif / dimension = 0.10, dimensions mortes = 0.00, std min = 0.0543.

aux_sh final : rang effectif / dimension = 0.16, dimensions mortes = 0.00, std min = 0.1033.

inject final : rang effectif / dimension = 0.09, dimensions mortes = 0.00, std min = 0.0630.

## Coût

| bras | params LM | params JEPA | params total | s/pas | min/run | RSS max (MB) | coût/pas vs base |
|---|---|---|---|---|---|---|---|
| base | 182336 | 0 | 182336 | 0.039 | 2.6 | 468 | 1.00x |
| base_wide | 275072 | 0 | 275072 | 0.052 | 3.4 | 486 | 1.33x |
| aux | 182336 | 109056 | 291392 | 0.055 | 3.7 | 494 | 1.42x |
| aux_sh | 182336 | 68448 | 250784 | 0.057 | 3.8 | 483 | 1.47x |
| inject | 182336 | 109056 | 295704 | 0.055 | 3.7 | 496 | 1.43x |

## Effet du coefficient λ (bras `aux_sh`, perte auxiliaire sur les états cachés)

| λ | graine | val bpc | test bpc | cos prédiction | rang eff. cible | params total |
|---|---|---|---|---|---|---|
| 0.1 | 0 | 2.2058 | 2.2608 | 0.669 | 10.49 | 250784 |
| 0.5 | 0 | 2.2390 | 2.2981 | 0.481 | 6.62 | 250784 |
| 2 | 0 | 3.1802 | 3.1765 | 0.922 | 6.07 | 250784 |

## Verdict selon les critères écrits avant les runs

- NON — (a) gain ≥ 0.05 bpc test vs base et vs base_wide : aux +0.0000 / -0.0514 · aux_sh -0.0935 / -0.1449 · inject -0.0623 / -0.1137
- OK  — (b) prédiction > copie naïve de ≥ 0.05 en cosinus : aux +0.065, aux_sh -0.012, inject +0.113
- NON — (c) pas d'effondrement (rang ≥ 25 % de la dim, dim mortes ≤ 50 %) : aux rang 0.10 / mortes 0.00, aux_sh rang 0.16 / mortes 0.00, inject rang 0.09 / mortes 0.00

**Compte des critères : 1/3 -> partiel.**
**Clause écrite d'avance : un effondrement mesuré rend le verdict « échoue », même si le compte des critères donne « partiel ».**

**Verdict final : échoue.**
