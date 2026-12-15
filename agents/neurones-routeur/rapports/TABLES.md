# P.U.L.S.E. — tables générées par `analysis.py`

Graines : 0, 1, 2. Chaque chiffre vient des CSV de `results/`.

## 1. Résumé par bras (moyenne sur les graines, plage entre crochets)

| bras | H final | params | ms/pas | RSS max (MB) | acc. test min à l'apprentissage | perte T1-T3 | perte 8 tâches | rétention T1-T3 | pire tâche | part activée |
|---|---|---|---|---|---|---|---|---|---|---|
| `full` | 93 | 3662 | 0.71 | 321 | 0.883 [0.875; 0.891] | +0.0208 | 0.0742 | 0.916 | 0.553 | 0.531 |
| `no_halo` | 109 | 4286 | 0.73 | 322 | 0.879 [0.875; 0.883] | +0.0000 | 0.0000 | 0.934 | 0.879 | 0.321 |
| `halo50` | 88 | 3454 | 0.77 | 322 | 0.872 [0.867; 0.875] | +0.0512 | 0.0760 | 0.882 | 0.617 | 0.744 |
| `no_comm` | 93 | 3662 | 0.54 | 321 | 0.881 [0.875; 0.891] | +0.0326 | 0.0656 | 0.903 | 0.635 | 0.531 |
| `no_growth` | 160 | 6262 | 1.35 | 322 | 0.292 [0.266; 0.316] | +0.0061 | 0.0098 | 0.928 | 0.292 | 0.185 |
| `mono` | 93 | 3662 | 0.62 | 322 | 0.896 [0.891; 0.906] | +0.0165 | 0.0702 | 0.923 | 0.595 | 1.000 |

`perte T1-T3` = moyenne(T1,T2,T3) de (exactitude juste après apprentissage − exactitude finale).
`perte 8 tâches` = la même moyenne sur les 8 tâches.

## 2. Courbe de rétention, tâche par tâche (exactitude finale, moyenne sur les graines)

| bras | T1 | T2 | T3 | T4 | T5 | T6 | T7 | T8 | moyenne |
|---|---|---|---|---|---|---|---|---|---|
| `full` | 0.909 | 0.977 | 0.863 | 0.553 | 0.826 | 1.000 | 1.000 | 0.964 | 0.886 |
| `no_halo` | 0.917 | 0.993 | 0.892 | 0.962 | 0.987 | 1.000 | 0.975 | 0.941 | 0.958 |
| `halo50` | 0.863 | 0.923 | 0.861 | 0.617 | 0.816 | 1.000 | 1.000 | 1.000 | 0.885 |
| `no_comm` | 0.884 | 0.979 | 0.846 | 0.635 | 0.919 | 1.000 | 0.928 | 1.000 | 0.899 |
| `no_growth` | 0.900 | 0.997 | 0.888 | 0.905 | 0.638 | 0.339 | 0.298 | 0.556 | 0.690 |
| `mono` | 0.892 | 0.977 | 0.900 | 0.595 | 0.819 | 1.000 | 1.000 | 1.000 | 0.898 |

## 3. Exactitude de test au moment de l'apprentissage (moyenne sur les graines)

| bras | T1 | T2 | T3 | T4 | T5 | T6 | T7 | T8 |
|---|---|---|---|---|---|---|---|---|
| `full` | 0.917 | 0.993 | 0.901 | 0.936 | 0.940 | 1.000 | 1.000 | 0.997 |
| `no_halo` | 0.917 | 0.993 | 0.892 | 0.962 | 0.987 | 1.000 | 0.975 | 0.941 |
| `halo50` | 0.917 | 0.993 | 0.891 | 0.973 | 0.917 | 1.000 | 1.000 | 0.999 |
| `no_comm` | 0.918 | 0.993 | 0.896 | 0.956 | 0.954 | 1.000 | 1.000 | 1.000 |
| `no_growth` | 0.913 | 0.996 | 0.895 | 0.965 | 0.638 | 0.339 | 0.298 | 0.556 |
| `mono` | 0.919 | 0.995 | 0.904 | 1.000 | 0.926 | 1.000 | 1.000 | 1.000 |

## 4. Croissance : neurones ajoutés et utilisés par tâche (bras `full`)

| graine | ajoutés T1..T8 | total H | pas T1..T8 | actifs T1..T8 |
|---|---|---|---|---|
| 0 | [0, 8, 8, 24, 16, 8, 8, 8] | 96 | [150, 300, 300, 600, 450, 300, 300, 300] | [16, 14, 16, 38, 34, 28, 30, 32] |
| 1 | [0, 8, 8, 24, 16, 8, 8, 8] | 96 | [150, 300, 300, 600, 450, 300, 300, 300] | [16, 14, 16, 38, 34, 28, 30, 32] |
| 2 | [0, 8, 8, 16, 16, 8, 8, 8] | 88 | [150, 300, 300, 450, 450, 300, 300, 300] | [16, 14, 16, 28, 32, 26, 28, 30] |

Total : 88–96 neurones sur un plafond dur de 160 (départ 16, blocs de 8).

## 5. Balayage du halo (moyenne sur les graines)

| halo | perte T1-T3 | perte 8 tâches | rétention moyenne | pire tâche | part activée par tâche |
|---|---|---|---|---|---|
| 0 % | +0.0000 | 0.0000 | 0.958 | 0.879 | 0.321 |
| 25 % | +0.0208 | 0.0742 | 0.886 | 0.553 | 0.531 |
| 50 % | +0.0512 | 0.0760 | 0.885 | 0.617 | 0.744 |

## 6. Routeur (séparé du réseau principal)

| bras | exactitude symbole | tâches mal routées |
|---|---|---|
| `full` | 1.000 | 0 / 24 |
| `no_halo` | 1.000 | 0 / 24 |
| `halo50` | 1.000 | 0 / 24 |
| `no_comm` | 1.000 | 0 / 24 |
| `no_growth` | 1.000 | 0 / 24 |
| `mono` | 1.000 | 0 / 24 |

## 7. Proximité et communication (bras `full`, graine 0)

| tâche | distance 2D moyenne | p(d) moyen | actifs / neurones |
|---|---|---|---|
| T1 | 1.069 | 0.227 | 16 / 16 |
| T2 | 0.948 | 0.301 | 14 / 24 |
| T3 | 0.963 | 0.292 | 16 / 32 |
| T4 | 1.011 | 0.257 | 38 / 56 |
| T5 | 0.839 | 0.338 | 34 / 72 |
| T6 | 0.931 | 0.309 | 28 / 80 |
| T7 | 0.798 | 0.384 | 30 / 88 |
| T8 | 0.873 | 0.327 | 32 / 96 |

## 8. Coût par bras (graine 0)

| bras | paramètres | ms/pas | RSS max (MB) | durée du run (s) | H final |
|---|---|---|---|---|---|
| `full` | 3766 | 0.74 | 321 | 3.5 | 96 |
| `no_halo` | 4390 | 0.77 | 321 | 2.8 | 112 |
| `halo50` | 3454 | 0.87 | 321 | 2.8 | 88 |
| `no_comm` | 3454 | 0.60 | 321 | 2.0 | 88 |
| `no_growth` | 6262 | 1.43 | 321 | 6.6 | 160 |
| `mono` | 3766 | 0.72 | 321 | 1.4 | 96 |

