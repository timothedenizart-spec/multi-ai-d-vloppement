# P.U.L.S.E. v2 — tables générées par `analysis_phase2.py`

Graines : 0, 1, 2. Tous les chiffres viennent de `results_v2/*.csv`.

## 1. Résumé par bras (moyenne sur les graines)

| bras | exactitude P2 | rétention P1 | ms/pas | params mis à jour | neurones entraînés | neurones ajoutés P2 | H final |
|---|---|---|---|---|---|---|---|
| `A_all` | 0.904 | 0.866 | 1.06 | 1.00 | 1.00 | 37 | 149 |
| `B_new` | 0.892 | 0.964 | 0.54 | 0.16 | 0.15 | 101 | 213 |
| `C_top10` | 0.896 | 0.955 | 0.59 | 0.23 | 0.22 | 83 | 195 |
| `D_top25` | 0.894 | 0.940 | 0.63 | 0.35 | 0.35 | 75 | 187 |
| `E_rand25` | 0.902 | 0.878 | 0.60 | 0.34 | 0.34 | 69 | 181 |
| `F_near25` | 0.889 | 0.838 | 0.70 | 0.34 | 0.34 | 67 | 179 |

## 2. Exactitude de test par tâche de phase 2 (moyenne sur les graines)

| bras | T9 count7 | T10 count8 | T11 shapes3n | T12 shapes3nn | moyenne |
|---|---|---|---|---|---|
| `A_all` | 0.965 | 0.983 | 0.849 | 0.818 | 0.904 |
| `B_new` | 0.928 | 0.983 | 0.850 | 0.805 | 0.892 |
| `C_top10` | 0.967 | 0.973 | 0.846 | 0.799 | 0.896 |
| `D_top25` | 0.926 | 0.984 | 0.852 | 0.812 | 0.894 |
| `E_rand25` | 0.975 | 0.977 | 0.850 | 0.805 | 0.902 |
| `F_near25` | 0.983 | 0.948 | 0.833 | 0.792 | 0.889 |

## 3. Rétention des 8 tâches de phase 1 (moyenne sur les graines)

| bras | T1 | T2 | T3 | T4 | T5 | T6 | T7 | T8 | moyenne |
|---|---|---|---|---|---|---|---|---|---|
| `A_all` | 0.898 | 0.987 | 0.884 | 0.527 | 0.926 | 1.000 | 0.850 | 0.854 | 0.866 |
| `B_new` | 0.915 | 0.997 | 0.893 | 0.980 | 0.940 | 1.000 | 1.000 | 0.984 | 0.964 |
| `C_top10` | 0.859 | 0.995 | 0.889 | 0.980 | 0.936 | 1.000 | 1.000 | 0.977 | 0.955 |
| `D_top25` | 0.889 | 0.991 | 0.889 | 0.887 | 0.975 | 1.000 | 0.956 | 0.932 | 0.940 |
| `E_rand25` | 0.887 | 0.993 | 0.885 | 0.609 | 0.895 | 1.000 | 0.823 | 0.928 | 0.878 |
| `F_near25` | 0.898 | 0.990 | 0.880 | 0.474 | 0.915 | 1.000 | 0.829 | 0.714 | 0.838 |

## 4. Courbe : exactitude en phase 2 contre nombre de pas (moyenne des 4 tâches et des graines)

Toutes les tâches ont au moins 150 pas ; au-delà, seules certaines continuent (la moyenne
ne porte donc plus sur le même sous-ensemble).

| bras | 25 pas | 50 | 75 | 100 | 150 | 300 | final |
|---|---|---|---|---|---|---|---|
| `A_all` | 0.833 | 0.842 | 0.878 | 0.896 | 0.902 | 0.809 | 0.904 |
| `B_new` | 0.764 | 0.788 | 0.805 | 0.811 | 0.824 | 0.851 | 0.892 |
| `C_top10` | 0.790 | 0.810 | 0.822 | 0.826 | 0.829 | 0.898 | 0.896 |
| `D_top25` | 0.820 | 0.824 | 0.833 | 0.836 | 0.864 | 0.885 | 0.894 |
| `E_rand25` | 0.818 | 0.826 | 0.827 | 0.831 | 0.851 | 0.897 | 0.902 |
| `F_near25` | 0.823 | 0.824 | 0.829 | 0.830 | 0.855 | 0.885 | 0.889 |

## 5. Vitesse de convergence : pas nécessaires pour atteindre 0,80 sur la tâche

| bras | pas moyens | temps / temps de A | tâches < 0,80 |
|---|---|---|---|
| `A_all` | 27 | 1.00× | 0 / 12 |
| `B_new` | 92 | 1.70× | 0 / 12 |
| `C_top10` | 52 | 1.04× | 0 / 12 |
| `D_top25` | 33 | 0.72× | 0 / 12 |
| `E_rand25` | 35 | 0.69× | 0 / 12 |
| `F_near25` | 33 | 0.76× | 0 / 12 |

## 6. Routeur sur les paires ambiguës (moyenne sur les graines)

| paire | exactitude | seuil 0,90 |
|---|---|---|
| global (12 tâches) | 0.907 | oui |
| T9 / T10 | 1.000 | oui |
| T11 / T12 | 0.542 | NON |
| T3 / T11 | 0.653 | NON |

Exactitude du routeur tâche par tâche (moyenne sur les graines) :

| tâche | T1 | T2 | T3 | T4 | T5 | T6 | T7 | T8 | T9 | T10 | T11 | T12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| exactitude | 1.000 | 1.000 | 0.806 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.500 | 0.583 |

## 7. Application du critère (écrit dans PROTOCOL_V2 §6)

Référence A : 1.06 ms/pas, rétention P1 0.866. Hasard E : exactitude P2 0.902.

| bras | 1. ms/pas ≤ 0,70×A | 2. rétention ≥ A−0,02 | 3. ≥ E+0,05 | 4. écart graines < gain | verdict |
|---|---|---|---|---|---|
| `C_top10` | oui (0.59) | oui (0.955) | **non** (0.896) | **non** (0.007 vs -0.005) | REJETÉ |
| `D_top25` | oui (0.63) | oui (0.940) | **non** (0.894) | **non** (0.026 vs -0.008) | REJETÉ |
| `F_near25` | oui (0.70) | **non** (0.838) | **non** (0.889) | **non** (0.020 vs -0.013) | REJETÉ |

