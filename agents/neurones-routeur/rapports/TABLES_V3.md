# P.U.L.S.E. v3 — routeur : tables générées par `analysis_router3.py`

3 graines, 12 lots de test indépendants par tâche (144 décisions par bras).

## 1. Exactitude par bras et par nombre d'exemples

| bras | exemples | global | T11/T12 | T3/T11 | écart graines (global) |
|---|---|---|---|---|---|
| `R0_v2` | 64 | 0.903 | 0.486 | 0.653 | 0.076 |
| `R0_v2` | 128 | 0.944 | 0.722 | 0.764 | 0.021 |
| `R0_v2` | 256 | 0.979 | 0.903 | 0.917 | 0.014 |
| `R0_v2` | 512 | 0.986 | 0.917 | 0.972 | 0.014 |
| `R0_v2` | 1024 | 1.000 | 1.000 | 1.000 | 0.000 |
| `R1_rich` | 64 | 0.921 | 0.611 | 0.639 | 0.028 |
| `R1_rich` | 128 | 0.956 | 0.736 | 0.833 | 0.014 |
| `R1_rich` | 256 | 0.984 | 0.903 | 0.944 | 0.021 |
| `R1_rich` | 512 | 0.986 | 0.917 | 0.972 | 0.014 |
| `R1_rich` | 1024 | 0.998 | 0.986 | 0.986 | 0.007 |
| `R1_rich` | 2048 | 1.000 | 1.000 | 1.000 | 0.000 |
| `R2_fewshot` | 1 | 0.488 | 0.208 | 0.361 | 0.083 |
| `R2_fewshot` | 5 | 0.706 | 0.292 | 0.431 | 0.042 |
| `R2_fewshot` | 10 | 0.785 | 0.347 | 0.444 | 0.042 |
| `R2_fewshot` | 50 | 0.893 | 0.472 | 0.667 | 0.035 |
| `R2_fewshot` | 200 | 0.947 | 0.694 | 0.861 | 0.035 |
| `R2_fewshot` | 500 | 0.956 | 0.736 | 0.875 | 0.021 |
| `R3_contrastive` | 128 | 0.958 | 0.750 | 0.819 | 0.062 |
| `R3_contrastive` | 512 | 0.977 | 0.861 | 0.875 | 0.028 |

## 2. Application du critère (PROTOCOL_V3 §4)

Référence R0 (64 exemples, routeur v2) : global 0.903, paire T11/T12 0.486.

| bras | meilleur réglage | global | T11/T12 | ≥ 0,90 paire | ≥ 0,90 global | écart < gain | verdict |
|---|---|---|---|---|---|---|---|
| `R1_rich` | 2048 | 1.000 | 1.000 | oui | oui | oui (0.000 < 0.097) | **RETENU** |
| `R2_fewshot` | 500 | 0.956 | 0.736 | **non** | oui | oui (0.021 < 0.053) | REJETÉ |
| `R3_contrastive` | 512 | 0.977 | 0.861 | **non** | oui | oui (0.028 < 0.074) | REJETÉ |

Note : la référence R0 elle-même passe le critère dès 256 exemples (voir §1), avec le même score que R1 au même nombre d'exemples. 
Le gain vient donc du nombre d'exemples, pas de la richesse du descripteur.

## 3. Coût

| bras | paramètres | ms par décision | exemples nécessaires | étiquette |
|---|---|---|---|---|
| `R0_v2` | [3132] | 0.08–0.22 | [64, 128, 256, 512, 1024] | non |
| `R1_rich` | [7052] | 0.11–1.45 | [64, 128, 256, 512, 1024, 2048] | non |
| `R2_fewshot` | [192] | 0.05–0.05 | [1, 5, 10, 50, 200, 500] | oui |
| `R3_contrastive` | [7312] | 0.16–0.32 | [128, 512] | non |

