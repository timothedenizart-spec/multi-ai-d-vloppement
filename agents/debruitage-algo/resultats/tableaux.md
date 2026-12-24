## Tableau 1 — Gain de SNR (dB) sur le test par condition

| Méthode | gauss_0db | gauss_5db | gauss_10db | impulsif | mixte |
|---|---|---|---|---|---|
| Wiener spectral (stationnaire) | +4,877 ± 0,014 | +3,664 ± 0,014 | +3,137 ± 0,005 | +3,724 ± 0,015 | +3,943 ± 0,003 |
| Kalman scalaire (marche aléatoire) | +2,538 ± 0,052 | +0,900 ± 0,011 | +0,202 ± 0,006 | +0,921 ± 0,045 | +1,289 ± 0,032 |
| Soustraction spectrale | +9,553 ± 0,007 | +7,777 ± 0,065 | +5,800 ± 0,055 | +7,912 ± 0,047 | +8,331 ± 0,011 |
| Ondelettes à trous, seuillage dur | +0,681 ± 0,062 | +0,064 ± 0,006 | +0,039 ± 0,011 | -0,031 ± 0,002 | +0,032 ± 0,002 |
| Ondelettes à trous, seuillage doux | +1,847 ± 0,009 | +0,738 ± 0,007 | -0,526 ± 0,054 | -0,174 ± 0,010 | +0,732 ± 0,006 |
| Savitzky-Golay | +3,303 ± 0,055 | +2,391 ± 0,002 | +2,240 ± 0,008 | +2,387 ± 0,003 | +2,397 ± 0,003 |
| LMS adaptatif prédictif | +1,918 ± 0,012 | -0,137 ± 0,028 | -1,768 ± 0,021 | -0,554 ± 0,019 | +0,404 ± 0,018 |
| Système — étape 1 seule | +0,682 ± 0,032 | +0,010 ± 0,008 | -0,001 ± 0,000 | +13,167 ± 0,077 | +1,260 ± 0,031 |
| Système — étapes 1+2 | +3,046 ± 0,038 | +3,075 ± 0,032 | +2,655 ± 0,032 | +13,862 ± 0,081 | +4,167 ± 0,030 |
| Système — étapes 1+2+3 | +3,046 ± 0,038 | +3,075 ± 0,032 | +2,655 ± 0,032 | +13,862 ± 0,081 | +4,167 ± 0,030 |

## Tableau 2 — SNR de sortie (dB) et RMSE sur le test par condition

| Méthode | gauss_0db | gauss_5db | gauss_10db | impulsif | mixte |
|---|---|---|---|---|---|
| Wiener spectral (stationnaire) | 4,883 / 0,5705 | 8,671 / 0,3688 | 13,138 / 0,2205 | 8,072 / 0,3987 | 7,337 / 0,4303 |
| Kalman scalaire (marche aléatoire) | 2,543 / 0,7489 | 5,906 / 0,5085 | 10,203 / 0,3097 | 5,270 / 0,5498 | 4,684 / 0,5857 |
| Soustraction spectrale | 9,559 / 0,3352 | 12,784 / 0,2317 | 15,801 / 0,1634 | 12,261 / 0,2479 | 11,726 / 0,2618 |
| Ondelettes à trous, seuillage dur | 0,686 / 0,9292 | 5,070 / 0,5580 | 10,039 / 0,3150 | 4,318 / 0,6172 | 3,427 / 0,6752 |
| Ondelettes à trous, seuillage doux | 1,852 / 0,8090 | 5,744 / 0,5166 | 9,475 / 0,3371 | 4,175 / 0,6259 | 4,127 / 0,6230 |
| Savitzky-Golay | 3,308 / 0,6892 | 7,398 / 0,4269 | 12,240 / 0,2445 | 6,736 / 0,4672 | 5,792 / 0,5141 |
| LMS adaptatif prédictif | 1,923 / 0,8030 | 4,869 / 0,5730 | 8,232 / 0,3889 | 3,795 / 0,6528 | 3,798 / 0,6480 |
| Système — étape 1 seule | 0,687 / 0,9282 | 5,017 / 0,5614 | 10,000 / 0,3163 | 17,516 / 0,1538 | 4,654 / 0,5862 |
| Système — étapes 1+2 | 3,051 / 0,7095 | 8,082 / 0,3953 | 12,656 / 0,2337 | 18,211 / 0,1379 | 7,562 / 0,4202 |
| Système — étapes 1+2+3 | 3,051 / 0,7095 | 8,082 / 0,3953 | 12,656 / 0,2337 | 18,211 / 0,1379 | 7,562 / 0,4202 |

## Tableau 3 — Mesure par étape (gain de SNR moyen, dB sur le test)

| Étape | gauss_0db | gauss_5db | gauss_10db | impulsif | mixte |
|---|---|---|---|---|---|
| Après étape 1 (impulsions) | +0,682 ± 0,032 | +0,010 ± 0,008 | -0,001 ± 0,000 | +13,167 ± 0,077 | +1,260 ± 0,031 |
| Après étape 2 (prédictif AR/Kalman) | +3,046 ± 0,038 | +3,075 ± 0,032 | +2,655 ± 0,032 | +13,862 ± 0,081 | +4,167 ± 0,030 |
| Après étape 3 (raffinement) | +3,046 ± 0,038 | +3,075 ± 0,032 | +2,655 ± 0,032 | +13,862 ± 0,081 | +4,167 ± 0,030 |

## Tableau 4 — Apport incrémental de chaque étape (dB)

| Condition | Δ étape 1 | Δ étape 2 (sur sortie étape 1) | Δ étape 3 (sur sortie étape 2) |
|---|---|---|---|
| gauss_0db | +0,682 | +2,364 | +0,000 |
| gauss_5db | +0,010 | +3,065 | +0,000 |
| gauss_10db | -0,001 | +2,656 | +0,000 |
| impulsif | +13,167 | +0,695 | +0,000 |
| mixte | +1,260 | +2,908 | +0,000 |

## Tableau 5 — Coût (ms par segment de 1024 échantillons, moyenne de 3 graines)

| Méthode | gauss_0db | gauss_5db | gauss_10db | impulsif | mixte |
|---|---|---|---|---|---|
| Wiener spectral (stationnaire) | 0,033 | 0,036 | 0,041 | 0,038 | 0,029 |
| Kalman scalaire (marche aléatoire) | 0,049 | 0,065 | 0,058 | 0,045 | 0,047 |
| Soustraction spectrale | 0,063 | 0,069 | 0,066 | 0,055 | 0,060 |
| Ondelettes à trous, seuillage dur | 0,248 | 0,299 | 0,279 | 0,255 | 0,217 |
| Ondelettes à trous, seuillage doux | 0,303 | 0,342 | 0,384 | 0,303 | 0,298 |
| Savitzky-Golay | 0,021 | 0,020 | 0,036 | 0,022 | 0,021 |
| LMS adaptatif prédictif | 0,510 | 0,583 | 1,172 | 0,866 | 0,445 |
| Système — étape 1 seule | 0,129 | 0,111 | 0,369 | 0,224 | 0,123 |
| Système — étapes 1+2 | 24,369 | 24,845 | 24,627 | 21,663 | 20,602 |
| Système — étapes 1+2+3 | 24,497 | 24,981 | 24,753 | 21,772 | 20,699 |

## Tableau 6 — Paramètres calés (train) et sélectionnés (validation)

| Condition | Étape 1 (fenêtre, k) | Étape 2 (mode, ordre, r) | Étape 3 (lambda) |
|---|---|---|---|
| gauss_0db | 5, 2.0 | local, p=16, r=0.8691 | λ=0.0 |
| gauss_5db | 5, 5.0 | local, p=16, r=0.3155 | λ=0.0 |
| gauss_10db | 9, 6.0 | local, p=16, r=0.1000 | λ=0.0 |
| impulsif | 9, 3.5 | local, p=16, r=0.0284 | λ=0.0 |
| mixte | 5, 4.0 | local, p=16, r=0.3437 | λ=0.0 |

## Tableau 7 — Gain moyen sur les 3 graines de test (moyenne ± écart-type entre graines)

**gauss_0db** — SNR d'entrée moyen par graine : 0,010, 0,000, 0,006
- Wiener spectral (stationnaire) : +4,877 ± 0,014
- Kalman scalaire (marche aléatoire) : +2,538 ± 0,052
- Soustraction spectrale : +9,553 ± 0,007
- Ondelettes à trous, seuillage dur : +0,681 ± 0,062
- Ondelettes à trous, seuillage doux : +1,847 ± 0,009
- Savitzky-Golay : +3,303 ± 0,055
- LMS adaptatif prédictif : +1,918 ± 0,012
- Système — étape 1 seule : +0,682 ± 0,032
- Système — étapes 1+2 : +3,046 ± 0,038
- Système — étapes 1+2+3 : +3,046 ± 0,038

**gauss_5db** — SNR d'entrée moyen par graine : 5,003, 5,010, 5,007
- Wiener spectral (stationnaire) : +3,664 ± 0,014
- Kalman scalaire (marche aléatoire) : +0,900 ± 0,011
- Soustraction spectrale : +7,777 ± 0,065
- Ondelettes à trous, seuillage dur : +0,064 ± 0,006
- Ondelettes à trous, seuillage doux : +0,738 ± 0,007
- Savitzky-Golay : +2,391 ± 0,002
- LMS adaptatif prédictif : -0,137 ± 0,028
- Système — étape 1 seule : +0,010 ± 0,008
- Système — étapes 1+2 : +3,075 ± 0,032
- Système — étapes 1+2+3 : +3,075 ± 0,032

**gauss_10db** — SNR d'entrée moyen par graine : 9,991, 10,003, 10,008
- Wiener spectral (stationnaire) : +3,137 ± 0,005
- Kalman scalaire (marche aléatoire) : +0,202 ± 0,006
- Soustraction spectrale : +5,800 ± 0,055
- Ondelettes à trous, seuillage dur : +0,039 ± 0,011
- Ondelettes à trous, seuillage doux : -0,526 ± 0,054
- Savitzky-Golay : +2,240 ± 0,008
- LMS adaptatif prédictif : -1,768 ± 0,021
- Système — étape 1 seule : -0,001 ± 0,000
- Système — étapes 1+2 : +2,655 ± 0,032
- Système — étapes 1+2+3 : +2,655 ± 0,032

**impulsif** — SNR d'entrée moyen par graine : 4,254, 4,375, 4,418
- Wiener spectral (stationnaire) : +3,724 ± 0,015
- Kalman scalaire (marche aléatoire) : +0,921 ± 0,045
- Soustraction spectrale : +7,912 ± 0,047
- Ondelettes à trous, seuillage dur : -0,031 ± 0,002
- Ondelettes à trous, seuillage doux : -0,174 ± 0,010
- Savitzky-Golay : +2,387 ± 0,003
- LMS adaptatif prédictif : -0,554 ± 0,019
- Système — étape 1 seule : +13,167 ± 0,077
- Système — étapes 1+2 : +13,862 ± 0,081
- Système — étapes 1+2+3 : +13,862 ± 0,081

**mixte** — SNR d'entrée moyen par graine : 3,396, 3,422, 3,367
- Wiener spectral (stationnaire) : +3,943 ± 0,003
- Kalman scalaire (marche aléatoire) : +1,289 ± 0,032
- Soustraction spectrale : +8,331 ± 0,011
- Ondelettes à trous, seuillage dur : +0,032 ± 0,002
- Ondelettes à trous, seuillage doux : +0,732 ± 0,006
- Savitzky-Golay : +2,397 ± 0,003
- LMS adaptatif prédictif : +0,404 ± 0,018
- Système — étape 1 seule : +1,260 ± 0,031
- Système — étapes 1+2 : +4,167 ± 0,030
- Système — étapes 1+2+3 : +4,167 ± 0,030

## Tableau 8 — Système vs meilleur classique seul (par condition)

| Condition | Meilleur classique seul | Gain (dB) | Système 3 étapes (dB) | Écart (dB) | Système bat le meilleur ? |
|---|---|---|---|---|---|
| gauss_0db | Soustraction spectrale | +9,553 | +3,046 | -6,508 | non |
| gauss_5db | Soustraction spectrale | +7,777 | +3,075 | -4,701 | non |
| gauss_10db | Soustraction spectrale | +5,800 | +2,655 | -3,145 | non |
| impulsif | Soustraction spectrale | +7,912 | +13,862 | +5,950 | oui |
| mixte | Soustraction spectrale | +8,331 | +4,167 | -4,164 | non |

