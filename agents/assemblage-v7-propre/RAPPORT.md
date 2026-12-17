# Rapport assemblage-v7-propre — revalidation de v7 sur le banc propre (verif-v2), sans réentraînement

Branche `freebuff/assemblage-v7-propre`, créée depuis `freebuff/assemblage-v7` (`1a21ede`),
avec le banc propre construit par `freebuff/verif-v2` (`c14a11a`). Tous les chiffres viennent
des JSON commités dans `mesures/clean_eval/` (57 réévaluations) et de
`mesures/resume_propre.json`, produits par `src/eval_clean.py`, `src/run_evals.py` et
`src/aggregate_propre.py` exécutés sur cette machine (Windows, torch CPU, 1 thread, un seul
processus d'évaluation à la fois ; le run palier 2 en cours n'a pas été touché). **Aucun
réentraînement** : seuls des checkpoints déjà entraînés (v7 et v6) ont été réévalués.

## Verdict

**Ce qui tient sur le banc propre :**

- **Tâche 1 — `d_mlp384` bat le contrôle socle seul, 10 graines : réussi.** Banc propre large :
  `d_mlp384 − ctrl = −0,010748 bpc` (SE 0,000672 ; **10/10** ; t = −15,99 ; p = 6,5e-8).
  Banc propre externe : **−0,010975** (SE 0,000409 ; **10/10** ; t = −26,84 ; p = 6,7e-10).
  Sur l'ancien banc fuité, le même écart était −0,010799 (p = 4,9e-10) et −0,010544
  (p = 9,7e-10) : **l'amplitude du gain ne change pas**, le banc propre est simplement plus
  dur en valeur absolue et plus bruité sur le large (voir §1).
- **Tâche 2 — factoriel clé × CE_key (3 graines) : direction confirmée, puissance plus faible.**
  Le **module clé seul** reste neutre : `k_noce − d_mlp384` = −0,000034 large (2/3, p = 0,952) ;
  +0,000051 ext (1/3, p = 0,573). La **perte CE_key coûte**, surtout sur le large :
  `ce_nokey − d_mlp384` = +0,003425 (0/3, p = 0,0042) ; `k_ce − k_noce` = +0,002066
  (0/3, p = 0,0094). Sur le banc propre externe, les trois graines gardent le signe mais
  p = 0,12–0,15 à n = 3 (+0,002367 ; +0,001703). `k_ce − ce_nokey` = −0,001393 large (3/3,
  p = 0,139), −0,000613 ext (3/3, p = 0,233) : récupération partielle par la clé sous CE_key,
  non significative ici. **Conclusion conservée : la perte CE_key pénalise, le module clé seul
  n'apporte rien ; sur le petit banc propre, seuls les écarts du large restent significatifs
  à 3 graines.**
- **Tâche 3 — gel prolongé 800 → 3 200 → 4 000 (3 graines) : le gain tient, 4 000 > 3 200
  confirmé sur l'externe, pas établi sur le large propre.** `3200 − 800` : −0,007664 large
  (3/3, p = 0,010) et −0,007504 ext (3/3, p = 0,045). `4000 − 800` : −0,008643 large (3/3,
  p = 0,048) et −0,008759 ext (3/3, p = 0,033). `4000 − 3200` : −0,000979 large (2/3,
  p = 0,505 ; graines −0,003285 / −0,000485 / +0,000834) mais −0,001255 ext (3/3, p = 0,0057).
  Les deux prolongations battent `ctrl` 3/3 sur les deux bancs (large −0,020529 à 3 200 et
  −0,021508 à 4 000, p ≤ 0,007). La courbe `val_full` (indépendante du banc de test) reste
  celle de v7 : la pente ralentit, sans plateau.
- **Tâche 4 — largeur 512 vs 384 (3 graines) : partiel, statu quo.** `d_mlp512 − d_mlp384` :
  −0,000698 large (SE 0,000477 ; 3/3 ; t = −1,46 ; p = 0,281) et −0,000287 ext (SE 0,000123 ;
  3/3 ; t = −2,34 ; p = 0,145). Même signal faible que sur l'ancien banc (−0,000463 large
  p = 0,261 ; −0,000408 ext p = 0,055), non significatif sur le banc propre. `d_mlp384` reste
  le meilleur bras retenu.
- **Référence v6 sur banc propre : `d_mlp384` (642 978 p) bat `d_mlp` v6 (624 354 p).**
  5 graines 0–4 appariées : `v7 d_mlp384 − v6 d_mlp` = **−0,001616 large** (SE 0,000217 ;
  **5/5** ; t = −7,43 ; p = 0,0018) et **−0,001277 ext** (SE 0,000324 ; **5/5** ; t = −3,94 ;
  p = 0,017). Contre `d_nokey` v6 : −0,001380 large (5/5, p = 0,022) et −0,001215 ext
  (5/5, p = 8,8e-6). Le gain de la largeur 384 sur la référence v6 est donc réel et confirmé
  sur les deux bancs propres.

**Ce qui change par rapport aux chiffres v7 sur le banc fuité :**

- Les bpc absolus sont plus élevés sur le banc propre (plus dur) : pour `d_mlp384`,
  1,852594 / 2,011061 contre 1,930762 / 1,898344 sur l'ancien banc (large / externe).
- Le banc propre large est **petit (116 phrases / 4 207 tokens)** : l'incertitude y augmente.
  Pour `d_mlp384 − ctrl`, la SE passe de 0,000388 à 0,000672 (**×1,73**), l'écart-type entre
  graines de 0,0057 à 0,0098, et p de 4,9e-10 à 6,5e-8 (toujours 10/10 et très significatif).
  Le banc propre externe (10 818 tokens) garde une SE stable (0,000410 → 0,000409).
- Les petits écarts à 3 graines perdent la significativité sur le banc propre large/externe
  sans changer de sens : `ce_nokey − d_mlp384` ext p = 0,046 → 0,152 ; `k_ce − k_noce` ext
  p = 0,019 → 0,120 ; `4000 − 3200` large p = 0,016 → 0,505 ; `d_mlp512 − d_mlp384` ext
  p = 0,055 → 0,145. Les tailles d'effet restent du même ordre.
- La comparaison à la référence v6 se confirme sur 5 graines et donne un écart légèrement
  plus grand sur le large propre (0–2 : −0,001958 contre −0,001444 sur l'ancien banc publié).

**Ce qui reste :** le banc propre large (116 phrases / 4 207 tokens) manque de puissance pour
les contrastes à n = 3 (CE_key sur l'externe, 4 000 vs 3 200 sur le large, largeur 512) ;
un banc propre plus grand serait nécessaire pour trancher ces petits effets. `val_full` (déjà
hors fuite train→test) et le test40 (ancien banc fuité) ne sont pas réévalués ici ; les
conclusions sur `val_full` de v7 restent valables telles quelles.

## 1. Banc propre et incertitude

Règle (verif-v2, `src/build_clean_bench.py`) : **n = 8 sur les tokens BPE**, une phrase est
exclue si un de ses 8-grammes de tokens apparaît dans `train.txt` ou dans une des 256 fenêtres
`val_sub256`, ou si son intervalle de tokens recoupe `val_sub256`, ou doublon.

| banc propre | phrases / tokens | sha256 CSV | ancien banc publié | phrases / tokens |
|---|---|---|---|---|
| large | **116 / 4 207** | `db24705829b619412f713804117ae9138e104362aa92f1c323857bf25cd432dd` | `test_large_v3` | 275 / 24 827 |
| externe | **232 / 10 818** | `c56cb312385b208fed10873f75f9ff4b1c33c1d85ca733526ddf6a530248bf26` | `test_ext_v6` | 462 / 40 620 |

Les CSV propres sont copiés dans `work/clean/` (non commité, texte brut) ; leur sha256 est
vérifié à chaque évaluation et identique aux valeurs verif-v2. Le banc large propre est
**2,4 fois plus petit en phrases et 5,9 fois plus petit en tokens** que l'ancien : c'est la
source de la SE plus grande sur le large. `val_full` (val.txt entier) n'est pas concerné par
la fuite train→test.

## 2. Méthode et contrôles

- 57 checkpoints réévalués : 32 finaux v7 (`ctrl` 0–9, `d_mlp384` 0–9, `d_mlp512`, `k_ce`,
  `k_noce`, `ce_nokey` 0–2), 6 snapshots de prolongation (`v7ext3200`/`v7ext4000_d_mlp384`
  0–2), 19 v6 (`ctrl`, `b`, `d` 0–2 ; `d_mlp`, `d_nokey` 0–4). Temps total d'évaluation
  234,0 s (1 thread) ; pic RSS max 1,066 GiB, garde 5,80 GiB jamais déclenchée.
- **Contrôle de reproduction ancien banc** : graine 0 de chaque bras réévaluée aussi sur
  l'ancien banc (13 contrôles). Écart max avec les chiffres v7 publiés (ou verif-v2 pour v6) :
  **0,000e+00** (correspondance exacte).
- **Contrôle croisé v6 banc propre** : 19 fichiers comparés aux JSON `clean_eval` de verif-v2 :
  écart max 0,0 sur large et externe. `v6 d_mlp − d_nokey` recalculé ici redonne exactement
  verif-v2 : +0,000236 large (SE 0,000414 ; 2/5 ; p = 0,598) et +0,000062 ext (SE 0,000316 ;
  3/5 ; p = 0,854).
- **Protocole v7 = v6 côté contrôle** : les checkpoints `v7 ctrl` et `v6 ctrl` graines 0–2
  donnent exactement les mêmes bpc propres (delta = 0,000000 sur les deux bancs).
- Stats : delta apparié `X − Y` par graine (bpc plus bas = mieux ; négatif = X meilleur),
  SE = écart-type apparié (ddof=1)/√n, t = moyenne/SE, p bilatéral Student df = n − 1,
  graines gagnantes = delta < 0. Même méthode que `aggregate_v7.py`.

## 3. Tâche 1 — d_mlp384 vs ctrl, 10 graines 0–9

Moyennes ± écart-type (ddof=0), banc propre :

| bras | params | propre large | propre externe |
|---|---|---|---|
| ctrl | 605 538 | 1,863342 ± 0,009831 | 2,022036 ± 0,007364 |
| d_mlp384 | 642 978 | 1,852594 ± 0,009643 | 2,011061 ± 0,007159 |

| comparaison `d_mlp384 − ctrl` | moyenne | SE | gagnantes | t | p |
|---|---|---|---|---|---|
| **propre large** | **−0,010748** | **0,000672** | **10/10** | **−15,99** | **6,5e-8** |
| **propre externe** | **−0,010975** | **0,000409** | **10/10** | **−26,84** | **6,7e-10** |
| ancien large (v7 publié) | −0,010799 | 0,000388 | 10/10 | −27,81 | 4,9e-10 |
| ancien externe (v7 publié) | −0,010544 | 0,000410 | 10/10 | −25,75 | 9,7e-10 |

Écarts par graine (propre large, 0→9) : −0,012508 · −0,013153 · −0,012936 · −0,009775 ·
−0,013327 · −0,008179 · −0,008068 · −0,011235 · −0,009531 · −0,008772.
Propre externe : −0,009777 · −0,011996 · −0,012003 · −0,012596 · −0,012281 · −0,011706 ·
−0,008830 · −0,010229 · −0,010458 · −0,009872. Les 10 graines sont négatives sur les deux bancs.
`val_full` v7 publié (non concerné par la fuite du banc de test) : −0,011318 (SE 0,000255 ;
10/10 ; p = 7,4e-12), inchangé.

## 4. Tâche 2 — factoriel module clé × perte CE_key, 3 graines 0–2

Moyennes ± écart-type (ddof=0), banc propre large / externe :

| bras | clé | CE_key | params | propre large | propre externe |
|---|---|---|---|---|---|
| ctrl | — | — | 605 538 | 1,869615 ± 0,003001 | 2,022815 ± 0,008991 |
| d_mlp384 | non | non | 642 978 | 1,856749 ± 0,002854 | 2,011557 ± 0,008519 |
| k_noce | oui | non | 660 164 | 1,856715 ± 0,003553 | 2,011608 ± 0,008411 |
| k_ce | oui | oui | 660 164 | 1,858781 ± 0,003621 | 2,013311 ± 0,007868 |
| ce_nokey | non | oui (tête) | 643 468 | 1,860174 ± 0,003060 | 2,013923 ± 0,007719 |

| comparaison | propre large | propre externe | ancien large (rappel v7) |
|---|---|---|---|
| k_noce − d_mlp384 | −0,000034 (SE 0,000497 ; 2/3 ; p = 0,952) | +0,000051 (SE 0,000077 ; 1/3 ; p = 0,573) | +0,000049 (1/3 ; p = 0,797) |
| ce_nokey − d_mlp384 | +0,003425 (SE 0,000223 ; 0/3 ; p = 0,0042) | +0,002367 (SE 0,001046 ; 0/3 ; p = 0,152) | +0,003641 (0/3 ; p = 0,0063) |
| k_ce − k_noce | +0,002066 (SE 0,000202 ; 0/3 ; p = 0,0094) | +0,001703 (SE 0,000651 ; 0/3 ; p = 0,120) | +0,002224 (0/3 ; p = 0,0112) |
| k_ce − ce_nokey | −0,001393 (SE 0,000581 ; 3/3 ; p = 0,139) | −0,000613 (SE 0,000363 ; 3/3 ; p = 0,233) | −0,001368 (3/3 ; p = 0,083) |
| k_ce − d_mlp384 | +0,002032 (SE 0,000588 ; 0/3 ; p = 0,0745) | +0,001754 (SE 0,000698 ; 0/3 ; p = 0,129) | +0,002272 (0/3 ; p = 0,0034) |
| interaction (k_ce−k_noce)−(ce_nokey−d_mlp384) | −0,001359 (SE 0,000387 ; 3/3 ; p = 0,072) | −0,000664 (SE 0,000396 ; 3/3 ; p = 0,235) | −0,001417 (3/3 ; p = 0,108) |

Tous les écarts du large sont significatifs pour la perte CE_key (0/3 contre `d_mlp384`,
p ≤ 0,0094) ; sur l'externe propre, le signe est identique sur les 3 graines mais la SE plus
forte (banc plus petit qu'avant pour les 3 graines comparées) laisse p entre 0,12 et 0,15.
`k_ce − ctrl` : −0,010834 large (3/3, p = 0,0031), −0,009505 ext (3/3, p = 0,0070) ;
`k_noce − ctrl` : −0,012900 large (3/3, p = 0,0012), −0,011208 ext (3/3, p = 0,0048) ;
`ce_nokey − ctrl` : −0,009441 large (3/3, p = 2,1e-5), −0,008892 ext (3/3, p = 0,011).

## 5. Tâche 3 — prolongation des pas gelés 800 → 3 200 → 4 000 (3 graines 0–2)

Moyennes ± écart-type (ddof=0), banc propre :

| pas gelés | propre large | propre externe |
|---|---|---|
| 800 (d_mlp384) | 1,856749 ± 0,002854 | 2,011557 ± 0,008519 |
| 3 200 | 1,849085 ± 0,003201 | 2,004053 ± 0,007581 |
| 4 000 | 1,848107 ± 0,003961 | 2,002798 ± 0,007712 |

| comparaison | propre large | propre externe | ancien large (rappel v7) | ancien externe (rappel v7) |
|---|---|---|---|---|
| 3200 − 800 | −0,007664 (SE 0,000771 ; 3/3 ; p = 0,010) | −0,007504 (SE 0,001642 ; 3/3 ; p = 0,045) | −0,008585 (p = 0,0033) | −0,008007 (p = 0,0039) |
| 4000 − 800 | −0,008643 (SE 0,001969 ; 3/3 ; p = 0,048) | −0,008759 (SE 0,001642 ; 3/3 ; p = 0,033) | −0,009600 (p = 0,0017) | −0,009102 (p = 0,0039) |
| 4000 − 3200 | −0,000979 (SE 0,001215 ; 2/3 ; p = 0,505) | −0,001255 (SE 0,000095 ; 3/3 ; p = 0,0057) | −0,001016 (p = 0,016) | −0,001095 (p = 0,0035) |
| 3200 − ctrl | −0,020529 (SE 0,000600 ; 3/3 ; p = 0,00085) | −0,018763 (SE 0,001358 ; 3/3 ; p = 0,0052) | −0,019376 (p = 0,0022) | −0,018222 (p = 0,0002) |
| 4000 − ctrl | −0,021508 (SE 0,001811 ; 3/3 ; p = 0,0070) | −0,020018 (SE 0,001315 ; 3/3 ; p = 0,0043) | −0,020392 (p = 0,0022) | −0,019317 (p = 0,0002) |

Écart par graine `4000 − 3200` (propre large) : graine 0 −0,003285 ; graine 1 −0,000485 ;
graine 2 +0,000834. Sur l'externe propre, les 3 graines sont négatives (−0,001407 / −0,001080 /
−0,001278). La prolongation reste donc gagnante à 3 200 et 4 000 sur les deux bancs propres ;
le pas supplémentaire 3 200 → 4 000 est confirmé sur l'externe et non établi sur le large
propre à 3 graines (p = 0,505). `val_full` v7 (courbe inchangée) : 800 = 1,910766 ;
3 200 = 1,903092 ; 4 000 = 1,901738 ; pente décroissante, pas de plateau.

## 6. Tâche 4 — largeur 512 vs 384 (3 graines 0–2)

| bras | params | propre large | propre externe |
|---|---|---|---|
| d_mlp384 | 642 978 | 1,856749 ± 0,002854 | 2,011557 ± 0,008519 |
| d_mlp512 | 655 394 | 1,856051 ± 0,003458 | 2,011270 ± 0,008423 |

| comparaison | propre large | propre externe | ancien large (rappel v7) | ancien externe (rappel v7) |
|---|---|---|---|---|
| d_mlp512 − d_mlp384 | −0,000698 (SE 0,000477 ; 3/3 ; t = −1,46 ; p = 0,281) | −0,000287 (SE 0,000123 ; 3/3 ; t = −2,34 ; p = 0,145) | −0,000463 (2/3 ; p = 0,261) | −0,000408 (3/3 ; p = 0,055) |
| d_mlp512 − ctrl | −0,013563 (SE 0,000509 ; 3/3 ; p = 0,0014) | −0,011546 (SE 0,000683 ; 3/3 ; p = 0,0035) | −0,011255 (p = 0,0099) | −0,010624 (p = 0,0035) |

Verdict inchangé : léger avantage moyen de 512 (3/3 sur les deux bancs propres), mais non
significatif ; `d_mlp384` reste retenu.

## 7. Situation face à la référence propre v6 (5 graines)

Rappel verif-v2 (5 graines 0–4, banc propre) : `d_mlp` v6 et `d_nokey` v6 sont équivalents
(`d_mlp − d_nokey` = +0,000236 large, p = 0,598 ; +0,000062 externe, p = 0,854), `d_mlp`
(624 354 p) retenu comme référence. Nos réévaluations des checkpoints v6 retrouvent ces
chiffres à l'identique (§2).

| bras v6 (propre, moyens) | seeds | params | propre large | propre externe |
|---|---|---|---|---|
| ctrl | 0–2 | 605 538 | 1,869615 ± 0,003001 | 2,022815 ± 0,008991 |
| b | 0–2 | 635 255 | 1,861926 ± 0,003823 | 2,015338 ± 0,007481 |
| d | 0–2 | 644 614 | 1,860837 ± 0,003153 | 2,014182 ± 0,007064 |
| d_mlp | 0–4 | 624 354 | 1,857950 ± 0,009933 | 2,013817 ± 0,007777 |
| d_nokey | 0–4 | 627 428 | 1,857714 ± 0,009665 | 2,013755 ± 0,008263 |
| v7 d_mlp384 | 0–4 | 642 978 | 1,856334 ± 0,009986 | 2,012540 ± 0,008287 |

Comparaisons appariées `v7 d_mlp384 − v6` (banc propre) :

| comparaison | graines | propre large | propre externe |
|---|---|---|---|
| **d_mlp384 − d_mlp** | **0–4** | **−0,001616** (SE 0,000217 ; **5/5** ; t = −7,43 ; p = 0,0018) | **−0,001277** (SE 0,000324 ; **5/5** ; t = −3,94 ; p = 0,017) |
| d_mlp384 − d_mlp | 0–2 | −0,001958 (SE 0,000067 ; 3/3 ; p = 0,0012) | −0,001471 (SE 0,000551 ; 3/3 ; p = 0,116) |
| d_mlp384 − d_nokey | 0–4 | −0,001380 (SE 0,000378 ; 5/5 ; t = −3,65 ; p = 0,022) | −0,001215 (SE 0,000042 ; 5/5 ; t = −28,69 ; p = 8,8e-6) |
| d_mlp512 − d_mlp | 0–2 | −0,002656 (3/3 ; p = 0,025) | −0,001758 (3/3 ; p = 0,072) |
| d_mlp384 − d | 0–2 | −0,004088 (3/3 ; p = 0,0089) | −0,002626 (3/3 ; p = 0,168) |
| d_mlp384 − b | 0–2 | −0,005177 (3/3 ; p = 0,017) | −0,003782 (3/3 ; p = 0,036) |
| d_mlp384 − ctrl | 0–2 | −0,012866 (3/3 ; p = 0,00022) | −0,011259 (3/3 ; p = 0,0043) |

Écarts par graine `d_mlp384 − v6 d_mlp` (propre large, 0–4) : −0,002063 · −0,001977 ·
−0,001833 · −0,000956 · −0,001251. Propre externe : −0,001962 · −0,000371 · −0,002079 ·
−0,000972 · −0,001002. Sur les anciens bancs publiés (graines 0–2 seulement), le même écart
valait −0,001444 large (p = 0,015), −0,001416 externe (p = 0,070), −0,001489 `val_full`
(p = 0,023) : **le gain de `d_mlp384` sur `d_mlp` v6 est confirmé sur le banc propre, et
même un peu plus net sur le large (5/5 graines).** Face à `d_nokey` v6 sur l'ancien banc
(0–2) : −0,001421 large (p = 0,021), −0,001146 externe (p = 0,0017).

## 8. Limites

- **Banc propre large petit** : 116 phrases / 4 207 tokens. L'écart-type entre graines y est
  ~1,7 fois plus grand que sur l'ancien banc large ; les contrastes à n = 3 (CE_key sur
  l'externe, 4 000 vs 3 200 sur le large, largeur 512) ont des p non significatifs malgré des
  signes cohérents. Les comparaisons restent appariées (mêmes phrases, mêmes graines), donc
  valides, mais leur puissance est limitée.
- `val_full`, `val_sub256` et `test40` n'ont pas été réévalués : `val_full` ne dépend pas de
  la fuite du banc de test (valeurs v7 conservées) ; `test40` est sur l'ancien banc et n'est
  pas un critère propre.
- Les scripts ne réentraînent rien ; les checkpoints v6 seeds 3–4 de `d_mlp`/`d_nokey` sont
  ceux réentraînés par verif-v2 (`fresh/agents/assemblage-v6/work/full/`), déjà validés.
- p-valeurs à n = 3 descriptives (comme v7 et verif-v2) ; pas de correction de multiplicité.

## 9. Fichiers et repro

- `src/eval_clean.py` : réévalue un checkpoint v7 ou v6 sur le banc propre (+ `--old` pour
  l'ancien banc) ; vérifie les sha256, 1 thread, garde 5,80 Gio.
- `src/run_evals.py` : file séquentielle des 57 checkpoints (saute les sorties existantes).
- `src/aggregate_propre.py` : agrégat complet, mêmes stats que v7, comparaisons v7/v6 et
  reproduction ; écrit `mesures/resume_propre.json`.
- `mesures/clean_eval/clean_eval_*.json` (57 fichiers), `mesures/resume_propre.json`.
- `README.md` : prérequis locaux (checkpoints, entrées, CSV propres non commités).
- Pas de poids, pas de corpus brut, pas de `__pycache__` commités (`work/` et `*.pt` ignorés).

```bash
cd agents/assemblage-v7-propre
python -u src/run_evals.py
python src/aggregate_propre.py
```
