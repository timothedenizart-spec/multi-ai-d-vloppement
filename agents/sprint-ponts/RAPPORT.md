# Rapport sprint-ponts — idées légères sur le pont MLP dense (P.U.L.S.E., 21/12)

Branche `freebuff/sprint-ponts`, créée depuis `freebuff/assemblage-v7-propre` (`0b6a833`,
qui contient v7 et v7-propre). Tous les chiffres viennent des JSON commités dans `mesures/`
(`resume_sprint.json`, `resume_full.json`, 24 + 6 + 3 runs), produits par `src/train_sprint.py`,
`src/train_full.py`, `src/aggregate_sprint.py` et `src/aggregate_full.py` exécutés sur cette
machine (Windows, torch 2.15.0+cpu, 1 thread, un seul processus à la fois,
`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0`).

## Dernier pas — capacité (+9 504 p) ou petit pont 96 ?

**Réponse nette : le gain vient de la capacité, pas du petit pont 96.** Protocole réduit
(400 pas, 6 graines 0–5, contrôle `base384`), nouveaux runs `mlp480` = MLP unique
48→480→48 (46 752 p de pont, 652 290 p totales, soit 192 p de moins que `dual`).

| comparaison | métrique | delta | SE | gagnantes | t | p | par graine |
|---|---|---|---|---|---|---|---|
| `mlp480 − base384` | **propre externe (critère)** | **−0,000381** | 0,000194 | 4/6 | −1,96 | 0,1074 | −0,000250 / +0,000039 / −0,001007 / −0,000750 / +0,000237 / −0,000553 |
| | propre large | −0,000267 | 0,000167 | 4/6 | −1,60 | 0,1704 | |
| | ancien externe v6 | −0,000379 | 0,000063 | 6/6 | −6,05 | 0,0018 | |
| | ancien élargi v3 | −0,000348 | 0,000127 | 5/6 | −2,74 | 0,0406 | |
| | val_sub256 | −0,000369 | 0,000118 | 5/6 | −3,12 | 0,0262 | |
| `dual − mlp480` | **propre externe (critère)** | **−0,000054** | 0,000116 | 4/6 | −0,47 | **0,6583** | −0,000192 / −0,000092 / +0,000409 / −0,000006 / −0,000455 / +0,000010 |
| | propre large | −0,000147 | 0,000163 | 5/6 | −0,90 | 0,4092 | |
| | ancien externe v6 | −0,000051 | 0,000022 | 5/6 | −2,33 | 0,0668 | |
| | ancien élargi v3 | −0,000043 | 0,000107 | 3/6 | −0,41 | 0,7021 | |
| | val_sub256 | +0,000039 | 0,000132 | 3/6 | +0,30 | 0,7785 | |

`mlp480` reproduit l'essentiel du gain de `dual` (−0,00038 sur le critère ; −0,00038 à
−0,00035 sur les autres bancs, 6/6 sur l'ancien externe). L'écart direct `dual − mlp480`
est quasi nul sur le critère (−0,000054 bpc, p = 0,66), non significatif partout (seul
l'ancien externe approche p = 0,067 pour −0,000051), et change de signe sur `val_sub256`
(+0,000039). Le petit pont 96 n'apporte donc rien de démontrable au-delà des paramètres
qu'il ajoute : `dual` (384 + 96) et `mlp480` unique sont équivalents.

Le bras « `dual` sans le pont 96 (384 seul) » est exactement le contrôle `base384` : même
classe, même initialisation, même entraînement ; retirer le petit pont de `dual` redonne
bit à bit le contrôle, donc écart nul par construction. Il n'y a pas d'effet
« postnorm-like » à retrouver puisque `dual` n'utilise pas de LayerNorm de sortie.

**Recommandation finale** : ne pas ajouter `dual` ; retenir le **MLP unique 48→480→48**
(46 752 p de pont, +9 312 p vs `d_mlp384`, 652 290 p totales) avec un effet attendu
−0,0004 bpc. Il est plus simple que `dual`, coûte 192 paramètres de moins et donne le même
résultat. Avant intégration définitive : confirmer `mlp480` sur 6–10 graines en protocole
complet v7 (le protocole réduit donne p = 0,11 sur le critère propre ; l'ancien externe
est significatif 6/6 p = 0,0018) et vérifier la tenue après prolongation gelée 4 000 pas.
Le gain reste faible (~0,02 % relatif) et vient de la largeur, pas d'une nouvelle porte
ni d'une nouvelle connexion.

## Dernière heure (suite) — combinaison et protocole complet

- **`dual + postnorm` combinés : échoue (non additif, sous-additif).** 6 graines 0–5, 400 pas,
même contrôle `base384` : `dual_postnorm − base384` sur le critère = **−0,000225**
(SE 0,000244 ; 4/6 ; t = −0,92 ; p = 0,3996) ; propre large +0,000040 (3/6 ; p = 0,896) ;
ancien externe −0,000293 (5/6 ; p = 0,081) ; ancien élargi −0,000221 (4/6 ; p = 0,310) ;
`val_sub256` −0,000258 (5/6 ; p = 0,161). L'attendu additif était −0,000867 sur le critère
(dual −0,000435 + postnorm −0,000432) ; l'observé est −0,000225. L'interaction
`observé − attendu` est positive et significative sur les 5 métriques : critère **+0,000642**
(SE 0,000065 ; 0/6 ; p = 0,0002), large +0,000454 (p = 0,021), ancien externe +0,000534
(p = 0,0032), ancien élargi +0,000473 (p = 0,0011), `val_sub256` +0,000459 (p = 0,0005).
Les deux améliorations se recouvrent (redondance) ; les combiner n'apporte rien de plus et
perd même le gain individuel. Le bras combiné ajoute 9 600 p de pont (47 136 ; 652 674 p
totales).
- **`dual` sur le protocole v7 complet (600 pas conjoints puis 800 pas gelés, 3 graines 0–2)
contre `d_mlp384` v7/v7-propre : direction favorable sur les 7 métriques, mais non
significatif à n = 3.** Les références sont les JSON v7 (`arm_d_mlp384_s0..2.json`) et
v7-propre (`clean_eval_v7_d_mlp384_s0..2.json`), mêmes socles `base_s0..2`, mêmes lots,
mêmes pas, même lr ; aucun réentraînement du contrôle. Écarts appariés `dual − d_mlp384` :

| métrique | `dual` | `d_mlp384` | delta | SE | gagnantes | t | p |
|---|---|---|---|---|---|---|---|
| banc propre externe (critère) | 2,011020 | 2,011557 | **−0,000537** | 0,000217 | 3/3 | −2,47 | 0,1320 |
| banc propre large | 1,856494 | 1,856749 | −0,000255 | 0,000287 | 2/3 | −0,89 | 0,4676 |
| ancien externe v6 | 1,898044 | 1,898433 | −0,000389 | 0,000114 | 3/3 | −3,40 | 0,0765 |
| ancien élargi v3 | 1,929614 | 1,929897 | −0,000282 | 0,000169 | 3/3 | −1,67 | 0,2369 |
| `val_full` | 1,910376 | 1,910766 | −0,000389 | 0,000111 | 3/3 | −3,50 | 0,0728 |
| `val_sub256` | 1,882323 | 1,882645 | −0,000322 | 0,000134 | 3/3 | −2,40 | 0,1381 |
| test40 (e10) | 2,146925 | 2,147630 | −0,000705 | 0,000617 | 2/3 | −1,14 | 0,3713 |

Par graine (critère) : s0 −0,000127 ; s1 −0,000866 ; s2 −0,000617. Par graine (`val_full`) :
s0 −0,000387 ; s1 −0,000583 ; s2 −0,000198. Le gain moyen (−0,0004 à −0,0005 bpc) est du
même ordre que sur le protocole réduit à 400 pas ; il n'est donc pas dilué par le volet
conjoint, mais la puissance à n = 3 est faible (5 métriques sur 7 à 3/3, p = 0,07–0,24).
Les 3 runs ont duré 11,1 à 12,4 min chacun (665–744 s), au-delà des 10 min : une tranche
d'entraînement lourde tournait sur le PC jusqu'à ~18h05, aucun chiffre de temps machine
n'est donc interprété ici. Pic RSS max 1,176 GiB, garde 5,80 Gio non déclenchée.
- **Recommandation** : faire entrer **`dual`** (ponts 48→384→48 + 48→96→48 en parallèle,
46 944 p de pont, +9 504 p vs `d_mlp384`, 652 482 p totales) comme variante légère du pont,
avec un effet attendu de **−0,0004 à −0,0005 bpc** (~0,02 % relatif). À vérifier avant
généralisation : confirmer sur 6–10 graines en protocole complet (n = 3 ici, p = 0,13 sur le
critère), vérifier la tenue après prolongation gelée 4 000 pas, et vérifier si le gain vient
de la capacité (+9 504 p) plutôt que du petit pont 96. `postnorm` (+96 p seulement, effet
similaire sur 4/5 métriques du protocole réduit, nul sur le banc propre large) reste une
alternative quasi gratuite mais non validée en protocole complet. `dual + postnorm` est
écarté (sous-additif).

## Verdict honnête

Deux idées donnent un petit gain réel mais faible (~0,0004 bpc, ≈ 0,02 % relatif), deux idées
échouent. Aucune ne remplace `d_mlp384` comme nouveau meilleur bras de façon spectaculaire :
le gain est ~25 fois plus petit que l'apport du pont MLP lui-même (~0,011 bpc vs socle).

1. **`dual` (deux ponts 384 + 96 en parallèle) — retenu comme petite amélioration cohérente.**
   6 graines appariées 0–5 : `dual − base384` sur le banc propre externe (critère) =
   **−0,000435 bpc** (SE 0,000106 ; **6/6** ; t = −4,12 ; p = 0,0091). Cohérent sur les 5 métriques :
   banc propre large −0,000415 (SE 0,000124 ; 5/6 ; p = 0,0206), ancien externe v6 −0,000430
   (SE 0,000064 ; 6/6 ; p = 0,0011), ancien élargi v3 −0,000391 (SE 0,000099 ; 6/6 ; p = 0,0109),
   `val_sub256` −0,000330 (SE 0,000066 ; 6/6 ; p = 0,0040). Coût : +9 504 paramètres de pont
   (46 944 au lieu de 37 440 ; +1,5 % du total).
2. **`postnorm` (LayerNorm sur la sortie du MLP avant la porte) — partiel.**
   `postnorm − base384` sur le critère = **−0,000432** (SE 0,000140 ; **6/6** ; t = −3,08 ;
   p = 0,0273). Même amplitude que `dual`, mais **nul sur le banc propre large**
   (+0,000000 ; SE 0,000205 ; 4/6 ; p = 0,999) ; positif sur ancien externe v6 −0,000397
   (6/6 ; p = 0,0095), ancien élargi v3 −0,000303 (5/6 ; p = 0,0571), `val_sub256` −0,000387
   (6/6 ; p = 0,0339). Coût : +96 paramètres seulement. Signal réel sur 4/5 métriques, mais pas
   sur le banc propre large (petit : 4 207 jetons). `dual` est plus cohérent.
3. **`dynamic_gate` (porte vectorielle dépendante de l'entrée : `sigmoid(W_g·norm(h)+b_g)`) —
   échoue / neutre.** 3 graines 0–2 : critère −0,000083 (SE 0,000115 ; 2/3 ; t = −0,72 ;
   p = 0,5443) ; large −0,000213 (p = 0,657) ; ancien externe −0,000128 (p = 0,492) ; ancien
   élargi −0,000026 (p = 0,895) ; `val_sub256` −0,000404 (3/3 ; p = 0,151). Aucun effet
   détectable, +2 352 paramètres pour rien. Écarté.
4. **`silu` (SiLU au lieu de GELU) — clairement pire, écarté.** 3 graines 0–2 :
   critère **+0,002184** (SE 0,000220 ; 0/3 ; t = +9,94 ; p = 0,0100) ; large +0,002259
   (0/3 ; p = 0,0382) ; ancien externe +0,002204 (0/3 ; p = 0,0025) ; ancien élargi +0,002260
   (0/3 ; p = 0,0050) ; `val_sub256` +0,002242 (0/3 ; p = 0,0009). GELU est supérieur ici.

**Ce qu'on retient** : le gain observé pour `dual` est en fait un gain de capacité ; le
meilleur bras simple est le **MLP unique 48→480→48 (`mlp480`)**, équivalent à `dual`
(−0,000054 vs `dual`, p = 0,66) pour 192 paramètres de moins. `postnorm` reste un second
candidat quasi gratuit mais moins cohérent. **Ce qu'on écarte** : `silu` (dégradé net),
`dynamic_gate` (neutre), `dual + postnorm` (sous-additif, interaction +0,000642,
p = 0,0002) et `dual` comme architecture séparée (aucun avantage sur `mlp480`). Voir les
sections « Dernier pas » et « Dernière heure ».

## Protocole

- **Socles** : `base_s{0..5}.pt` de v7 (2800 pas, identiques v5/v6/v7), graines 0–5.
- **Phase** : 400 pas **ponts seuls**, socle figé, lots 2801..3200 (identiques au volet gelé de
  v7), lr ponts 3e-3, AdamW wd 0.01, clip 1.0, batch 8, seq 128. Mêmes graines, mêmes lots,
  mêmes pas, même lr pour tous les bras (appariement strict). 400 pas choisis pour tenir sous
  5 min par run (mesuré 133–182 s par run, évaluations incluses).
- **Écart avec v7** : pas de volet conjoint de 600 pas avant les pas gelés, et 400 pas gelés au
  lieu de 800. Les bpc absolus ne sont donc pas comparables aux chiffres publiés v7/v7-propre ;
  seules les comparaisons appariées internes `variante − base384` sont valides ici.
- **Bras** :
  - `base384` : contrôle, `DenseBridgeMLP` v7 48→384→48, LayerNorm avant, GELU, porte
    vectorielle statique 48 initialisée à 0,1, 37 440 p de pont, 642 978 p totales.
  - `dynamic_gate` : porte `sigmoid(W_g·norm(h)+b_g)` (48→48), `b_g = logit(0.1)` ; 39 744 p de
    pont, 645 282 p totales.
  - `postnorm` : LayerNorm supplémentaire (96 p) sur la sortie du MLP avant la porte ;
    37 536 p de pont, 643 074 p totales.
  - `silu` : SiLU au lieu de GELU, mêmes paramètres.
  - `dual` : deux ponts en parallèle, 48→384→48 puis 48→96→48, sorties sommées ; 46 944 p de
    pont, 652 482 p totales.
- **Métriques** : critère = banc propre externe (`test_ext_v6_clean.csv`, 232 phrases /
  10 818 jetons, sha256 `c56cb312385b208fed10873f75f9ff4b1c33c1d85ca733526ddf6a530248bf26`) ;
  secondaires = banc propre large (`test_large_v3_clean.csv`, 116 phrases / 4 207 jetons,
  sha256 `db24705829b619412f713804117ae9138e104362aa92f1c323857bf25cd432dd`), ancien externe v6
  (462 / 40 620), ancien élargi v3 (275 / 24 827), `val_sub256` (256 fenêtres).
- **Stats** : delta apparié `variante − base384` par graine (négatif = variante meilleure) ;
  SE = écart-type apparié (ddof=1)/√n ; t = moyenne/SE ; p bilatéral Student df = n−1 ;
  gagnantes = delta < 0. p non corrigées pour la multiplicité (4 variantes × 5 métriques) :
  à lire comme descriptives, avec la cohérence entre métriques.
- **Graines** : 0–2 pour les 5 bras ; 3–5 ajoutées pour `base384`, `postnorm`, `dual`
  (renforcement de la mesure). `dynamic_gate` et `silu` restent à n = 3.
- **Garde-fou** : `MemoryGuard` 5,80 Gio par processus, jamais déclenchée (24 runs rc = 0) ;
  pic RSS max observé ≈ 1,20 GiB. Aucun poids, aucun corpus brut, aucun `__pycache__` commité
  (`work/` ignoré).

## Résultats détaillés

### Moyennes par bras (bpc, plus bas = mieux)

`base384`, `postnorm`, `dual` : 6 graines (0–5). `dynamic_gate`, `silu` : 3 graines (0–2).

| bras | params pont / total | propre externe | propre large | ancien externe | ancien large | val_sub256 | train (s) |
|---|---|---|---|---|---|---|---|
| `base384` | 37 440 / 642 978 | 2,049473 ± 0,006926 | 1,892583 ± 0,007946 | 1,941780 ± 0,003433 | 1,973052 ± 0,004125 | 1,928205 ± 0,003727 | 128,6 |
| `dynamic_gate` | 39 744 / 645 282 | 2,052743 ± 0,004402 | 1,895566 ± 0,003738 | 1,942176 ± 0,002443 | 1,973118 ± 0,005176 | 1,925917 ± 0,001822 | 132,0 |
| `postnorm` | 37 536 / 643 074 | 2,049041 ± 0,006816 | 1,892583 ± 0,008069 | 1,941383 ± 0,003428 | 1,972749 ± 0,004170 | 1,927818 ± 0,003587 | 118,7 |
| `silu` | 37 440 / 642 978 | 2,055010 ± 0,004656 | 1,898038 ± 0,003754 | 1,944508 ± 0,002669 | 1,975404 ± 0,005210 | 1,928563 ± 0,002112 | 118,0 |
| `dual` | 46 944 / 652 482 | 2,049037 ± 0,006915 | 1,892168 ± 0,007922 | 1,941350 ± 0,003414 | 1,972661 ± 0,004204 | 1,927875 ± 0,003690 | 128,9 |

(± = écart-type ddof=0 entre graines. `base384`/`postnorm`/`dual` : n = 6 ; les deux autres : n = 3.)

### Écarts appariés `variante − base384`

| comparaison | métrique | moyenne | SE | gagnantes | t | p | par graine |
|---|---|---|---|---|---|---|---|
| `dual − base384` | **propre externe (critère)** | **−0,000435** | 0,000106 | **6/6** | −4,12 | **0,0091** | −0,000442 / −0,000054 / −0,000598 / −0,000756 / −0,000218 / −0,000542 |
| | propre large | −0,000415 | 0,000124 | 5/6 | −3,34 | 0,0206 | −0,000411 / −0,000395 / −0,000796 / −0,000281 / +0,000069 / −0,000672 |
| | ancien externe v6 | −0,000430 | 0,000064 | 6/6 | −6,68 | 0,0011 | −0,000350 / −0,000254 / −0,000596 / −0,000611 / −0,000278 / −0,000492 |
| | ancien large v3 | −0,000391 | 0,000099 | 6/6 | −3,94 | 0,0109 | −0,000600 / −0,000230 / −0,000735 / −0,000253 / −0,000097 / −0,000432 |
| | val_sub256 | −0,000330 | 0,000066 | 6/6 | −5,03 | 0,0040 | −0,000315 / −0,000085 / −0,000473 / −0,000468 / −0,000198 / −0,000440 |
| `postnorm − base384` | **propre externe (critère)** | **−0,000432** | 0,000140 | **6/6** | −3,08 | **0,0273** | −0,000788 / −0,000014 / −0,000491 / −0,000837 / −0,000095 / −0,000365 |
| | propre large | +0,000000 | 0,000205 | 4/6 | 0,00 | 0,9991 | −0,000060 / −0,000457 / +0,000800 / +0,000367 / −0,000148 / −0,000500 |
| | ancien externe v6 | −0,000397 | 0,000097 | 6/6 | −4,08 | 0,0095 | −0,000673 / −0,000141 / −0,000648 / −0,000496 / −0,000208 / −0,000215 |
| | ancien large v3 | −0,000303 | 0,000123 | 5/6 | −2,46 | 0,0571 | −0,000666 / −0,000266 / −0,000597 / +0,000100 / −0,000038 / −0,000352 |
| | val_sub256 | −0,000387 | 0,000134 | 6/6 | −2,90 | 0,0339 | −0,000439 / −0,000151 / −0,000463 / −0,000976 / −0,000212 / −0,000081 |
| `dynamic_gate − base384` | propre externe (critère) | −0,000083 | 0,000115 | 2/3 | −0,72 | 0,5443 | −0,000221 / −0,000175 / +0,000146 |
| | propre large | −0,000213 | 0,000412 | 2/3 | −0,52 | 0,6568 | |
| | ancien externe v6 | −0,000128 | 0,000154 | 2/3 | −0,83 | 0,4924 | |
| | ancien large v3 | −0,000026 | 0,000172 | 1/3 | −0,15 | 0,8945 | |
| | val_sub256 | −0,000404 | 0,000178 | 3/3 | −2,27 | 0,1511 | |
| `silu − base384` | propre externe (critère) | +0,002184 | 0,000220 | 0/3 | +9,94 | 0,0100 | +0,001813 / +0,002574 / +0,002164 |
| | propre large | +0,002259 | 0,000455 | 0/3 | +4,97 | 0,0382 | |
| | ancien externe v6 | +0,002204 | 0,000111 | 0/3 | +19,89 | 0,0025 | |
| | ancien large v3 | +0,002260 | 0,000160 | 0/3 | +14,10 | 0,0050 | |
| | val_sub256 | +0,002242 | 0,000066 | 0/3 | +34,06 | 0,0009 | |

### Contrôles d'exécution

- **Boucle** : 24 runs séquentiels (un seul processus). `run_all.sh` : 15 runs du 21/12 15:57:14
  à 16:36:35 ; `run_extra.sh` : 9 runs de 16:38:34 à 17:01:59. Durée par run : 133–182 s
  (dont 110–147 s d'entraînement et 17–26 s d'évaluation), donc ≤ 5 min.
- **Causalité** : `python src/test_causalite.py` → les 5 variantes (`base384`, `dynamic_gate`,
  `postnorm`, `silu`, `dual`) sont strictement causales (logits avant la position modifiée
  inchangés à 1e-6, logits de la position modifiée changent). Test exécuté avant les runs,
  code non modifié ensuite.
- **Tests existants** : `python -m pytest -q tests/test_model.py tests/test_induction.py
  tests/test_e21.py` dans `socle/agents/socle-e1` → 23 tests passés (inclut `test_causality`).
- **Repro** : voir `README.md`. `aggregate_sprint.py` régénère `mesures/resume_sprint.json`
  depuis les 24 JSON `mesures/arm_*_s*.json`.

## Limites

- **Protocole réduit** : 400 pas ponts seuls à partir des socles, sans les 600 pas conjoints
  de l'ordre B v7. Les bpc absolus sont plus élevés que v7/v7-propre (ex. `base384` 2,0495 sur
  le propre externe contre 2,0111 pour `d_mlp384` v7). Les écarts mesurés sont internes et
  appariés, pas transposables directement aux chiffres publiés v7.
- **Petites tailles d'effet** : ~0,00043 bpc (~0,02 % relatif), soit ~4 % du gain du pont MLP
  sur le socle (~0,011 bpc). Les SE sont petites mais n = 6 ; p non corrigées pour la
  multiplicité (si on applique Bonferroni sur 4 variantes, seuil 0,0125 : `dual` passe sur le
  critère à 0,0091, `postnorm` non à 0,0273).
- **Banc propre large petit** (4 207 jetons) : `postnorm` y est neutre ; `dual` y reste
  négatif 5/6 mais un point positif à la graine 4.
- **n = 3** pour `dynamic_gate` et `silu` ; un effet très petit (< ~0,0005 bpc) ne peut pas
  être exclu pour `dynamic_gate`, mais rien n'est significatif et `val_sub256` seul montre
  −0,0004 (p = 0,15) : pas de raison de le retenir.
- **`dual` ajoute 9 504 paramètres** (46 944 p de pont au lieu de 37 440) ; une partie du gain
  pourrait venir de la capacité supplémentaire (cf. largeur 512 en v7, gain du même ordre).
  Le petit pont 96 seul n'a pas été testé isolément dans ce sprint.
- Le gain de `dual`/`postnorm` n'a été testé ni après volet conjoint v7, ni après prolongation
  gelée 4 000, ni en combinaison l'un avec l'autre.
