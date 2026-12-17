# Rapport assemblage-v6 — 10 graines b vs d, ablations clé/mémoire, balayage MLP, prolongation des pas gelés

Branche `freebuff/assemblage-v6`, suite de `assemblage-v5` (`a0627c6`).
Tous les chiffres viennent des JSON commités dans `mesures/` et de `mesures/resume_v6.json`,
produits par les commandes de `launch.sh` / `run_pipeline_bg.sh` exécutées sur cette VM.

## Verdict

1. **(d) MLP dense seul bat (b) MLP seul de façon réelle sur 10 graines** : écart apparié
   `d − b = −0,001254 bpc` sur le test élargi (24 827 tokens), écart-type 0,000716,
   erreur-type **0,000239**, **9/10** graines gagnantes, t = −5,26, **p = 0,0005**.
   Le test externe indépendant confirme : **−0,001291 ± 0,000209 (SE), 10/10, p = 0,0002**.
   La valeur v5 (−0,001004 ± 0,000755, 4/5, p = 0,0566) était le **même effet** :
   le signe et l'ordre de grandeur sont retrouvés sur les 5 nouvelles graines
   (−0,001505 ± 0,000286 SE, 5/5, p = 0,0063) ; le ± de v5 était un écart-type, pas une
   erreur-type. **Ce n'était pas du bruit.**
2. **Le gain du MLP dense vient de la largeur, pas de la porte vectorielle.** À largeur 96,
   porte vectorielle (`w96`) = porte scalaire (`b`) : +0,000307, 2/3, p = 0,69 sur le test
   élargi. À porte vectorielle, la courbe est monotone : largeur 8 → +0,005643 vs d (0/3),
   96 → +0,001189 (0/3), 192 (d) → référence, 384 → −0,001465 (3/3). La clé de reconnaissance
   (`CE_key` incluse) **coûte** ≈ 0,0022 bpc (`d_nokey − d = −0,002241`, 3/3, p = 0,037) ;
   la mémoire seule est **neutre** (`d_nomem − d = +0,000144`, 1/3, p = 0,47). Retirer les deux
   (`d_mlp`, MLP dense seul) redonne le même gain (`−0,002219`, 3/3, p = 0,0086) : c'est la clé,
   pas la mémoire, qui pénalise ; et le meilleur bras observé est **MLP dense seul sans clé ni
   mémoire** (1,931341 sur test élargi, 1,899850 sur test externe, graines 0–2).
3. **Prolonger les pas gelés continue d'améliorer, mais de moins en moins vite ; pas de
   saturation atteinte à 2000 pas gelés.** Sur 3 graines (b et d), `val_full` baisse encore
   de −0,00104 à 1000 pas, −0,00343 à 2000 pas vs 800 (b) ; d baisse de −0,00147 à 1000 et
   −0,00466 à 2000. Le test élargi final suit : b −0,003518, d −0,005615 vs 800. L'avantage de d
   sur b augmente même avec la prolongation : −0,00088 (5 graines, v5) → −0,002980 (3 graines,
   à 2000 pas gelés ; test externe −0,002752 ; val_full −0,002522).

## Protocole et garde-fous

- **Ordre B** : conjoint 600 pas (batchs 3601..4200, lr socle 1,5e-3, ponts 3e-3) puis ponts
  seuls 800 pas (batchs 2801..3600, socle figé, lr ponts 3e-3). Contrôle `ctrl` = socle seul,
  600 pas, CE_LM, aucun pont. Bras v5/v6 : `b` = clé + mémoire + MLP 48→96→48 porte scalaire
  (9 457 p de ponts, 635 255 p totales) ; `d` = clé + mémoire + MLP dense 48→192→48 porte
  vectorielle 48 (18 816 p, 644 614 p totales).
- **10 graines** : 0–4 reprises de v5 (mêmes checkpoints `work/full/v5_*`, mêmes métriques
  commitées v5 ; test externe évalué sur ces checkpoints par `src/eval_ext_v5.py`) + 5 nouvelles
  graines 5–9 (socles `base_s5..9.pt` entraînés 2800 pas par `src/base_train.py`, puis bras
  ctrl/b/d v6 par `src/train_v6.py`). Évaluations finales seulement pour 5–9 (pas de courbe
  intermédiaire) ; les courbes sont couvertes par v5 (0–4) et la tâche 3.
- **Critère principal** : test élargi v3 = 275 phrases, 24 827 tokens. Secondaires : `val_full`
  (val.txt entier), `val_sub256`, test40 (40 phrases, bruité), test externe v6.
- **Test externe v6** (`work/test_ext_v6.csv`, non commité ; reconstruit par
  `src/build_test_ext.py`, stats dans `mesures/test_ext_stats.json`) : **462 phrases,
  40 620 tokens, 115 610 caractères**, sha256 du CSV
  `1ee1481996335e327ba8a84088218603fc75c02f763a1427f05c20d96c6fe4c8`.
  Sélection déterministe dans `val.txt` (jamais utilisé à l'entraînement : les batchs tirent
  uniquement dans `data.train_ids`) : lignes de longueur ≥ 20 aux indices `i % 20 ∈ {13, 17}`
  (le test élargi v3 utilise `i % 20 == 7`), puis exclusion de 24 lignes présentes dans
  `train.txt` (sous-chaîne), 0 ligne déjà dans test_large_v3/e10, 64 lignes recoupant les
  fenêtres `val_sub256` ; 550 candidates → 462 retenues, lignes uniques. Il reste **inclus
  dans `val_full`** (val.txt entier) : c'est signalé, mais il ne recoupe ni `train.txt`, ni
  test_large_v3, ni `val_sub256`, ni e10.
- **Aucune fuite train→test** : test élargi et test externe sont dans `val.txt`/assets v3,
  jamais dans les batchs d'entraînement ; les vérifications `zero_line_in_train_txt`,
  `zero_line_in_test_large_or_e10`, `zero_overlap_val_sub256_windows`, `unique_lines` sont
  toutes vraies dans `mesures/test_ext_stats.json`.
- **Garde mémoire 5,80 Gio** (`MEM_LIMIT_GIB = 5.80` dans `src/common.py`, `MemoryGuard`) :
  aucun déclenchement dans les logs ; pic RSS observé **1,235 Gio** (`arm_b_s5.json`), ≥ 4,5 Gio
  de marge. 5–6 processus parallèles, 1 thread chacun.
- Aucun poids, aucun corpus brut commité (`work/` ignoré ; CSV de phrases repris de v3 ignorés,
  `.gitignore`).

## Tâche 1 — (b) contre (d) sur 10 graines

Moyennes ± écart-type (10 graines) sur le test élargi (bpc, plus bas = mieux) :

| bras | test élargi | test externe | val_full | val_sub256 | test40 | params |
|---|---|---|---|---|---|---|
| ctrl | 1,941562 ± 0,005720 | 1,908883 ± 0,005839 | 1,922868 ± 0,005164 | 1,895035 ± 0,006408 | 2,149885 ± 0,020709 | 605 538 |
| b | 1,935461 ± 0,005171 | 1,902883 ± 0,005094 | 1,916207 ± 0,004849 | 1,888556 ± 0,006339 | 2,142243 ± 0,017855 | 635 255 |
| d | 1,934207 ± 0,005070 | 1,901593 ± 0,005011 | 1,914867 ± 0,004977 | 1,887142 ± 0,006511 | 2,140198 ± 0,018299 | 644 614 |

Écarts appariés (X − Y ; SE = écart-type apparié ddof=1 / √n ; p bilatéral Student df=n−1) :

| comparaison | métrique | moyenne | écart-type | SE | graines gagnantes | t | p |
|---|---|---|---|---|---|---|---|
| b − ctrl | test élargi | −0,006101 | 0,001404 | 0,000468 | 10/10 | −13,03 | < 0,0001 |
| d − ctrl | test élargi | −0,007355 | 0,001522 | 0,000507 | 10/10 | −14,49 | < 0,0001 |
| **d − b** | **test élargi** | **−0,001254** | **0,000716** | **0,000239** | **9/10** | **−5,26** | **0,0005** |
| d − b | test externe | −0,001291 | 0,000626 | 0,000209 | 10/10 | −6,19 | 0,0002 |
| d − b | val_full | −0,001340 | 0,000484 | 0,000161 | 10/10 | −8,30 | < 0,0001 |
| d − b | val_sub256 | −0,001414 | 0,000544 | 0,000181 | 10/10 | −7,79 | < 0,0001 |
| d − b | test40 | −0,002045 | 0,003430 | 0,001143 | 6/10 | −1,79 | 0,1074 |

Décomposition par moitié de graines (test élargi) :

| graines | moyenne d − b | SE | gagnantes | t | p |
|---|---|---|---|---|---|
| 0–4 (v5) | −0,001004 | 0,000378 | 4/5 | −2,66 | 0,0566 |
| 5–9 (nouvelles) | −0,001505 | 0,000286 | 5/5 | −5,26 | 0,0063 |

Écart d − b par graine (test élargi, négatif = d meilleur) :
0 : −0,001426 · 1 : −0,001531 · 2 : +0,000310 · 3 : −0,001736 · 4 : −0,000635 ·
5 : −0,002172 · 6 : −0,000618 · 7 : −0,001930 · 8 : −0,001721 · 9 : −0,001082.
Seule la graine 2 (v5) est positive ; sur le test externe, les 10 graines sont négatives
(de −0,000117 à −0,002317).

Test viable aussi : `b − ctrl` sur test externe −0,006000 (SE 0,000409, 10/10, p < 0,0001) ;
`d − ctrl` −0,007290 (SE 0,000454, 10/10, p < 0,0001). Le test40 (40 phrases) reste bruité
(6/10, p = 0,11) ; ce n'est pas le critère principal.

**Lecture** : l'écart d − b est réel, reproductible sur 5 graines neuves et sur un test externe
indépendant. Ampleur modeste (~0,00125 bpc, ≈ 0,065 % relatif) mais cohérente. Le contrôle
socle seul confirme que les deux ponts apportent un gain net (≈ 0,006–0,007 bpc).

## Tâche 2 — Isoler clé, mémoire et taille du MLP (graines 0–2, ordre B complet)

Références v5 graines 0–2 : ctrl test élargi 1,940678 / ext 1,908608 / val 1,921748 ;
b 1,934442 / 1,902541 / 1,915441 ; d 1,933559 / 1,901671 / 1,914156.

### Ablations (moyenne 3 graines ; écart vs d apparié)

| bras | ce qui est retiré | test élargi | test externe | val_full | params | Δ vs d (test élargi) | Δ vs d (test externe) |
|---|---|---|---|---|---|---|---|
| d | — (référence) | 1,933559 | 1,901671 | 1,914156 | 644 614 | — | — |
| d_nokey | clé (et CE_key) ; mémoire + MLP dense gardés | 1,931318 | 1,899579 | 1,912038 | 627 428 | **−0,002241** (SE 0,000441 ; 3/3 ; p = 0,0366) | −0,002092 (SE 0,000601 ; 3/3 ; p = 0,0734) |
| d_nomem | mémoire ; clé + MLP dense gardés | 1,933704 | 1,901672 | 1,914204 | 641 540 | +0,000144 (SE 0,000164 ; 1/3 ; p = 0,4725) | +0,000001 (SE 0,000235 ; 1/3 ; p = 0,9982) |
| d_mlp | clé et mémoire ; MLP dense 192 seul | 1,931341 | 1,899850 | 1,912255 | 624 354 | **−0,002219** (SE 0,000206 ; 3/3 ; p = 0,0086) | −0,001822 (SE 0,000182 ; 3/3 ; p = 0,0098) |

- Retirer la **mémoire** ne change rien (test élargi, externe et val_full : tous ≈ 0, p ≥ 0,47).
- Retirer la **clé** améliore de ≈ 0,0022 bpc (val_full −0,002118, SE 0,000290, 3/3, p = 0,0182).
- Retirer **les deux** donne exactement le même gain que retirer la clé seule : la mémoire
  n'ajoute rien, la pénalité vient de la clé / de sa perte `CE_key` (l'ablation retire le
  module clé **et** le terme CE_key : on ne sépare pas ici l'effet du module de celui de la
  perte auxiliaire).
- Le meilleur bras de la tâche 2 est donc `d_mlp` : MLP dense 192 seul, sans clé ni mémoire.

### Balayage de la taille du MLP dense (porte vectorielle ; 3 graines 0–2)

| bras | largeur cachée | params totales | test élargi | test externe | val_full | Δ vs d test élargi | Δ vs d test externe |
|---|---|---|---|---|---|---|---|
| w8 | 8 | 626 766 | 1,939202 | 1,907384 | 1,920219 | +0,005643 (SE 0,000908 ; 0/3 ; p = 0,0249) | +0,005713 (SE 0,000241 ; 0/3 ; p = 0,0018) |
| w96 | 96 | 635 302 | 1,934748 | 1,903134 | 1,915744 | +0,001189 (SE 0,000220 ; 0/3 ; p = 0,0326) | +0,001462 (SE 0,000251 ; 0/3 ; p = 0,0283) |
| d | 192 | 644 614 | 1,933559 | 1,901671 | 1,914156 | référence | référence |
| w384 | 384 | 663 238 | 1,932094 | 1,900027 | 1,912691 | **−0,001465** (SE 0,000423 ; 3/3 ; p = 0,0742) | **−0,001644** (SE 0,000287 ; 3/3 ; p = 0,0290) |

- **Largeur** : effet monotone et important. 8 unités est très mauvais (+0,0056 vs d) ; 96 est
  mauvais (+0,0012) ; 192 (d) est meilleur ; 384 est encore meilleur (−0,0015 vs d, 3/3,
  −0,002347 vs b sur test élargi, SE 0,000251 ; ext −0,002514, SE 0,000342). À 384, on gagne
  plus que ce que d gagnait sur b : le gain du MLP dense est largement un gain de **capacité**.
- **Type de porte** : à largeur 96, `w96` (porte vectorielle) vs `b` (porte scalaire) donne
  +0,000307 (SE 0,000671 ; 2/3 ; p = 0,6926) sur test élargi, +0,000593 (SE 0,000455 ; 1/3 ;
  p = 0,3223) sur test externe, +0,000303 (p = 0,4560) sur val_full : **aucun effet détectable
  de la porte vectorielle** à largeur égale. Le passage de b à d combinait largeur 96→192 et
  porte scalaire→vectorielle ; le balayage montre que c'est la largeur qui compte.
- Le MLP dense 192 sans clé (`d_mlp`) reste au-dessus de `w384` avec clé (1,931341 vs 1,932094
  sur test élargi, graines 0–2) : les deux effets (largeur et retrait de la clé) s'additionnent
  probablement ; c'est à tester.

## Tâche 3 — Prolongation des pas gelés (b et d, graines 0–2, +1200 pas)

Reprise des checkpoints v5 (fin des 800 pas gelés), socle figé, ponts seuls, lr 3e-3, AdamW
wd 0,01, CE_LM + CE_key, batchs frais 8001..9200 (jamais utilisés : base 1..2800, gelé v5
2801..3600, conjoint 3601..4200). `val_full` à +200 (+1000), +400 (+1200), +800 (+1600),
+1200 (+2000), puis évaluations finales complètes.

Courbe `val_full` (moyenne 3 graines, bpc) — les points 100..800 sont la courbe v5 (mêmes
checkpoints, moyenne 3 graines 0–2) :

| pas gelés | 100 | 200 | 400 | 600 | 700 | 800 | 1000 | 1200 | 1600 | 2000 |
|---|---|---|---|---|---|---|---|---|---|---|
| b | 1,922060 | 1,920275 | 1,917681 | 1,916737 | 1,915656 | 1,915441 | 1,914399 | 1,913738 | 1,912594 | 1,912014 |
| d | 1,921626 | 1,919734 | 1,916988 | 1,915469 | 1,914454 | 1,914156 | 1,912684 | 1,911878 | 1,910608 | 1,909492 |

Écart au pas 800 (moyenne 3 graines) :

| pas gelés | 1000 | 1200 | 1600 | 2000 |
|---|---|---|---|---|
| b | −0,001042 (σ 0,000136) | −0,001704 (σ 0,000073) | −0,002847 (σ 0,000195) | −0,003427 (σ 0,000413) |
| d | −0,001473 (σ 0,000348) | −0,002279 (σ 0,000134) | −0,003548 (σ 0,000088) | −0,004664 (σ 0,000527) |

Évaluations finales à 2000 pas gelés (moyenne ± σ sur 3 graines) :

| bras | test élargi | test externe | val_full | final 2000 − final 800 (test élargi) |
|---|---|---|---|---|
| b | 1,930923 ± 0,005275 | 1,899544 ± 0,003020 | 1,912014 ± 0,003109 | −0,003518 ± 0,000463 |
| d | 1,927944 ± 0,005245 | 1,896792 ± 0,002961 | 1,909492 ± 0,002828 | −0,005615 ± 0,000533 |

- La courbe continue de descendre aux deux bras jusqu'à 2000 pas ; la pente diminue
  (b, /200 pas : −0,00104 de 800→1000, −0,00066 de 1000→1200, −0,00057 de 1200→1600,
  −0,00029 de 1600→2000) : rendements décroissants nets, mais **pas de plateau franc** au
  pas 2000. On ne peut pas conclure que ça sature ; il faudrait prolonger encore pour trouver
  le coude.
- L'écart d − b à 2000 : test élargi −0,002980 (SE 0,000026 ; 3/3 ; p = 0,0001) ; test externe
  −0,002752 (SE 0,000248 ; 3/3 ; p = 0,0080) ; val_full −0,002522 (SE 0,000215 ; 3/3 ;
  p = 0,0072) ; test40 −0,005454 (SE 0,002618 ; 3/3 ; p = 0,1726). La prolongation amplifie
  l'avantage de d (v5 : −0,000882 sur test élargi, graines 0–2). Le SE très faible du test
  élargi à 2000 (0,000026) vient de la faible variance des deltas entre les 3 graines
  (t = −115) : à interpréter avec prudence vu n = 3, mais l'effet est confirmé par le test
  externe et val_full.

## Limites

- Tâches 2 et 3 sur **3 graines** seulement (0–2) : les p-valeurs sont descriptives, à
  interpréter avec la taille d'effet et la cohérence entre métriques (test élargi, test
  externe, val_full). Les références b/d/ctrl de la tâche 2 sont celles de v5 (mêmes
  checkpoints).
- L'ablation `d_nokey` retire la clé **et** le terme `CE_key` : impossible de dire si le coût
  vient du module ou de la perte auxiliaire sans une variante « clé sans CE_key » (ou CE_key
  pondérée).
- Le balayage n'a pas testé de porte scalaire à 192/384 ni de MLP dense large sans clé
  (combinaison `d_mlp` + largeur 384 non entraînée) : le meilleur candidat resterait à
  évaluer sur 5–10 graines.
- Le test externe recoupe `val_full` (val.txt entier), signalé ; il ne recoupe jamais
  `train.txt`, test_large_v3, val_sub256 ni e10, mais ce n'est pas un corpus d'une autre
  source.
- La prolongation s'arrête à +1200 pas (2000 au total) : la saturation n'est pas atteinte.
- Les nouveaux bras 5–9 n'ont pas de courbe intermédiaire (évaluations finales seulement).
- Le test40 (40 phrases) et e10 restent bruités et ne servent pas de critère de verdict.

## Repro

```bash
# depuis agents/assemblage-v6, venv avec torch/numpy/psutil/tokenizers
bash launch.sh                 # pipeline complet (socles 5..9, v6, tâches 2-3, agrégat)
# ou, étape par étape, voir run_pipeline_bg.sh ; agrégat seul :
python src/aggregate_v6.py     # écrit mesures/resume_v6.json
python src/build_test_ext.py   # reconstruit work/test_ext_v6.csv (sha256 ci-dessus)
```

Fichiers : `mesures/resume_v6.json` (agrégat complet, deltas appariés, courbes, notes) ;
`mesures/arm_*_s*.json` (33 runs : b/d/ctrl 5–9, ablations et balayage 0–2) ;
`mesures/ext_*_s*.json` (6 runs de prolongation) ; `mesures/testext_v5_*_s*.json` (15
évaluations du test externe sur les checkpoints v5) ; `mesures/test_ext_stats.json`.
