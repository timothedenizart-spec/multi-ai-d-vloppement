# Rapport etape10-exec — Palier 10.1 (1 par 1) : socle, tokenisation r1, pont MLP dense 384

Branche `freebuff/etape10-exec`, créée depuis `freebuff/assemblage-v6`.
Tous les chiffres de ce rapport viennent des JSON commités dans `mesures/`
(`preparation.json`, `r1_tokenisation.json`, `socle_s{0,1,2}.json`,
`control_s{0,1,2}.json`, `bridge384_s{0,1,2}.json`, `palier101_resume.json`),
produits par `src/palier101.py` sur ce PC (Windows, Python 3.12.10,
torch 2.15.0+cpu, 1 thread par processus, 3 graines 0–2).

## Verdict

**Réussi pour le palier 10.1 (1 par 1), sur 3 graines, avec les limites listées plus bas.**

- **Socle** entraîné 2 800 pas sur 3 graines, 605 538 p, recette du code socle-e1 / v6.
- **Tokenisation r1** : BPE 1024 appris sur 3 M de caractères puis encodage ;
  le mode **direct** (un processus, sans paquets) et le mode **par étapes**
  (12 étapes, un worker par étape, concaténation memmap) donnent des fichiers
  **identiques bit à bit** (SHA-256 égaux pour `bpe.json`, `train_ids.npy`,
  `valid_ids.npy` ; `identical_bit_for_bit: true`). Aucun compromis mesuré.
- **Pont MLP dense 384 sans clé ni mémoire** (`d_mlp384`, 37 440 p de pont,
  642 978 p au total), ordre B : conjoint 600 pas, puis ponts seuls 800 pas et
  prolongation jusqu'à 2 000 pas. Contre le **contrôle socle seul** (600 pas
  conjoints, sans pont), sur 3 graines appariées :
  - à **800 pas gelés** : test élargi **−0,010792 bpc** (SE 0,001354 ; 3/3 ; p = 0,0154),
    test externe −0,010215 (SE 0,000665 ; 3/3 ; p = 0,0042) ;
  - à **2 000 pas gelés** : test élargi **−0,017359 bpc** (SE 0,001537 ; 3/3 ; p = 0,0078),
    test externe **−0,015939** (SE 0,000555 ; 3/3 ; p = 0,0012),
    `val_full` −0,016633 (SE 0,000747 ; 3/3 ; p = 0,0020),
    test40 −0,025810 (SE 0,002233 ; 3/3 ; p = 0,0074).
  - Le seuil du PLAN (≥ 2 erreurs-types appariées sur le test élargi, 3 graines minimum)
    est dépassé aux deux points (|t| = 7,97 puis 11,29).
- **Sélection** : ce pont n'a pas de routeur ; la métrique mesurée est un **proxy**
  (prédiction du décile de fréquence du jeton suivant, argmax), pas une sélection
  apprise. Il progresse de +0,65 point contre le contrôle à 2 000 pas (p = 0,0206),
  sous le seuil de +5 points du PLAN, qui vise un palier ajoutant routage ou sélection.

## Protocole et garde-fous

### Données

- Corpus : `work/train.txt` 13 251 160 car. / 4 603 786 jetons ; `work/val.txt`
  1 474 533 car. / 527 089 jetons (tokenizer `e10_bpe1024_oov`).
- Test élargi v3 : 275 phrases, 24 827 jetons. Test40 : 40 phrases, 550 jetons.
- Test externe v6 : 462 phrases, 40 620 jetons, 115 610 car., SHA-256
  `1ee1481996335e327ba8a84088218603fc75c02f763a1427f05c20d96c6fe4c8`, identique à la
  référence v6. Étiquettes de décile identiques à `task_labels_v3.json`.
  Tous les contrôles de `preparation.json` sont vrais. Le test externe recoupe
  `val_full` (déjà signalé en v6), jamais `train.txt`, test élargi ni test40.
- Aucun poids, corpus brut, CSV de test ni `__pycache__` commité (`work/`, `*.pt`,
  `*.npy`, CSV ignorés par `.gitignore`).

### Recettes

- **Socle** : BPE 1024, dim 48, seq 128, 12 couches, 605 538 p, 2 800 pas,
  lot 8, lr 3e-3, AdamW wd 0,01, clip 1,0, CE_LM. *Écart documenté* : le PLAN
  écrivait « lot 64, lr 2e-3 », mais le code et le run publié socle-e1
  (`e17_next2800_d48_s0`) utilisent lot 8 et lr 3e-3 ; on a suivi le code pour
  rester comparable à v6.
- **Pont** : `d_mlp384` = MLP résiduel dense 48→384→48, LayerNorm, GELU, porte
  vectorielle 48 initialisée à 0,1, **sans clé ni mémoire** ; 37 440 p, total
  642 978 p. Ordre B : conjoint 600 pas (batchs 3601..4200, lr socle 1,5e-3,
  lr pont 3e-3), puis socle gelé, pont seul 800 pas (batchs 2801..3600, lr 3e-3),
  puis prolongation 1 200 pas (batchs 8001..9200 ; total gelé 2 000 pas).
  AdamW wd 0,01, clip 1,0, perte CE_LM seule.
- **Contrôle** : socle seul, 600 pas, batchs 3601..4200, lr 1,5e-3, CE_LM, sans pont.
- **Écart au PLAN** : la porte du pont est initialisée à 0,1 (comme en v6), pas à 0.
  Le delta initial aux logits n'est donc pas nul : 0,1193 / 0,1015 / 0,1382
  (graines 0/1/2) ; après le conjoint il vaut 0,0629 / 0,0408 / 0,0986.
  Le gain final du pont est donc mesuré par rapport à un contrôle sans pont,
  avec une porte non nulle dès le départ.
- **Tokenisation r1** : `ByteLevelBPETokenizer` (tokenizers 0.23.3), vocab 1024,
  `min_frequency` 2, appris sur 3 000 000 caractères de `train.txt`, encodage par
  tranches de 2 000 000 caractères. Mode direct dans le processus du palier ;
  mode par étapes avec workers séparés et concaténation memmap.
- **Reprise** : checkpoints tous les 200 pas pour socle, contrôle et pont. Le PC
  s'est mis en veille pendant les ponts ; la reprise s'est faite depuis
  `work/full/resume_bridge_s*.pt` (log `reprise phase 1 pas 201`), sans perte de pas.

## Tokenisation r1 — direct = par étapes

| mode | temps | pic RSS | jetons train | jetons val | paquets |
|---|---:|---:|---:|---:|---:|
| direct (1 processus, sans paquets) | 21,06 s (BPE 2,46 s + encodage 18,13 s) | 0,459 Gio | 4 861 671 | 542 122 | 7 tranches de 2 M car. |
| par étapes (12 étapes, workers séparés) | 87,59 s (somme des étapes 87,21 s) | 0,459 Gio | 4 861 671 | 542 122 | 7 tranches de 2 M car. |

Contrôles identiques : `bpe.json` SHA `c6964d2c…7746f6`, `train_ids.npy` SHA
`2448cd18…c2f1`, `valid_ids.npy` SHA `9176741e…86c8`, dtype et nombre de jetons
égaux ; `identical_bit_for_bit: true`. Le mode par étapes est ~4,2 fois plus lent
ici (processus relancés à chaque étape) pour un résultat strictement identique.

## Résultats (bpc, plus bas = mieux ; moyenne ± écart-type sur 3 graines)

| bras | val_full | test40 | test élargi (24 827 j.) | test externe (462 phr.) | sélection large | sélection ext. | params |
|---|---:|---:|---:|---:|---:|---:|---:|
| socle (2 800 pas) | 1,970377 ± 0,004284 | 2,185494 ± 0,011291 | 1,989645 ± 0,007465 | 1,959479 ± 0,004863 | 31,81 % | 31,36 % | 605 538 |
| contrôle (socle seul, 600 pas) | 1,921774 ± 0,005226 | 2,165541 ± 0,015151 | 1,940689 ± 0,008875 | 1,908649 ± 0,004928 | 33,01 % | 32,91 % | 605 538 |
| pont 800 pas gelés | 1,910766 ± 0,004421 | 2,147630 ± 0,012986 | 1,929897 ± 0,006658 | 1,898433 ± 0,004157 | 33,46 % | 33,28 % | 642 978 |
| pont 2 000 pas gelés | 1,905141 ± 0,003933 | 2,139731 ± 0,011287 | 1,923330 ± 0,006514 | 1,892710 ± 0,003985 | 33,66 % | 33,45 % | 642 978 |

Valeurs par graine du pont à 2 000 pas (test élargi / externe) :
s0 1,920848 / 1,889117 ; s1 1,930720 / 1,896996 ; s2 1,918421 / 1,892016.

### Écarts appariés contre le contrôle (pont − contrôle ; négatif = meilleur)

SE = écart-type apparié (ddof=1) / √n ; p bilatéral Student, df = 2.

| point | métrique | moyenne | SE | graines gagnantes | t | p |
|---|---|---:|---:|---:|---:|---:|
| 800 pas gelés | val_full | −0,011009 | 0,000590 | 3/3 | −18,67 | 0,0029 |
| 800 pas gelés | test40 | −0,017911 | 0,001593 | 3/3 | −11,25 | 0,0078 |
| 800 pas gelés | test élargi | −0,010792 | 0,001354 | 3/3 | −7,97 | 0,0154 |
| 800 pas gelés | test externe | −0,010215 | 0,000665 | 3/3 | −15,36 | 0,0042 |
| 800 pas gelés | sélection large | +0,004498 | 0,001897 | 3/3 | 2,37 | 0,1412 |
| 800 pas gelés | sélection ext. | +0,003701 | 0,000988 | 3/3 | 3,75 | 0,0645 |
| 2 000 pas gelés | val_full | −0,016633 | 0,000747 | 3/3 | −22,26 | 0,0020 |
| 2 000 pas gelés | test40 | −0,025810 | 0,002233 | 3/3 | −11,56 | 0,0074 |
| 2 000 pas gelés | test élargi | −0,017359 | 0,001537 | 3/3 | −11,29 | 0,0078 |
| 2 000 pas gelés | test externe | −0,015939 | 0,000555 | 3/3 | −28,70 | 0,0012 |
| 2 000 pas gelés | sélection large | +0,006458 | 0,000942 | 3/3 | 6,85 | 0,0206 |
| 2 000 pas gelés | sélection ext. | +0,005457 | 0,000423 | 3/3 | 12,91 | 0,0060 |

Écarts par graine à 2 000 pas : test élargi −0,014943 / −0,020213 / −0,016920 ;
test externe −0,015245 / −0,017037 / −0,015534 ; val_full −0,016137 / −0,018102 /
−0,015660 ; test40 −0,027807 / −0,028271 / −0,021353.

### Prolongation de 800 à 2 000 pas gelés (pont 2 000 − pont 800)

| métrique | moyenne | SE | graines gagnantes | t | p |
|---|---:|---:|---:|---:|---:|
| val_full | −0,005624 | 0,000450 | 3/3 | −12,49 | 0,0064 |
| test40 | −0,007899 | 0,001251 | 3/3 | −6,32 | 0,0242 |
| test élargi | −0,006567 | 0,000252 | 3/3 | −26,07 | 0,0015 |
| test externe | −0,005723 | 0,000553 | 3/3 | −10,34 | 0,0092 |
| sélection large | +0,001960 | 0,000983 | 3/3 | 1,99 | 0,1842 |
| sélection ext. | +0,001756 | 0,000746 | 3/3 | 2,35 | 0,1429 |

La porte du MLP croît avec l'entraînement (moyenne |porte| par graine :
0,010–0,014 après le conjoint, 0,138–0,149 à 800 pas, 0,183–0,190 à 2 000 pas),
donc le pont reste actif et ne sature pas dans cette plage.

### Contexte v6 (chiffres publiés dans `assemblage-v6/RAPPORT.md`, non remesurés ici)

- Contrôle v6 (10 graines) : 1,941562 ± 0,005720 test élargi ; ici 1,940689 ± 0,008875
  (3 graines, autre échantillon) — même niveau.
- `d_mlp` v6 à largeur 192 (3 graines, 800 pas gelés) : 1,931341 test élargi,
  1,899850 test externe. Ici `d_mlp384` à 800 pas : 1,929897 / 1,898433 ;
  à 2 000 pas : 1,923330 / 1,892710. La comparaison est indicative (protocoles
  proches, pas identiques).

## Sélection : ce que la métrique mesure exactement

`d_mlp` n'a **aucun routeur** : la « sélection » demandée ne peut pas être une
sélection de spécialistes. La métrique mesurée (`selection_decile_*`) est la part
des jetons cibles pour lesquels le décile de fréquence prédit par l'argmax du
modèle (étiquette du jeton le plus probable) est égal au décile de fréquence du
jeton cible (découpage en 10 déciles de fréquence, `task_labels_v3.json`).
Baseline « majorité » (décile le plus fréquent de l'échantillon) : 11,32 % sur le
test élargi et 11,29 % sur le test externe. Les gains ci-dessus contre le contrôle
(+0,45 point à 800 pas, +0,65 point à 2 000 pas sur le test élargi) sont réels
mais **inférieurs au seuil de +5 points** du PLAN, qui s'applique à un palier
ajoutant routage ou sélection. À traiter comme un indicateur descriptif.

## Temps, mémoire, paramètres

| partie | temps par graine (mesuré) | pic RSS max | paramètres |
|---|---|---:|---:|
| préparation + tokenisation r1 directe | 21,06 s (r1) ; préparation séparée | 0,459 Gio | — |
| r1 par étapes | 87,59 s | 0,459 Gio | — |
| socle (3 graines en parallèle) | 3 184,9–3 195,9 s (total, moyenne 3 190,4 s ≈ 53 min) | 1,084 Gio | 605 538 |
| contrôle (3 graines en parallèle) | 969,4–983,3 s (moyenne 978,4 s ≈ 16,3 min) | 1,099 Gio | 605 538 |
| pont (3 graines en parallèle) | somme des étapes 2 294,8–2 311,4 s + 2 évaluations 337,1–352,3 s, soit ≈ 2 650 s ≈ 44 min par graine | 0,946 Gio | 642 978 |

- Le lot de ponts a été interrompu par la veille du PC puis repris depuis le pas
  200 des pas gelés : le processus repris a tourné 1 745,9–1 766,7 s par graine
  (lot de reprise : 1 779,3 s pour les 3 graines en parallèle). La somme des
  étapes ci-dessus inclut la partie faite avant la veille ; elle ne comprend que
  le temps d'entraînement, hors chargements.
- Garde mémoire 5,80 Gio : aucun déclenchement. Les pics RSS viennent des champs
  `totals.peak_rss_gib` des JSON de chaque run.

## Limites

- **3 graines seulement** (0–2) : les p-valeurs Student à df = 2 sont descriptives ;
  l'effet est cohérent sur les 4 métriques bpc et sur les 3 graines, mais il
  faudrait 5–10 graines pour un palier décisif.
- **Recette du socle** : lot 8 / lr 3e-3 (code et run publié) au lieu de lot 64 /
  lr 2e-3 (PLAN) ; non testé ici avec lot 64.
- **Porte initiale à 0,1** (recette v6) : le delta initial aux logits n'est pas
  nul, contrairement au garde-fou « portes à 0 » du PLAN.
- **Sélection** : proxy de prédiction de décile, sans routeur ; seuil +5 points
  non atteint ; les étiquettes de décile viennent de la fréquence des jetons.
- **Égalité direct / par étapes** : prouvée pour la tokenisation r1 (le seul
  traitement découpé en paquets dans ce palier). Le socle, le contrôle et le pont
  ont tourné en direct ; l'égalité bit à bit d'un entraînement mené par le moteur
  de paquets n'a pas été mesurée ici.
- **Test externe** inclus dans `val_full` (comme en v6) : `val_full` et test
  externe ne sont pas indépendants l'un de l'autre.
- Le pic RSS du pont (0,946 Gio) est celui du processus repris ; les pics plus
  élevés du socle et du contrôle incluent leurs évaluations complètes.

## Ce qui reste à faire pour le palier 2 par 2

1. Apparier **socle + r1** : définir la liaison apprise entre les deux parties
   (matrice dans l'état caché, portes à 0 vérifiées), parties gelées 400 pas puis
   tout dégelé 600 pas, rejeu de 20 % des données du palier 1, distillation du
   1-par-1 (T ≤ 1), lr différentielle (liaison 10×).
2. Trancher la question restée ouverte : le palier 2 par 2 utilise-t-il les
   jetons r1 (BPE réappris) comme entrée, ou r1 reste-t-il une brique de
   tokenisation évaluée séparément ? Si r1 doit alimenter le socle, il faut un
   socle réentraîné sur le vocabulaire r1 (les poids actuels sont liés au
   tokenizer `e10_bpe1024_oov`).
3. Ajouter les autres parties du 1 par 1 (r2, r4, règles, réseau 1x, mémoire,
   séquences longues, JEPA, liquid, distillation) avant de conclure le palier.
4. Passer à 5–10 graines pour les paires décisives et vérifier l'égalité direct /
   par étapes sur tout entraînement effectivement découpé en paquets.

## Repro

Depuis `agents/etape10-exec` (dépendances : torch, numpy, psutil, scipy,
`tokenizers==0.23.3`) ; remettre `work/train.txt`, `work/val.txt`, les poids de
base `work/base/base_s{0,1,2}.pt` et les CSV de test dans `work/` avant :

```bash
python -u src/palier101.py --mode prepare
python -u src/palier101.py --mode r1
python -u src/run_palier101.py --phases socle   --seeds 0,1,2 --max-procs 3
python -u src/run_palier101.py --phases control,bridge --seeds 0,1,2 --max-procs 6
python -u src/palier101.py --mode aggregate
```

Sous Windows, `src/launch_detached.ps1` lance ces commandes en arrière-plan
(redirection des logs dans `work/logs/`) ; les checkpoints de reprise sont dans
`work/full/` et `work/base/`.
