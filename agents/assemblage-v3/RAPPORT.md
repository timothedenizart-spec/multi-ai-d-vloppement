# P.U.L.S.E. assemblage-v3 — rapport de mesures

Date : 15 décembre 2026. Branche : `freebuff/assemblage-v3`. Dossier : `agents/assemblage-v3/`.
Tous les chiffres sortent de commandes exécutées sur le vrai système (socle réel `socle-e1`, 5 graines 0–4,
2 ordres entraînés, 7 ablations × 5 graines × 2 ordres, contrôle socle seul). Mesures : `mesures/`.

## 1. Verdict honnête : PARTIEL

| Point demandé | Résultat mesuré |
|---|---|
| 1. CE auxiliaire poids ≥ 1, cible directe (pas `y%10`) | **Fait.** Poids 1,0 sur les logits de tâche du pont clé ET les logits de tâche agrégés du routeur. Cible = décile de fréquence du jeton cible (`assets/task_labels_v3.json`). Sélection : 11,59 % → **25,23 %** (référence v2 : 18,02 % ; hasard/majorité 11,27 %). |
| 2. Top-8 différentiable | **Fait.** Le top-8 dur est remplacé par une attention softmax sur les 50 voisins (température apprise). Gradient `spec_core` ×3,8, clé ×22 à 35× ; couverture du gain compact **77,3 %** des éléments (0,47 % en v2) ; norme par paramètre du gain 6 488× → **1 287×** moins irriguée que le socle. **En norme totale**, le ratio reste ~1,7e4× (la table compacte a 410× moins de paramètres) : l'objectif « plus 4 200× » n'est pas atteint au sens de la norme totale. |
| 3. lr séparés + deux ordres | **Fait.** Socle 1,5e-3, ponts 3e-3. L'ordre **B (conjoint 600 puis ponts seuls 800)** gagne sur A dans tous les bpc mesurés : −0,70 pt val_full, −1,50 pt test40, −0,61 pt test_large, sur les 5 graines. |
| 4. Alléger/supprimer le spécialiste coûteux | **Fait.** Spécialiste : 1 439 078 → **8 978 paramètres** (−99,4 %), banque dense 2,9 Go supprimée ; total modèle 2 074 333 → **644 233 paramètres** (−69,0 %) ; RSS max 3,67 → **1,10 Gio**. Bpc identique avec ou sans spécialistes (Δ ≈ 0,00 pt) : la version la moins chère pour le même bpc est **sans spécialiste** (635 255 paramètres) ; la version légère est gardée pour rendre le routage/sélection mesurable. |
| 5. 5 graines + test élargi + val_full/100 pas | **Fait.** 5 graines, test élargi 275 phrases / 24 827 tokens (vs 40 phrases / 550 tokens), `val_full` toutes les 100 pas (courbes dans `mesures/v3_seed*.json`). Écart-type apparié test40 2,78 pt → test élargi **0,26 pt**. |
| 6. Contrôle socle seul, mêmes pas/batches/lr | **Fait.** 600 pas, batches 3601–4200, lr 1,5e-3, 5 graines. **B_frozen** le bat de −0,90 pt test40 (5/5 graines), −0,28 pt val_full (5/5), −0,24 pt val_sub (5/5), mais seulement −0,17 pt sur le test élargi (3/5 graines, non significatif). **A_joint** est **moins bon** que le contrôle (+0,60 pt test40, +0,42 pt val_full). |
| « Amélioration massive » ? | **Non.** Le routage supervisé et l'ordre B donnent un gain net réel contre la v2 (test40 −1,39 pt, val −0,17 pt, sélection +7,2 pts), mais au-delà du contrôle le gain bpc reste modeste (−0,17 à −0,90 pt selon le test). 95 % du gain contre le base reste dû aux 600 pas supplémentaires du socle. |

La cause du plafond de sélection était bien la supervision trop faible et le routage dur : avec une cible directe
et un poids 1,0, la sélection passe de 11,6 % à 25,2 %. Mais cette sélection accrue ne se traduit toujours pas
en bpc par les spécialistes : c'est le pont **MLP** qui porte le gain bpc de l'ordre B.

## 2. Ce qui change par rapport à v2

- **Cible de tâche** : le corpus ne contient pas de label de tâche externe (phrases françaises). Pour ne pas utiliser `y%10`, la cible est la **classe de fréquence du jeton cible** : 10 déciles de masse égale calculés sur `train_ids` (2 à 472 tokens par classe, masses val 8,1–11,3 % ; classe majoritaire = 11,27 % des occurrences val). Définition, masses et exemples : `assets/task_labels_v3.json`, générée par `src/prepare_v3.py` (écrite aussi dans `work/task_labels.npy`).
- **Supervision directe** : perte = `CE_LM + 1,0 × CE(key_task_logits, tâche cible) + 1,0 × CE(route_task_logits, tâche cible)`. `key_task_logits` = log-probabilités de tâche du pont clé ; `route_task_logits[t]` = `logsumexp` des scores des candidats de tâche `t` sur les 50 voisins. Aucun ajout aux logits du modèle.
- **Routage doux** : plus de `torch.topk` dur ; `weights = softmax(score / température)` sur les 50 voisins, exécution pondérée des 50 (8 liens chacun). Le gradient atteint les 50 candidats, `q`, les échelles, `out_mix` et le gain.
- **Spécialiste allégé** : suppression de `neuron_gain` (1 433 600 paramètres) et de la banque dense 512-d (2,936 Go, 8 premiers coefficients seulement utilisés et statiques) ; remplacés par `gain_table` (350 couches × 10 tâches = 3 500 paramètres) et les liens creux statiques existants. Spécialiste = 8 978 paramètres. Porte du spécialiste initialisée à **0,1** (non nulle) pour irriguer le gain dès le pas 1 ; écart initial aux logits du socle = 0,112 (max), mesuré.
- **lr séparés** : en phase conjointe, AdamW avec deux groupes : socle `lr=1.5e-3` (605 538 paramètres), ponts `lr=3e-3` (38 695 paramètres). En phase ponts seuls : `lr=3e-3`, socle figé.
- **Ordres** : A = ponts seuls 800 pas (batches 2801–3600) puis conjoint 600 pas (3601–4200) ; B = conjoint 600 pas (3601–4200) puis ponts seuls 800 pas (2801–3600). Mêmes batches, mêmes lr, même perte ; seul l'ordre change. 5 graines (0–2 : checkpoints de base v2 réutilisés à l'identique ; 3–4 : entraînées 2800 pas, graines 3 = 1,974767 val / 2,181590 test40, graine 4 = 1,970087 / 2,202235).
- **Test élargi** : `assets/test_large_v3.csv` = 1 ligne non vide sur 20 de `val.txt` (275 phrases, 24 827 tokens, 69 981 caractères cibles), jamais utilisée pour l'entraînement. Le test E10 de 40 phrases / 550 tokens / 1 620 caractères reste la comparaison directe avec v2.
- **Ordre exact des additions** (pas de moteur d'étapes ; aussi dans `order_of_additions` de chaque `mesures/v3_seed*.json` et dans `src/v3_model.py`) :
  1. `h = emb(x) ; h = h + base.memory(h)`
  2. `h += key_bridge(h)` (260 clés, résidu à porte, `task_probs`, `key_task_logits`)
  3. `h += memory_bridge(h)` (Titans momentum, porte)
  4. `h += specialist_bridge(h, task_probs)` (routeur 50 voisins, attention douce 50, liens creux, `out_mix`, gain 350×10, porte init 0,1)
  5. `h += bridge_mlp(h)` (LayerNorm → 48→96→48 GELU, porte)
  6. `CTM → refine → branches → adapter → norm → head` ; aucune correction de logits.
- **Contrôle** : `src/control_v3.py`, socle seul, 600 pas, batches 3601–4200, AdamW lr 1,5e-3, wd 0,01, clip 1,0, sans pont ni perte auxiliaire, 5 graines.
- **Garde mémoire** 5,80 Gio active partout : pic observé **1,103 Gio** par processus en entraînement (5 processus en parallèle), 0,864 Gio en contrôle, 1,055 Gio en ablation ; aucun dépassement. Suppression de la banque dense = −2,9 Go.

## 3. Tableau principal vs chiffres v2

Convention : 1 point = 0,01 bpc ; `±` = écart-type entre graines ; sélection = exactitude de la tâche du neurone choisi
(v2 : cible `y%10` ; v3 : décile de fréquence cible ; hasard ~10 %, majorité val v3 = 11,27 %).

| Système | Graines | val_full | test40 E10 | test élargi | sélection |
|---|---:|---:|---:|---:|---:|
| **v2 base** (socle 2800) | 3 | 1,970424 ± 0,003540 | 2,185345 ± 0,009363 | n/a | 11,27 % ± 0,45 |
| **v2 gelé** (ponts 400, socle figé) | 3 | 1,956263 ± 0,003286 | 2,176206 ± 0,011052 | n/a | 17,43 % ± 0,59 |
| **v2 conjoint** (400 gelé + 600 conjoint) | 3 | 1,922473 ± 0,002990 | 2,156034 ± 0,004452 | n/a | 18,02 % ± 0,28 |
| v3 base (socle 2800, 5 graines) | 5 | 1,971225 ± 0,003267 | 2,187972 ± 0,010275 | 1,990025 ± 0,005125 | 11,59 % ± 0,44 |
| v3 A_frozen (ponts seuls 800) | 5 | 1,953088 ± 0,003342 | 2,171137 ± 0,010191 | 1,971881 ± 0,004375 | 23,22 % ± 0,41 |
| v3 A_joint (puis conjoint 600) | 5 | 1,927823 ± 0,006253 | 2,157169 ± 0,024041 | 1,946187 ± 0,007461 | 26,12 % ± 0,41 |
| v3 B_joint (conjoint 600 d'abord) | 5 | 1,930306 ± 0,005702 | 2,155126 ± 0,023680 | 1,949166 ± 0,006820 | 25,05 % ± 0,31 |
| **v3 B_frozen (puis ponts seuls 800)** | 5 | **1,920780 ± 0,005072** | **2,142146 ± 0,019962** | **1,940086 ± 0,005696** | **25,23 % ± 0,38** |
| v3 contrôle (socle seul 600 pas) | 5 | 1,923583 ± 0,005966 | 2,151193 ± 0,024753 | 1,941773 ± 0,006928 | n/a |
| v3 B_frozen sans spécialistes (variante la moins chère, 635 255 params) | 5 | — | 2,142122 ± 0,019970 | 1,940093 ± 0,005700 | n/a |

Deltas appariés par graine (moyenne ± écart-type des 5 deltas ; pour v2 : 3 graines) :

| Comparaison | Δ val_full | Δ test40 | Δ test élargi | Δ sélection |
|---|---:|---:|---:|---:|
| v3 A_frozen − base | −1,81 pt | −1,68 pt | −1,81 pt | +11,63 pt |
| v3 A_joint − base | −4,34 pt | −3,08 pt | −4,38 pt | +14,53 pt |
| v3 B_joint − base | −4,09 pt | −3,29 pt | −4,09 pt | +13,46 pt |
| **v3 B_frozen − base** | **−5,04 ± 0,30 pt** | **−4,58 ± 2,78 pt** | **−4,99 ± 0,26 pt** | **+13,64 pt** |
| v3 contrôle − base | −4,76 pt | −3,68 pt | −4,82 pt | n/a |
| **B_frozen − contrôle** | **−0,28 ± 0,11 pt** (5/5) | **−0,90 ± 0,52 pt** (5/5) | **−0,17 ± 0,19 pt** (3/5, n.s.) | n/a |
| A_joint − contrôle | +0,42 ± 0,08 pt | +0,60 ± 0,16 pt | +0,44 ± 0,18 pt | n/a |
| B_joint − contrôle | +0,67 ± 0,04 pt | +0,39 ± 0,44 pt | +0,74 ± 0,10 pt | n/a |
| **B_frozen − A_joint** | **−0,70 ± 0,15 pt** | **−1,50 ± 0,52 pt** | **−0,61 ± 0,20 pt** | −0,88 pt |
| **v3 B_frozen − v2 conjoint** | **−0,17 pt** | **−1,39 pt** | n/a | **+7,21 pt** |
| v3 B_frozen − v2 base | −4,96 pt | −4,32 pt | n/a | +13,96 pt |

Note : le test40 a un écart-type apparié de 2,78 pt sur 5 graines (graine 4 très favorable) alors que le test élargi
(45× plus de tokens) a un écart-type apparié de **0,26 pt**, soit 10× moins. C'est pour cela que la conclusion
s'appuie sur le test élargi et val_full quand le test40 est contradictoire.

### Ce que B_frozen apporte vraiment au-delà du contrôle (le seul juge)

- **5/5 graines** : val_full −0,00125 / −0,00393 / −0,00256 / −0,00410 / −0,00217 bpc ; val_sub −0,0012 / −0,0027 / −0,0021 / −0,0037 / −0,0022 ; test40 −0,0127 / −0,0162 / −0,0053 / −0,0096 / −0,0014.
- **3/5 graines seulement** sur le test élargi : −0,0045 / −0,0025 / −0,0023 / +0,0006 / +0,0002 → moyenne −0,17 pt, non significative.
- L'ordre A n'apporte rien au-delà du contrôle (+0,42 pt val_full, +0,60 pt test40, +0,44 pt test élargi : pire).
- L'ordre B : le conjoint seul (B_joint) est pire que le contrôle, puis la phase ponts seuls sur socle figé
  apporte −0,95 pt val_full, −1,30 pt test40, −0,91 pt test élargi et −0,93 pt val_sub. C'est cette phase finale
  de ponts sur socle figé qui crée le gain ; elle est 5 à 9× plus efficace si le socle a d'abord été réentraîné avec les ponts.

### Suivi val_full toutes les 100 pas (moyenne 5 graines)

| phase | 100 | 200 | 300 | 400 | 500 | 600 | 700 | 800 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A_frozen | 1,963885 | 1,960805 | 1,958873 | 1,957008 | 1,955666 | 1,954717 | 1,953681 | 1,953088 |
| A_joint | 1,943128 | 1,936605 | 1,932223 | 1,932840 | 1,929631 | 1,927823 | — | — |
| B_joint | 1,943587 | 1,938321 | 1,934365 | 1,935478 | 1,932272 | 1,930306 | — | — |
| B_frozen | 1,927658 | 1,926014 | 1,924421 | 1,923212 | 1,922526 | 1,921758 | 1,921068 | 1,920780 |

Toutes les courbes sont dans `mesures/resume_v3.json` et les points bruts dans `mesures/v3_seed*.json`.

## 4. Ablations une par une (5 graines, Δ en points = ablation − full)

Les ablations sont faites sur le checkpoint final, sans réentraînement. `sans_routeur` remplace le routeur appris
par une projection fixe + proximité pure. `sans_liaisons` court-circuite les 4 ponts.

### Ordre B (B_frozen, système retenu) : full test40 2,142146 / test élargi 1,940086 / val_sub 1,893331 / sélection 25,23 %

| Ablation | bpc test40 | Δ test40 pt | Δ test élargi pt | Δ val_sub pt | sélection | Hypothèse causale |
|---|---:|---:|---:|---:|---:|---|
| `full` | 2,142146 | 0 | 0 | 0 | 25,23 % | référence |
| `sans_liaisons` | 2,155155 | **+1,301** | **+0,906** | **+0,929** | n/a | Retirer les 4 ponts dégrade tous les seeds : les liaisons sont maintenant utiles ; le MLP en porte presque tout. |
| `sans_melange_mlp` | 2,155025 | **+1,288** | **+0,862** | **+0,865** | 25,23 % | Le pont MLP est la seule liaison qui compte pour le bpc (5/5 seeds, +0,63 à +1,08 pt test élargi) ; sans lui on retrouve `sans_liaisons`. |
| `sans_pont_cle` | 2,142035 | −0,011 | +0,005 | +0,007 | **9,79 %** | Aucun effet bpc ; toute la sélection passe par les `task_logits` du pont clé (chute à ~majorité/9,8 %). |
| `sans_memoire` | 2,142153 | +0,001 | −0,004 | +0,008 | 25,35 % | Titans liée : aucun effet mesurable en bpc ni en sélection après l'ordre B. |
| `sans_specialistes` | 2,142122 | −0,002 | +0,001 | +0,001 | n/a | 8 978 paramètres et liens statiques : zéro contribution bpc ; la version à 0 paramètre donne le même bpc. |
| `sans_routeur` | 2,142099 | −0,005 | +0,002 | +0,001 | **9,93 %** | Le routeur appris ne change pas le bpc mais fait la sélection (25,2 → 9,9 %) ; la proximité seule retombe au hasard. |

### Ordre A (A_joint) : full test40 2,157169 / test élargi 1,946187 / val_sub 1,899944 / sélection 26,12 %

| Ablation | Δ test40 pt | Δ test élargi pt | Δ val_sub pt | sélection | Hypothèse |
|---|---:|---:|---:|---:|---|
| `sans_liaisons` | +0,155 | +0,214 | +0,203 | n/a | Les ponts aident un peu en val/élargi (~0,2 pt), mais 4× moins qu'en ordre B et pas de façon stable sur test40. |
| `sans_melange_mlp` | +0,107 | +0,100 | +0,097 | 26,12 % | MLP seul actif, gain 6–9× plus faible que dans l'ordre B. |
| `sans_memoire` | +0,041 | +0,113 | +0,105 | 26,26 % | Petit effet val/élargi (~0,1 pt), aucun en test40. |
| `sans_pont_cle` | +0,006 | +0,002 | −0,000 | **10,31 %** | bpc nul, sélection portée par le pont clé. |
| `sans_specialistes` | +0,003 | +0,000 | −0,000 | n/a | nul. |
| `sans_routeur` | +0,003 | +0,001 | −0,000 | **9,94 %** | bpc nul, sélection portée par le routeur appris. |

## 5. Diagnostic causal : taille, initialisation, gradients, brique, liaison

1. **Taille** : la v3 est **plus petite** que la v2 (644 233 vs 2 074 333 paramètres) et fait **mieux** qu'elle
   (test40 −1,39 pt, val −0,17 pt, sélection +7,21 pts). La capacité n'était donc pas la cause du plafond.
   La réduction du spécialiste (1 439 078 → 8 978 paramètres, −2,9 Go de banque dense) ne coûte rien en bpc
   (Δ −0,002 pt test40, +0,001 pt test élargi).
2. **Initialisation** : porte du spécialiste initialisée à 0,1 (écart initial max aux logits 0,112) ;
   `gain_table` reçoit un gradient non nul dès le pas 1 (2 780/3 500 éléments, norme 8,8e-5), contrairement à la v2
   (0 élément, norme 0). Mémoire et MLP gardent une porte à 0 : au pas 1 seule la porte reçoit du gradient
   (1 élément), puis tout est irrigué au pas 2. En fin d'ordre B, les portes sont petites et de signe instable
   d'une graine à l'autre : clé −0,002 ± 0,047, mémoire −0,005 ± 0,045, MLP +0,046 ± 0,252, spécialiste +0,033 ± 0,062 ;
   pourtant retirer le MLP dégrade les 5 graines, donc son mélange est réellement utilisé.
3. **Gradients** : la supervision directe change l'échelle. Au pas 600 conjoint (ordre B) : socle 0,526 ;
   clé **0,176** (v2 : 0,0091 → ×19) ; mémoire 0,0062 (v2 0,040) ; MLP 0,0131 (v2 0,031) ; `spec_core` **0,0274**
   (v2 routeur 0,0069 → ×4) ; `gain_table` 2,8e-5 sur 3 500 paramètres (2 705 non nuls = 77 %). En phase gelée
   finale (pas 800) : clé 0,178, mémoire 0,035, MLP 0,048, `spec_core` 0,022, gain 3,1e-5 (2 720 non nuls).
   (Pendant la phase gelée de l'ordre B, le gradient « socle » affiché est un gradient résiduel du pas conjoint :
   le socle est gelé, il ne reçoit plus de gradient et n'est pas mis à jour ; ce résidu n'entre pas dans l'optimiseur.)
   **Irrigation du gain** : la couverture passe de 0,47 % (6 713 / 1 433 600) à **77 %** (2 705 / 3 500) des paramètres,
   et la norme RMS par paramètre par rapport au socle passe de 6 488× à **1 287×**. Mais la norme totale reste
   ~1,7e4× plus petite que celle du socle (v2 : 4 217×) parce que la table compacte a 410× moins de paramètres.
   L'objectif « neuron_gain plus 4 200× moins irrigué » est donc amélioré par paramètre et en couverture, pas en norme totale.
   La CE de tâche descend (clé 2,304 → ~2,02–2,06 ; routeur 2,49 → ~2,20–2,30), la sélection atteint 25,2 %
   (clé 25,8 %, routeur 23,8 %), encore loin de 100 % : la cible de fréquence reste difficile.
4. **Brique** :
   - **Spécialistes** : 8 978 paramètres, porte 0,033, `out_mix` diag 0,909, gain moyen 0,089 ; ablation −0,002 pt
     test40 / +0,001 pt test élargi. Zéro gain bpc ; leur seul rôle est de porter le routage/sélection. La version
     la moins chère pour le même bpc est **sans spécialiste** (635 255 paramètres, −8 978) ; la version légère est
     conservée si l'on veut le routage top-50 et la sélection.
   - **Clé de reconnaissance** : bpc nul, sélection 25,2 → 9,8 % sans elle ; c'est elle qui fournit les `task_logits`.
   - **Mémoire Titans** : aucun effet mesurable en ordre B (Δ ≤ 0,01 pt) ; petit effet val/élargi (~0,1 pt) en ordre A.
   - **MLP** : seule brique qui gagne du bpc (sans lui +0,86 à +1,29 pt) et seulement après l'ordre B.
5. **Liaison** : l'ordre compte plus que tout. Ponts d'abord (A) : la phase conjointe suivante dégrade le gain
   (A_frozen −1,81 pt val_full → A_joint −4,34 pt, mais **A_joint est pire que le contrôle de +0,42 pt**) ;
   conjoint d'abord puis ponts figés (B) : la phase gelée finale ajoute −0,95 pt val_full / −1,30 pt test40 /
   −0,91 pt test élargi et porte B_frozen **sous le contrôle** (−0,28 / −0,90 / −0,17 pt). Interprétation :
   la phase conjointe adapte les représentations du socle ; les ponts appris **après** sur ce socle figé s'y ajustent
   sans être déplacés, et le MLP exploite cette adaptation. Dans l'ordre A, le conjoint final déplace le socle
   sous les ponts déjà entraînés et annule l'avantage.

## 6. Ce qui améliore / ce qui fait tomber / ce qui reste

**Ce qui améliore (mesuré) :**
- La supervision directe de la tâche (poids 1,0, clé + routeur) : sélection 11,59 % → 25,23 % (+13,64 pts ;
  v2 : 18,02 %). Le gradient de la clé est ×19–35 plus fort.
- L'ordre **B** (conjoint 600 puis ponts seuls 800, socle figé) : −0,70 pt val_full, −1,50 pt test40, −0,61 pt
  test élargi par rapport à A, sur 5/5 graines.
- Le pont **MLP** dans l'ordre B : +0,86 à +1,29 pt si on le retire ; c'est lui qui fait passer B_frozen sous le contrôle.
- La réduction de coût : 644 233 paramètres (−69 %), 8 978 pour le spécialiste (−99,4 %), banque dense 2,9 Go supprimée,
  RSS max 1,10 Gio, sans perte de bpc.
- Le test élargi : σ apparié 0,26 pt (vs 2,78 pt sur test40).

**Ce qui fait tomber le score :**
- Retirer le pont MLP ou tous les ponts en ordre B : +1,29 pt test40 / +0,86 pt test élargi / +0,87 pt val_sub.
- Choisir l'ordre A plutôt que B : +0,61 à +1,50 pt ; et A_joint est pire que le contrôle (+0,42 à +0,60 pt).
- Ne pas faire les 600 pas de socle du contrôle : +3,68 pt test40 / +4,76 pt val_full (c'est le plus grand écart du système).
- Retirer le pont clé ou le routeur appris : aucun bpc, mais sélection 25,2 → ~9,8–9,9 % (effondrement).
- Le reste (mémoire, spécialistes en bpc) ne fait ni monter ni tomber le score de façon mesurable.

**Ce qui reste à faire :**
1. **Pourquoi le MLP seul gagne** : tester un MLP résiduel plus large / plusieurs couches, et vérifier si un simple
   adaptateur résiduel sur le socle réentraîné suffit (auquel cas les 635–644 k paramètres sont le vrai minimum).
2. **Traduire la sélection en bpc** : les spécialistes restent à Δ≈0 malgré 25 % de sélection ; il faut que la sortie
   du spécialiste choisi soit effectivement utilisée (porte plus forte, sortie dédiée par tâche, ou perte de prédiction
   par spécialiste) — sinon supprimer définitivement le spécialiste et garder le MLP.
3. **Irrigation du gain** : la norme totale reste ~1,7e4× plus faible que le socle ; essayer une porte non nulle
   partagée ou un gain dense par canal de sortie (48) pour obtenir un vrai gradient, et mesurer l'effet bpc.
4. **Cible de tâche** : la classe de fréquence est un proxy faute de labels externes ; 25 % reste bas. Utiliser
   une cible apprise (clustering des embeddings de tokens cibles) ou une supervision plus fine (tâches par position)
   et augmenter encore le poids/la durée.
5. **Ordre B confirmé ?** Refaire avec 10 graines, `val_full` toutes les 50 pas autour de la transition, et un test
   externe encore plus grand (le test élargi est extrait de val.txt ; un vrai test indépendant de 200+ phrases serait mieux).
6. Comparer directement le spécialiste léger vs un MLP seul entraîné de zéro dans l'ordre B (même budget, 5 graines).

## 7. Reproductibilité, fichiers, temps

Tout est dans `agents/assemblage-v3/` (le corpus brut, les checkpoints et caches sont dans `work/`, ignoré par git) :
- `src/v3_model.py` : ponts, routeur doux 50, spécialiste 8 978 paramètres, ordre exact des additions.
- `src/prepare_v3.py` : `assets/task_labels_v3.json` + `assets/test_large_v3.csv`.
- `src/train_v3.py` : 5 graines, ordres A/B, lr séparés, perte `CE_LM + 1,0 × (CE clé + CE routeur)`, val_full/100 pas,
  gradients par groupe à chaque palier, checkpoints et métriques `mesures/v3_seed{0..4}.json`.
- `src/control_v3.py` : contrôle socle seul 600 pas, batches 3601–4200, lr 1,5e-3 -> `mesures/controle_v3*.json`.
- `src/ablate_v3.py` : 7 ablations × 5 graines × 2 ordres -> `mesures/ablations_v3.json`.
- `src/aggregate_v3.py` : `mesures/resume_v3.json` (moyennes, écarts-types, deltas appariés, courbes, référence v2).
- `src/base_train.py`, `src/common.py` (évaluations, `MemoryGuard` 5,80 Gio), `src/swarm_v2.py` (cache statique 171 Mo),
  `src/make_tokenized.py` ; `vendor/socle_e1/pulse/` (socle réel), `vendor/titans_memory.py`.
- `assets/` : tokenizer, test E10, `test_large_v3.csv`, `task_labels_v3.json`.
- `README.md`, `launch.sh` : pipeline complet.

Temps mesurés (1 thread par graine, 5 graines en parallèle par `fork`, 4 cœurs) : entraînement A+B complet
≈ 2 700 s par graine (2 715 / 2 700 / 2 708 / 2 713 / 2 717 s ; 45 min par graine en parallèle) ;
contrôle ≈ 266 s/graine (5 min en parallèle) ; ablations ≈ 7 min ; pics RSS 1,103 Gio (entraînement),
0,864 Gio (contrôle), 1,055 Gio (ablation). Le socle de base (5 × 2800 pas) : graines 0–2 reprises de v2,
graines 3–4 entraînées en 593 s et 591 s (RSS 0,73–0,74 Gio). Garde 5,80 Gio : jamais déclenchée.
