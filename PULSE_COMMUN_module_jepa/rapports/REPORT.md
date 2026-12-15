# P.U.L.S.E. — rapport : module JEPA + petit LM français (CPU)

Tous les chiffres ci-dessous viennent de commandes exécutées dans ce dossier.
Sources : `results/language.csv`, `results/representation.csv`, `results/collapse.csv`,
`results/cost.csv`, `results/summary.md` (généré par `scripts/summarize.py`),
`results/runs/*.json` (détail par run). Critères : `docs/PREREGISTRATION.md`.

## 0. Dispositif

- Corpus : 9 livres français du domaine public (Project Gutenberg), 4,42 M caractères,
  découpage contigu 85 / 7,5 / 7,5 % → 3,76 M / 0,33 M / 0,33 M caractères.
- Tokenizer : BPE par octets, vocabulaire 512 (256 fusions), appris sur 400 k caractères
  du train. 2 289 379 tokens train, 209 979 val, 209 042 test ; 1,579 et 1,586 caractères
  par token en val et test.
- LM : 2 couches, 4 têtes, `d_model` 88 (112 pour `base_wide`), contexte 128, embeddings
  liés, 182 336 paramètres (275 072 pour `base_wide`).
- Entraînement : 4000 pas, lot 16, AdamW lr 3e-3, warmup 100, cosinus, clip 1,0,
  graines 0 et 1, CPU 4 threads. 12 runs, un seul à la fois, 3,8 min au maximum par run
  (plafond fixé à 20 min).
- Tests unitaires : **12 passent, 0 échoue** (`.venv/bin/python -m pytest tests -q`).

## 1. Ce que j'ai mesuré

### (a) Langue — bits par caractère (plus bas = mieux), 2 graines

| bras | params LM | params total | val bpc | test bpc | écart test vs base |
|---|---|---|---|---|---|
| `base` | 182 336 | 182 336 | 2,1566 ± 0,0038 | 2,2129 ± 0,0037 | — |
| `base_wide` (témoin apparié) | 275 072 | 275 072 | 2,0979 ± 0,0198 | 2,1615 ± 0,0167 | +0,0514 |
| `aux` (JEPA découplé, λ = 0,5) | 182 336 | 291 392 | 2,1566 ± 0,0038 | 2,2129 ± 0,0037 | +0,0000 |
| `aux_sh` (JEPA sur états cachés, λ = 0,5) | 182 336 | 250 784 | 2,2513 ± 0,0123 | 2,3064 ± 0,0083 | −0,0935 |
| `inject` (prédiction réinjectée, λ = 0,5) | 182 336 | 295 704 | 2,2240 ± 0,0387 | 2,2752 ± 0,0375 | −0,0623 |

Fait marquant : `aux` donne des chiffres **identiques au chiffre près** à `base`
(2,2129 / 2,2166 sur les deux graines, sonde identique). Ce n'est pas un bug : le module
JEPA de `aux` a ses propres paramètres et lit les tokens, donc le gradient de la perte
latente n'a aucun chemin vers le LM. Une « perte auxiliaire » sur un module découplé ne
peut pas changer le modèle de langue. C'est pourquoi j'ai ajouté `aux_sh`, où l'encodeur
JEPA lit les états cachés du LM : là, la perte latente remonte vraiment dans le LM
(test unitaire dédié). Cette addition est une déviation du plan initial, notée en §6.

### (b) Représentations — sonde linéaire gelée + prédiction de visée

Sonde : classe grammaticale (DET, PREP, PRON, VERB, OTHER), étiquettes par règles,
6 005 mots, classe majoritaire 0,4201.

| bras | exactitude sonde | écart vs base | cos(prédiction, cible) | cos(copie naïve, cible) | écart |
|---|---|---|---|---|---|
| `base` | 0,8862 | — | — | — | — |
| `base_wide` | 0,9073 | +0,0211 | — | — | — |
| `aux` | 0,8862 | +0,0000 | 0,4505 | 0,3860 | **+0,0645** |
| `aux_sh` | 0,8984 | +0,0122 | 0,5293 | 0,5412 | −0,0119 |
| `inject` | 0,8180 | −0,0683 | 0,3327 | 0,2196 | **+0,1131** |

### (c) Effondrement et stabilité (latents de l'encodeur cible, 48 dimensions)

| bras | pas 0 | pas 1000 | pas 2000 | pas 4000 | dim. mortes (final) |
|---|---|---|---|---|---|
| `aux` | rang 37,1 (0,77) | 4,96 (0,10) | 5,26 (0,11) | 5,88 (0,12) | 0,00 |
| `aux_sh` | 36,8 (0,77) | 7,60 (0,16) | 6,03 (0,13) | 6,62 (0,14) | 0,00 |
| `inject` | 37,1 (0,77) | 3,85 (0,08) | 3,71 (0,08) | 4,21 (0,09) | 0,00 |

Entre parenthèses : rang effectif / dimension. Aucune dimension morte, écart-type minimal
0,054 (`aux`) et 0,063 (`inject`) : la régularisation de variance tient chaque dimension
en vie. Mais l'espace latent se replie sur 4 à 7 directions indépendantes sur 48 dès
1000 pas, et il ne se rouvre pas. Pas de divergence : toutes les pertes sont finies.

### Coût

| bras | params JEPA | s/pas | min/run | RSS max | coût/pas vs base |
|---|---|---|---|---|---|
| `base` | 0 | 0,039 | 2,6 | 468 Mo | 1,00× |
| `base_wide` | 0 | 0,052 | 3,4 | 486 Mo | 1,33× |
| `aux` | 109 056 | 0,055 | 3,7 | 494 Mo | 1,42× |
| `aux_sh` | 68 448 | 0,057 | 3,8 | 483 Mo | 1,47× |
| `inject` | 109 056 (+4 312) | 0,055 | 3,7 | 496 Mo | 1,43× |

### Effet du coefficient λ (`aux_sh`, graine 0)

| λ | val bpc | test bpc | cos prédiction | rang eff. cible |
|---|---|---|---|---|
| 0,1 | 2,2058 | 2,2608 | 0,669 | 10,49 |
| 0,5 | 2,2390 | 2,2981 | 0,481 | 6,62 |
| 2,0 | 3,1802 | 3,1765 | 0,922 | 6,07 |

Le coefficient contrôle un compromis net : plus λ monte, plus la prédiction de visée est
bonne (0,669 → 0,922) et plus la langue se dégrade (2,2608 → 3,1765). Même à λ = 0,1 le
bpc reste 0,048 au-dessus de `base`.

## 2. Verdict selon les critères écrits avant les runs

- (a) **NON** : aucun bras JEPA ne gagne 0,05 bpc sur test contre `base` et contre
  `base_wide`. `aux` est identique à `base` ; `aux_sh` et `inject` sont pires
  (−0,09 et −0,06 contre `base`, −0,14 et −0,11 contre `base_wide`).
- (b) **OK pour 2 bras sur 3** : la prédiction bat la copie naïve de +0,065 (`aux`) et
  +0,113 (`inject`). Pour `aux_sh` elle ne la bat pas (−0,012) : quand l'encodeur lit les
  états cachés du LM, le prédicteur n'apprend rien de plus que recopier le présent.
- (c) **NON** : rang effectif 0,09 à 0,16 de la dimension, sous le seuil écrit de 0,25.
  Aucune dimension morte, mais l'espace latent est replié.

**Verdict : échoue.** Le compte des critères donne 1/3 (« partiel »), mais la clause
écrite d'avance dit qu'un effondrement mesuré rend le verdict « échoue », et
l'effondrement est mesuré. Je retiens donc **échoue**, avec la précision que le critère
(b) est rempli pour `aux` et `inject`.

## 3. Ce que je n'ai pas mesuré

- Une seule taille de modèle, un seul corpus, deux graines : pas de loi d'échelle, pas de
  test de significativité au-delà de l'écart-type sur deux graines.
- Une seule sonde (POS par règles bruitées). Pas de sonde de sujet de phrase, pas de
  tâche aval réelle, pas de génération évaluée.
- Pas de comparaison avec les chiffres du projet P.U.L.S.E. : le dépôt est vide ici, donc
  rien à recalculer, rien à citer.
- Pas d'ablation des coefficients VICReg (variance / covariance), seulement de λ.
- Pas de prédiction latente par position (seulement une moyenne poolée du futur), pas de
  masquage multi-blocs, pas de GPU, pas d'entraînement long.
- Le coût est mesuré sur 4 threads CPU, pas sur une machine cible.

## 4. Ce que je recommande d'intégrer dans P.U.L.S.E.

1. **Ne pas intégrer un JEPA découplé comme perte auxiliaire.** Mesuré : effet exactement
   nul sur le LM (mêmes chiffres que `base`). Le prix serait de +109 k paramètres et
   +42 % de temps par pas pour rien.
2. **Si un module JEPA est intégré, le brancher sur les états cachés** (`aux_sh`) et
   seulement comme analyseur de représentations, pas comme objectif d'entraînement du LM :
   à λ = 0,1 il coûte encore 0,048 bpc. Prix mesuré : +68 k paramètres, +47 % de temps
   par pas, +15 Mo de mémoire vive.
3. **Corriger l'effondrement avant tout autre run** : monter les coefficients de variance
   et de décorrélation, ou normaliser les latents avant la perte, puis vérifier le rang
   effectif à chaque évaluation. Sans cela, un gain de bpc éventuel ne compterait pas.
4. **Garder la copie naïve comme adversaire obligatoire** : c'est elle qui a montré que
   `aux_sh` n'apprend pas à prédire le futur, alors que son cosinus brut (0,53) semblait
   bon.
5. **Prix et risque à annoncer** : +40 à +50 % de temps par pas, +70 à +110 k paramètres,
   et un risque d'effondrement élevé (mesuré : 4 à 7 directions utiles sur 48) même avec
   une régularisation de style VICReg.

## 5. Fichiers

- `docs/PREREGISTRATION.md` — critères écrits avant les runs.
- `docs/DESIGN.md` — architecture, modes de coopération, tests, limites.
- `results/summary.md` — tableaux et verdict générés depuis les CSV.
- `results/*.csv` — une famille de mesures par fichier ; `results/runs/*.json` — détail.

## 6. Déviation du plan, déclarée

Le plan initial prévoyait le balayage de λ sur le bras `aux`. Après avoir constaté que
`aux` est découplé du LM (résultat identique à `base`), le balayage a été déplacé sur
`aux_sh`, le seul bras où la perte latente atteint le LM. Le bras `aux` est conservé
comme témoin de ce découplage. Aucun autre critère n'a été changé après les runs.
