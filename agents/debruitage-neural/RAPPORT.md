# Chantier « Débruitage signal — réseau neuronal multi-étapes »

Branche : `freebuff/debruitage-neural` (depuis `main`). Dossier : `agents/debruitage-neural/`.
Tous les chiffres ci-dessous sortent de commandes exécutées sur le PC de Timothée (CPU, 2 threads PyTorch,
4 cœurs partagés avec d'autres entraînements) et sont stockés dans `results/resultats.json`
(bruts : `results/stages.json`, `single.json`, `diag.json`, `compare.json`).
Aucun poids n'est commité (`runs/` est dans `.gitignore`).

## 1. Protocole

### 1.1 Banc de signaux (`signals.py`)

- Segments de **1024 échantillons** (`float32`), fs = 1,0, graines fixées (`BASE_SEED = 20261224`).
- **Signal propre** : 2 à 4 sinusoïdes (fréquences uniformes dans [0,01 ; 0,22] cycle/échantillon, écart
  minimal 0,015, amplitude U(0,5 ; 1,5), phase U(0 ; 2π)) + dérive lente (rampe ±0,3 + sinusoïde de
  fréquence 0,001–0,005 et d'amplitude 0,1–0,4 + offset ±0,2) + transitoires avec probabilité 0,5
  (1 à 3 événements : saut d'une durée de 64–300 échantillons ou impulsion gaussienne de largeur 2–4).
  Le signal propre est centré et normalisé à RMS = 1.
- **Bruit** : la puissance de bruit est calée sur le SNR nominal de la condition (`sigma = 10^(-SNR/20)`).
  - `gauss_0`, `gauss_5`, `gauss_10` : bruit gaussien blanc à SNR 0, 5, 10 dB.
  - `impulsif` : bruit commuté (1,5 à 4,5 % des échantillons touchés, signes ±, amplitudes exponentielles),
    normalisé à SNR nominal 5 dB.
  - `mixte` : 60 % de puissance gaussienne + 40 % de puissance impulsive, à SNR nominal 5 dB.
- **Splits disjoints par construction** : chaque segment a son propre générateur dérivé de
  `[graine de base, split, condition, graine de test, index]`. Train 2000 / validation 400 / test 400
  segments **par condition**. Le test est évalué sur **3 graines** (0, 1, 2), soit 1200 segments par
  condition ; on donne moyenne et écart-type (ddof = 0) des métriques par graine.

### 1.2 Réseau (`model.py`)

- **DnCNN 1-D** à sortie résiduelle : le réseau prédit le bruit, `x_hat = y - model(y)`.
  6 convolutions 1-D (noyau 7) : 1→28, 4×(28→28), 28→1, ReLU, sans BatchNorm.
- **22 485 paramètres** (comptés), **22 880 256 MACs par segment de 1024** (calcul analytique,
  hors biais). Inférence mesurée : **1,36 ms par segment** (lot de 64, 2 threads CPU).

### 1.3 Entraînement par étapes (`train.py`, `experiment.py`)

Adam, lr 1e-3 → cosinus jusqu'à 5e-5, lot 32, perte MSE sur le bruit prédit (donc sur le résidu),
250 pas par étape, graine torch fixée. Journalisation tous les 50 pas (perte train sur la période,
perte val sur 400 segments, gain SNR val).

| étape | initialisation | cible d'entraînement | pas | durée | perte train (fin) | perte val (fin) | gain val cible (fin) |
|---|---|---|---|---:|---|---|---|
| étape 1 | aléatoire | `gauss_0` (fort bruit) | 250 | 41,2 s | 0,3126 | 0,3122 | +5,072 dB |
| étape 2 | poids étape 1 | `gauss_5` (bruit moyen) | 250 | 44,1 s | 0,1259 | 0,1250 | +4,038 dB |
| étape 3 | poids étape 2 | 5 conditions (raffinement multi-niveaux) | 250 | 62,4 s | 0,1271 | 0,1246 | +5,589 dB |

`single_total` (témoin une seule étape, même budget total : 750 pas, 5 conditions, init aléatoire) :
162,0 s, perte val finale 0,12296, gain val moyen +5,793 dB.
Diagonale (`diag_0`, `diag_5`, `diag_10`) : 250 pas chacune sur un seul niveau (~41 s chacune).

## 2. Résultats sur le jeu de test (3 graines × 400 segments)

### 2.1 Gain de SNR (dB), moyenne ± écart-type sur les 3 graines

| méthode | gauss_0 | gauss_5 | gauss_10 | impulsif | mixte |
|---|---:|---:|---:|---:|---:|
| étape 1 (fin) | +5,06 ± 0,04 | +2,80 ± 0,00 | −0,87 ± 0,04 | +2,75 ± 0,05 | +2,81 ± 0,00 |
| étape 2 (fin) | +4,38 ± 0,02 | +4,01 ± 0,01 | +2,84 ± 0,03 | +3,94 ± 0,02 | +4,02 ± 0,01 |
| étape 3 (fin) | +4,89 ± 0,03 | +4,00 ± 0,01 | +3,44 ± 0,02 | +10,40 ± 0,14 | +5,13 ± 0,01 |
| **single_total (750 pas)** | **+4,89 ± 0,03** | **+4,01 ± 0,01** | **+3,46 ± 0,02** | **+11,29 ± 0,14** | **+5,22 ± 0,01** |
| diag_0 (0 dB seul) | +5,08 ± 0,04 | +2,81 ± 0,00 | −0,86 ± 0,04 | +2,78 ± 0,05 | +2,83 ± 0,01 |
| diag_5 (5 dB seul) | +4,41 ± 0,02 | +4,01 ± 0,00 | +2,87 ± 0,04 | +3,97 ± 0,02 | +4,03 ± 0,01 |
| diag_10 (10 dB seul) | +3,62 ± 0,01 | +3,71 ± 0,00 | +3,54 ± 0,01 | +3,35 ± 0,01 | +3,63 ± 0,00 |
| médiane (taille 5) | +2,15 ± 0,08 | −0,44 ± 0,13 | −3,98 ± 0,30 | +2,64 ± 0,16 | +0,07 ± 0,04 |
| ondelettes db4, seuillage doux universel | +0,88 ± 0,06 | −3,14 ± 0,04 | −6,32 ± 0,10 | −0,81 ± 0,05 | −2,77 ± 0,06 |
| Wiener spectral (non oracle) | **+8,89 ± 0,04** | **+7,81 ± 0,04** | **+6,65 ± 0,01** | +0,59 ± 0,04 | **+5,97 ± 0,04** |
| cascade complète (3 étapes) | +5,03 ± 0,05 | +2,05 ± 0,02 | −2,04 ± 0,05 | +2,20 ± 0,07 | +2,12 ± 0,01 |
| cascade + sortie anticipée | +5,06 ± 0,04 | +2,80 ± 0,00 | −0,87 ± 0,04 | +2,75 ± 0,05 | +2,81 ± 0,00 |

SNR d'entrée mesuré (moyenne sur le test) : 0,00 / 5,00 / 10,01 / 5,00 / 5,01 dB.
SNR de sortie de `single_total` : 4,89 / 9,02 / 13,47 / 16,29 / 10,22 dB.
SNR de sortie du Wiener : 8,89 / 12,81 / 16,67 / 5,59 / 10,98 dB.

### 2.2 RMSE (moyenne sur le test)

| méthode | gauss_0 | gauss_5 | gauss_10 | impulsif | mixte |
|---|---:|---:|---:|---:|---:|
| étape 1 | 0,5591 | 0,4083 | 0,3499 | 0,4105 | 0,4074 |
| étape 2 | 0,6043 | 0,3546 | 0,2281 | 0,3574 | 0,3541 |
| étape 3 | 0,5700 | 0,3551 | 0,2127 | 0,1719 | 0,3115 |
| single_total | 0,5696 | 0,3545 | 0,2123 | 0,1558 | 0,3086 |
| médiane | 0,7923 | 0,6111 | 0,5293 | 0,4735 | 0,5817 |
| ondelettes db4 | 0,9097 | 0,8128 | 0,6594 | 0,6212 | 0,7785 |
| Wiener spectral | 0,3610 | 0,2301 | 0,1476 | 0,5272 | 0,2838 |

### 2.3 Gagnant par niveau de bruit

| condition | gagnant | gain | 2e | écart gagnant − 2e |
|---|---|---:|---|---:|
| gauss_0 (0 dB) | Wiener spectral | +8,89 dB | single_total / étape 3 (+4,89) | **4,00 dB** |
| gauss_5 (5 dB) | Wiener spectral | +7,81 dB | single_total (+4,01) | **3,80 dB** |
| gauss_10 (10 dB) | Wiener spectral | +6,65 dB | single_total (+3,46) | **3,19 dB** |
| impulsif (5 dB) | **single_total** | +11,29 dB | étape 3 (+10,40) | 0,89 dB (réseau devant) |
| mixte (5 dB) | Wiener spectral | +5,97 dB | single_total (+5,22) | 0,75 dB |

Meilleur réseau entraîné seul (`diag_*`) : +5,08 / +4,01 / +3,54 / +3,97 / +4,03 dB — il perd contre le
Wiener de 3,8 / 3,8 / 3,1 / — / 1,9 dB selon la condition.

### 2.4 Coûts

| méthode | paramètres | MACs / segment | temps inférence / segment (lot 64, CPU, 2 threads) | temps entraînement |
|---|---:|---:|---:|---:|
| DnCNN 1-D | 22 485 | 22 880 256 | 1,36 ms | 41–62 s par étape (250 pas), 162 s pour 750 pas |
| médiane | 0 | ~5 comparaisons/échantillon | 0,094 ms | 0 |
| ondelettes db4 doux | 0 | ~4 niveaux de filtres | 0,347 ms | 0 |
| Wiener spectral | 0 | 1 FFT + lissage 17 bins | 0,135 ms | 0 |
| cascade complète | 3 × 22 485 | 3 × 22,88 M | ~3 × 1,36 ms | 147,7 s (3 étapes) |

## 3. Lecture honnête

1. **Le réseau apprend vraiment** : à 0 dB il gagne +5,06 dB (étape 1) à +5,08 dB (diag_0) ; sur le
   bruit impulsif l'étape 3 gagne +10,40 dB (single_total +11,29 dB), contre +0,59 dB pour le Wiener et
   +2,64 dB pour la médiane. C'est le seul régime où le neuronal gagne.
2. **La diagonale montre le coût du mono-niveau** : un modèle entraîné à 0 dB seul perd 0,87 dB à 10 dB
   (il sur-lisse : il enlève le signal utile quand le bruit est faible) ; un modèle entraîné à 10 dB seul
   obtient +3,54 dB à 10 dB mais seulement +3,62 dB à 0 dB, contre +5,08 dB pour diag_0 (il ne retire pas
   assez de bruit fort). Le
   raffinement multi-niveaux (étape 3) corrige les deux : +4,89 / +4,00 / +3,44 / +10,40 / +5,13 dB.
3. **Le multi-étapes ne bat pas le une-seule-étape à budget égal** : `single_total` (750 pas sur le
   mélange) obtient +4,89 / +4,01 / +3,46 / +11,29 / +5,22 dB contre +4,89 / +4,00 / +3,44 / +10,40 /
   +5,13 dB pour l'étape 3 issue de la chaîne. Écart : 0,00 à 0,89 dB en faveur du une-seule-étape
   (surtout sur l'impulsif, car l'étape 3 n'a que 250 pas sur le mélange et hérite d'un biais du 5 dB).
   L'intérêt mesuré du multi-étapes est donc **la modularité** (réutiliser les poids, évaluer chaque
   étape, cibler un niveau par étape), pas un gain de performance à budget égal de pas.
4. **La cascade en inférence est nuisible** : enchaîner étape 1 → 2 → 3 dégrade le gain (+5,03 / +2,05 /
   −2,04 / +2,20 / +2,12 dB) car chaque étage est entraîné sur un signal bruité à son niveau, pas sur le
   résidu de l'étage précédent ; l'étage suivant sur-lisse ou retire du signal. Il faudrait entraîner
   l'étage k+1 sur les résidus réels de l'étage k (entraînement séquentiel « boosting ») pour que la
   cascade ait du sens.
5. **La sortie anticipée n'a rien anticipé** : avec le seuil fixé a priori τ = 0,4217 (milieu
   géométrique des σ nominaux 5 et 10 dB), l'estimateur de bruit (MAD de la différence d'ordre 4) donne
   σ̂ ≤ τ dès la sortie de l'étape 1 pour **toutes** les conditions (nombre moyen d'étapes utilisé = 1,00
   partout). La cascade anticipée est donc identique à l'étape 1 et ne consomme qu'une étape. Le seuil
   ou l'estimateur est mal calibré pour un résidu déjà débruité.
6. **Les classiques** : le Wiener spectral non oracle écrase tout sur les bruits gaussiens et mixte
   (+8,89 / +7,81 / +6,65 / +5,97 dB), car les sinusoïdes sont très parcimonieuses en fréquence et le
   lissage de periodogramme est bien adapté. La médiane et les ondelettes db4 à seuillage doux
   universel échouent ici (gains négatifs dès 5 dB) : le seuil universel λ = σ̂√(2 ln N) est trop fort
   devant des coefficients de détail portés par des sinusoïdes pures, et la médiane déforme les
   composantes hautes fréquences. Ces baselines ne sont pas retouchées pour flatter le réseau.

## 4. Verdict

**Partiel.**
- Réussi : banc conforme à la spec, réseau réel (22 485 paramètres, mesurés), entraînement en 3 étapes
  mesuré pas à pas avec diagonale complète, tests unitaires (10/10), résultats JSON, chiffres reproductibles.
- Le réseau bat la médiane et les ondelettes partout, et bat le Wiener sur le bruit impulsif (+11,29 dB
  contre +0,59 dB).
- Échoue sur l'objectif « multi-étapes > une étape » : à budget égal de pas, le réseau multi-étapes
  fait jeu égal (≤ 0,03 dB d'écart sur les gaussiens et le mixte) ou perd 0,89 dB sur l'impulsif.
- Échoue sur le Wiener en gaussien (retard de 3,2 à 4,0 dB) et sur le mixte (0,75 dB de retard).
- La cascade complète dégrade, et la sortie anticipée se déclenche toujours dès l'étape 1 : aucune des
  deux variantes multi-étapes en inférence n'apporte de gain dans cette conception.

## 5. Limites

- 250 pas par étape : la perte de validation est quasi plateau en fin d'étape (étape 1 : 0,3122 ;
  étape 2 : 0,1250 ; étape 3 : 0,1246), mais un budget plus long n'a pas été testé.
- Le réseau ne reçoit **aucune information sur le niveau de bruit** : il déduit le niveau de son
  entraînement. C'est la cause principale du comportement mono-niveau de la diagonale et de l'échec de
  la cascade.
- L'estimateur de bruit σ̂ (MAD de la différence d'ordre 4) sous-estime le bruit impulsif (0,13 mesuré
  contre 0,56 nominal) : la sortie anticipée et le Wiener sont donc défavorisés sur l'impulsif.
- Banc synthétique limité (sinusoïdes + dérive + transitoires, N = 1024), pas de signal réel.
- Les composantes `impulsif` et `mixte` sont fixées à 5 dB de SNR nominal ; un seul point de fonctionnement.
- Comparabilité avec le volet algorithmique : même spec (N, conditions, SNR, splits 2000/400/400,
  3 graines de test), mais les détails fins de génération (largeurs d'impulsions, bruit impulsif
  normalisé à 5 dB) sont propres à ce chantier ; les chiffres ne sont comparables qu'à protocole quasi
  identique, à vérifier avec le volet algorithmique.

## 6. Ce qui reste ouvert / prochaines expériences (courtes)

1. **Conditionner le réseau sur σ̂** (en entrée ou en FiLM) pour traiter tous les niveaux avec un seul
   modèle, ou entraîner l'étape k+1 sur les résidus de l'étape k (cascade entraînée de bout en bout).
2. **Calibrer la sortie anticipée** sur la validation (seuils par étape, ou critère de variation du
   résidu) au lieu d'un seuil a priori unique.
3. **Comparer au Wiener avec un estimateur de bruit par niveau connu** et ajouter un Wiener adaptatif
   aux impulsions (médiane dans le domaine fréquentiel, ou seuillage dur) pour un duel plus équitable.
4. **Augmenter le budget** (par ex. 1000 pas par étape, lots plus grands) et mesurer si l'écart
   multi-étapes / une-étape se réduit ou s'inverse.
5. Tester la sortie résiduelle avec perte L1 ou Huber pour le bruit impulsif.

## 7. Reproductivité (commandes exécutées)

Depuis `agents/debruitage-neural/` (Python 3.12, PyTorch 2.15.0+cpu, NumPy 2.5.5, SciPy 1.18.1) :

```bash
python experiment.py stage1 && python experiment.py stage2 && python experiment.py stage3
python experiment.py single
python experiment.py diag0 && python experiment.py diag5 && python experiment.py diag10
python experiment.py compare
python assemble.py            # écrit results/resultats.json et imprime les tableaux
python -m pytest tests -q     # 10 passed
```

Chaque commande prend 1 à 3 minutes sur CPU (2 threads). Les poids sont écrits dans `runs/`
(non commité) ; les tests d'inférence sur le modèle entraîné se sautent proprement si `runs/` est absent.
