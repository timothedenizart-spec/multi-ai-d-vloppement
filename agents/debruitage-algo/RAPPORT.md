# Chantier « Débruitage signal — système algorithmique prédictif multi-étapes »

Branche : `freebuff/debruitage-algo`. Dossier : `agents/debruitage-algo/`.
Auteur : agent Freebuff (Buffy), pour Timothée Denizart — projet P.U.L.S.E. / pulse-essaim.

Tous les chiffres de ce rapport sortent des scripts exécutés sur ce PC (voir
`resultats/tableaux.md`, généré par `scripts/tableaux.py` à partir des JSON).
Aucun chiffre n'est recopié ou estimé à la main.

## 1. Verdict honnête

**Verdict : partiel.**

- Le système en 3 étapes **battu le meilleur classique seul dans 1 condition sur 5** :
  le bruit **impulsif** (+13,862 dB contre +7,912 dB pour la soustraction spectrale).
  Pour les 4 autres conditions, la **soustraction spectrale** seule fait mieux
  (+5,800 à +9,553 dB) et le système reste à +2,655 à +4,167 dB.
- **Étape 1 (impulsions)** : très efficace sur le bruit impulsif (+13,167 dB),
  utile sur le bruit mixte (+1,260 dB), quasi neutre sur le bruit gaussien
  (−0,001 à +0,682 dB). C'est le seul apport massif du système.
- **Étape 2 (prédictive AR/Kalman)** : elle ajoute du gain dans **toutes** les
  conditions (+0,695 à +3,065 dB sur la sortie de l'étape 1). Le calage choisit
  partout le mode **LPC local** (AR(16) estimé segment par segment sur le signal
  débruité, puis filtre de Kalman à gain stationnaire) plutôt que le modèle AR
  global du train.
- **Étape 3 (raffinement par seuillage doux de l'erreur de prédiction)** :
  le calage sur validation choisit **lambda = 0 dans les 5 conditions**. Elle
  n'ajoute donc **aucun gain** (+0,000 dB partout) et ne fait qu'ajouter du
  coût (+0,1 ms/segment). C'est un échec de cette étape telle que formulée.
- Le système complet bat le Wiener stationnaire sur `mixte` (+4,167 contre
  +3,943) et `impulsif` (+13,862 contre +3,724), bat Savitzky-Golay sur
  `gauss_10db`, `mixte` et `impulsif`, mais perd contre Wiener sur les trois
  conditions gaussiennes et perd contre Savitzky-Golay sur `gauss_0db`.
- **Coût** : le système complet coûte 20,6 à 25,0 ms par segment de 1024
  échantillons, presque tout dans l'étape 2 locale (résolution d'une équation
  de Riccati discrète par segment). Les classiques coûtent 0,02 à 1,2 ms par
  segment, et la soustraction spectrale (0,06 ms/segment) est à la fois
  ~400 fois plus rapide et plus précise dans 4 conditions sur 5.

## 2. Ce qui a été construit

```
agents/debruitage-algo/
  bench/signaux.py        banc déterministe, générateur importable
  bench/metriques.py      SNR (dB), RMSE, gain de SNR
  systeme/classiques.py   Wiener, soustraction spectrale, ondelettes (dur/doux),
                          Savitzky-Golay, Kalman scalaire, LMS adaptatif
  systeme/etapes.py       étape 1 (Hampel/médian), étape 2 (AR + Kalman),
                          étape 3 (seuillage doux de l'erreur de prédiction)
  systeme/calage.py       calage train + sélection validation (grilles)
  scripts/executer.py     expérience complète, écrit resultats/<condition>.json
  scripts/tableaux.py     relit les JSON, écrit resultats/resume.json et les tableaux
  tests/test_banc_et_etapes.py  17 tests unitaires (pytest)
  resultats/<condition>.json     1 fichier par condition (5)
  resultats/resume.json, resultats/tableaux.md
```

### 2.1 Banc de signaux (`bench/signaux.py`)

- Signal propre : 2 à 4 sinusoïdes (fréquences 0,01–0,25 cycles/échantillon
  espacées d'au moins 0,015, amplitudes 0,35–1,0, phases aléatoires) + dérive
  lente (sinusoïde 0,001–0,008 cycle/échantillon, amplitude 0,15–0,45 + pente
  légère) + transitoires dans 40 % des segments (1 ou 2 sauts ou impulsions).
  Puissance moyenne normalisée à 1.
- Bruit : `gauss_0db`, `gauss_5db`, `gauss_10db` (gaussien, SNR cible exact),
  `impulsif` (5 à 12 impulsions de 3 à 10 fois l'écart-type du signal),
  `mixte` (gaussien 5 dB + 5 à 12 impulsions de 2 à 6 fois l'écart-type).
- Segments de 1024 échantillons. Jeu `train` = 2000 segments, `val` = 400,
  `test` = 400 par condition.
- Déterminisme : chaque segment dépend de `SeedSequence([graine_jeu, code_split,
  code_condition, index])`. Train, validation et test ont des codes de split
  distincts, donc sont disjoints. Le test est généré avec 3 graines de jeu
  (0, 1, 2), soit 1200 segments de test par condition.
- Réutilisation : `from bench.signaux import generer_jeu, generer_segment,
  CONDITIONS, TAILLES` (ajouter `agents/debruitage-algo/` au `sys.path`).
- Métriques : SNR d'entrée, SNR de sortie, gain de SNR (dB), RMSE.

### 2.2 Système en étapes (`systeme/etapes.py`)

1. **Étape 1 — retrait des impulsions** : écart au médian glissant de fenêtre W ;
   si `|y - médian| > k * 1,4826 * MAD`, l'échantillon est remplacé par le
   médian. Grilles : W ∈ {5, 7, 9}, k ∈ {2,0 … 8,0} ; sélection sur validation
   selon le SNR après étape 1.
2. **Étape 2 — prédictive** : modèle AR(p) (Yule-Walker) + filtre de Kalman à
   gain stationnaire (équation de Riccati discrète) d'état `[x_t … x_{t-p+1}]`,
   variance d'innovation q et variance de bruit r (r = variance résiduelle de
   l'étape 1 mesurée sur le train). Deux modes en compétition sur validation :
   - `global` : AR(p) calé sur le **signal propre du train**, p ∈ {4, 6, 8, 12,
     16, 24, 32} ;
   - `local` : AR(p) estimé **par segment sur la sortie de l'étape 1**
     (signal débruité), p ∈ {8, 12, 16}.
   Le mode `local` p=16 gagne la sélection sur validation dans les 5 conditions.
3. **Étape 3 — raffinement** : erreur de prédiction AR du signal x2,
   `resid = x2 - pred_ar`, `sigma = 1,4826 * MAD(resid)`, seuillage doux
   `sign(resid) * max(|resid| - lambda*sigma, 0)` réinjecté dans la prédiction.
   Grille : lambda ∈ {0, 0,25, 0,5, 0,75, 1,0, 1,5, 2,0}, sélection sur validation.

Calage (« entraînement ») : statistiques ajustées sur `train` uniquement
(spectres moyens, variances, coefficients AR) ; hyperparamètres sélectionnés
sur `val` uniquement ; puis paramètres gelés et mesurés sur `test` uniquement.

### 2.3 Classiques seuls comparés

Wiener spectral stationnaire (PSD propres/bruit moyennes du train, FFT du
segment entier), Kalman scalaire (marche aléatoire, q/r du train), soustraction
spectrale de magnitude (alpha, beta sur grille de validation ; magnitude du
bruit moyen du train), ondelettes à trous B3 (4 niveaux, seuillage dur et doux,
sigma par MAD du détail fin, k sur grille), Savitzky-Golay (fenêtre/ordre sur
grille), LMS normalisé prédictif (ordre/pas sur grille, sortie = prédiction).

## 3. Protocole de mesure

- 5 conditions × 3 graines de test × 400 segments = 6000 segments de test.
- Chaque méthode est évaluée sur les mêmes segments ; gain = SNR_sortie −
  SNR_entrée, par segment, puis moyenne et écart-type.
- Les tableaux 1 à 3 donnent la moyenne sur les 3 graines ± l'écart-type entre
  les moyennes des 3 graines ; le détail par graine est dans les JSON
  (`resultats/<condition>.json`).
- Temps : chronomètre `perf_counter` sur le lot de 400 segments, converti en
  ms/segment, moyenne des 3 graines.
- Commandes exécutées :
  ```
  python -m pytest -q tests                    # 17 passed
  python scripts/executer.py                    # 5 conditions (~2 min)
  python scripts/tableaux.py > resultats/tableaux.md
  ```
  (chaque condition a aussi été lancée seule : ~85–92 s par condition, run
  court ; charge de la machine vérifiée avant chaque lancement, aucun
  processus tué).

## 4. Résultats (test uniquement, 3 graines, N = 1200 segments par cellule)

### 4.1 Gain de SNR (dB), moyenne ± écart-type entre graines

| Méthode | gauss_0db | gauss_5db | gauss_10db | impulsif | mixte |
|---|---|---|---|---|---|
| Wiener spectral (stationnaire) | +4,877 ± 0,014 | +3,664 ± 0,014 | +3,137 ± 0,005 | +3,724 ± 0,015 | +3,943 ± 0,003 |
| Kalman scalaire (marche aléatoire) | +2,538 ± 0,052 | +0,900 ± 0,011 | +0,202 ± 0,006 | +0,921 ± 0,045 | +1,289 ± 0,032 |
| Soustraction spectrale | +9,553 ± 0,007 | +7,777 ± 0,065 | +5,800 ± 0,055 | +7,912 ± 0,047 | +8,331 ± 0,011 |
| Ondelettes à trous, seuillage dur | +0,681 ± 0,062 | +0,064 ± 0,006 | +0,039 ± 0,011 | −0,031 ± 0,002 | +0,032 ± 0,002 |
| Ondelettes à trous, seuillage doux | +1,847 ± 0,009 | +0,738 ± 0,007 | −0,526 ± 0,054 | −0,174 ± 0,010 | +0,732 ± 0,006 |
| Savitzky-Golay | +3,303 ± 0,055 | +2,391 ± 0,002 | +2,240 ± 0,008 | +2,387 ± 0,003 | +2,397 ± 0,003 |
| LMS adaptatif prédictif | +1,918 ± 0,012 | −0,137 ± 0,028 | −1,768 ± 0,021 | −0,554 ± 0,019 | +0,404 ± 0,018 |
| **Système — étape 1 seule** | +0,682 ± 0,032 | +0,010 ± 0,008 | −0,001 ± 0,000 | +13,167 ± 0,077 | +1,260 ± 0,031 |
| **Système — étapes 1+2** | +3,046 ± 0,038 | +3,075 ± 0,032 | +2,655 ± 0,032 | +13,862 ± 0,081 | +4,167 ± 0,030 |
| **Système — étapes 1+2+3** | +3,046 ± 0,038 | +3,075 ± 0,032 | +2,655 ± 0,032 | +13,862 ± 0,081 | +4,167 ± 0,030 |

### 4.2 SNR de sortie (dB) / RMSE

| Méthode | gauss_0db | gauss_5db | gauss_10db | impulsif | mixte |
|---|---|---|---|---|---|
| Wiener spectral | 4,883 / 0,5705 | 8,671 / 0,3688 | 13,138 / 0,2205 | 8,072 / 0,3987 | 7,337 / 0,4303 |
| Kalman scalaire | 2,543 / 0,7489 | 5,906 / 0,5085 | 10,203 / 0,3097 | 5,270 / 0,5498 | 4,684 / 0,5857 |
| Soustraction spectrale | 9,559 / 0,3352 | 12,784 / 0,2317 | 15,801 / 0,1634 | 12,261 / 0,2479 | 11,726 / 0,2618 |
| Ondelettes dur | 0,686 / 0,9292 | 5,070 / 0,5580 | 10,039 / 0,3150 | 4,318 / 0,6172 | 3,427 / 0,6752 |
| Ondelettes doux | 1,852 / 0,8090 | 5,744 / 0,5166 | 9,475 / 0,3371 | 4,175 / 0,6259 | 4,127 / 0,6230 |
| Savitzky-Golay | 3,308 / 0,6892 | 7,398 / 0,4269 | 12,240 / 0,2445 | 6,736 / 0,4672 | 5,792 / 0,5141 |
| LMS adaptatif | 1,923 / 0,8030 | 4,869 / 0,5730 | 8,232 / 0,3889 | 3,795 / 0,6528 | 3,798 / 0,6480 |
| Système étape 1 | 0,687 / 0,9282 | 5,017 / 0,5614 | 10,000 / 0,3163 | 17,516 / 0,1538 | 4,654 / 0,5862 |
| Système 1+2 | 3,051 / 0,7095 | 8,082 / 0,3953 | 12,656 / 0,2337 | 18,211 / 0,1379 | 7,562 / 0,4202 |
| Système 1+2+3 | 3,051 / 0,7095 | 8,082 / 0,3953 | 12,656 / 0,2337 | 18,211 / 0,1379 | 7,562 / 0,4202 |

SNR d'entrée moyens par graine (0, 1, 2) : `gauss_0db` 0,010 / 0,000 / 0,006 ;
`gauss_5db` 5,003 / 5,010 / 5,007 ; `gauss_10db` 9,991 / 10,003 / 10,008 ;
`impulsif` 4,254 / 4,375 / 4,418 ; `mixte` 3,396 / 3,422 / 3,367 dB.

### 4.3 Mesure par étape : apport incrémental (dB)

| Condition | Δ étape 1 | Δ étape 2 (sur sortie étape 1) | Δ étape 3 (sur sortie étape 2) |
|---|---|---|---|
| gauss_0db | +0,682 | +2,364 | +0,000 |
| gauss_5db | +0,010 | +3,065 | +0,000 |
| gauss_10db | −0,001 | +2,656 | +0,000 |
| impulsif | +13,167 | +0,695 | +0,000 |
| mixte | +1,260 | +2,908 | +0,000 |

Lecture claire :
- **Étape 1** apporte tout le gain sur le bruit impulsif et un peu sur le mixte ;
  elle est quasi neutre (ou très légèrement utile à 0 dB) sur le gaussien.
- **Étape 2** apporte l'essentiel du gain sur les bruits gaussiens et mixtes,
  et un petit supplément sur l'impulsif (où l'étape 1 a déjà presque tout fait).
- **Étape 3** n'apporte **rien** : lambda = 0 est sélectionné dans les 5
  conditions. Le seuillage doux de l'erreur de prédiction ne fait pas mieux
  que la sortie de Kalman, déjà lissée.

### 4.4 Paramètres calés et sélectionnés

| Condition | Étape 1 (fenêtre, k) | Étape 2 (mode, ordre, r) | Étape 3 (lambda) | Wiener/SG/LMS retenus |
|---|---|---|---|---|
| gauss_0db | 5, 2,0 | local, p=16, r=0,8691 | 0,0 | SG 7/3 ; LMS p=16 μ=0,05 ; SS α=1,5 β=0,05 |
| gauss_5db | 5, 5,0 | local, p=16, r=0,3155 | 0,0 | SG 7/4 ; LMS p=16 μ=0,05 ; SS α=1,5 β=0,05 |
| gauss_10db | 9, 6,0 | local, p=16, r=0,1000 | 0,0 | SG 7/4 ; LMS p=64 μ=0,05 ; SS α=1,25 β=0,10 |
| impulsif | 9, 3,5 | local, p=16, r=0,0284 | 0,0 | SG 7/4 ; LMS p=16 μ=0,05 ; SS α=1,5 β=0,05 |
| mixte | 5, 4,0 | local, p=16, r=0,3437 | 0,0 | SG 7/4 ; LMS p=16 μ=0,05 ; SS α=1,5 β=0,05 |

Les journaux de calage complets (validation) sont dans chaque JSON
(`journal_calage`).

### 4.5 Coût mesuré (ms par segment de 1024 échantillons)

| Méthode | gauss_0db | gauss_5db | gauss_10db | impulsif | mixte |
|---|---|---|---|---|---|
| Wiener spectral | 0,033 | 0,036 | 0,041 | 0,038 | 0,029 |
| Kalman scalaire | 0,049 | 0,065 | 0,058 | 0,045 | 0,047 |
| Soustraction spectrale | 0,063 | 0,069 | 0,066 | 0,055 | 0,060 |
| Ondelettes dur / doux | 0,248 / 0,303 | 0,299 / 0,342 | 0,279 / 0,384 | 0,255 / 0,303 | 0,217 / 0,298 |
| Savitzky-Golay | 0,021 | 0,020 | 0,036 | 0,022 | 0,021 |
| LMS adaptatif | 0,510 | 0,583 | 1,172 | 0,866 | 0,445 |
| Système étape 1 | 0,129 | 0,111 | 0,369 | 0,224 | 0,123 |
| Système étapes 1+2 | 24,369 | 24,845 | 24,627 | 21,663 | 20,602 |
| Système 1+2+3 | 24,497 | 24,981 | 24,753 | 21,772 | 20,699 |

Le coût du système est dominé par l'étape 2 locale (Yule-Walker + résolution de
l'équation de Riccati discrète par segment, ordre 16). L'étape 3 ajoute
~0,1 ms/segment pour zéro gain.

### 4.6 Système contre meilleur classique seul

| Condition | Meilleur classique seul | Gain classique (dB) | Système (dB) | Écart (dB) | Le système bat-il ? |
|---|---|---|---|---|---|
| gauss_0db | Soustraction spectrale | +9,553 | +3,046 | −6,508 | non |
| gauss_5db | Soustraction spectrale | +7,777 | +3,075 | −4,701 | non |
| gauss_10db | Soustraction spectrale | +5,800 | +2,655 | −3,145 | non |
| impulsif | Soustraction spectrale | +7,912 | +13,862 | +5,950 | **oui** |
| mixte | Soustraction spectrale | +8,331 | +4,167 | −4,164 | non |

Autres comparaisons utiles (mêmes chiffres que 4.1) :
- Système vs **Wiener stationnaire** : gagne sur `mixte` (+4,167 vs +3,943) et
  `impulsif` ; perd sur `gauss_0db` (−1,831), `gauss_5db` (−0,589),
  `gauss_10db` (−0,482).
- Système vs **Savitzky-Golay** : gagne sur `gauss_5db` (+0,684), `gauss_10db`
  (+0,415), `mixte` (+1,770), `impulsif` ; perd sur `gauss_0db` (−0,257).
- **Ondelettes** : très faibles sur ce banc (−0,526 à +1,847 dB). Le signal
  utile (2 à 4 sinusoïdes) est concentré sur quelques raies ; un seuillage
  d'ondelettes à base large les atténue fortement. Le meilleur k sélectionné
  est souvent le plus petit de la grille (0,05), ce qui montre la limite de la
  méthode sur ce type de signal, pas un réglage fin.
- **LMS adaptatif** : bon à 0 dB (+1,918) mais devient négatif dès 5–10 dB
  (le prédicteur à un pas est trop bruité par l'observation) ; +0,404 sur mixte.

## 5. Interprétation et limites (honnêtes)

1. **Pourquoi la soustraction spectrale gagne presque partout** : les
   fréquences des sinusoïdes sont tirées au hasard à chaque segment. Les
   méthodes à filtre fixe (Wiener stationnaire, AR global) utilisent un
   spectre moyen qui étale les raies ; la soustraction spectrale travaille
   sur la magnitude FFT **du segment courant** et retire un spectre de bruit
   moyen calibré sur le train. Elle profite donc de la parcimonie fréquentielle
   par segment. Le système, avec son LPC local p=16, en capte une partie, mais
   moins bien.
2. **Biais favorable aux méthodes spectrales** : Wiener et soustraction
   spectrale utilisent la FFT du segment entier (non causal) et des
   statistiques de bruit mesurées sur le train de la **même condition**. Le
   système utilise aussi un r de bruit calibré par condition, et son étape 1
   ses seuils par condition. Les 5 conditions ont chacune leur calage : c'est
   un banc « type de bruit connu au calage », pas un débruiteur aveugle.
3. **Étape 3 rejetée** : le seuillage doux de l'erreur de prédiction AR ne
   bat jamais lambda = 0 sur validation. Il faudrait une autre forme de
   raffinement (voir §6) pour que l'étape 3 existe vraiment.
4. **Coût de l'étape 2 locale** : ~25 ms/segment contre 0,04–0,6 ms pour les
   classiques. Pour un usage temps réel ou gros volume, ce coût est
   rédhibitoire en l'état ; le mode global (AR du train) coûtait ~0,4 ms/segment
   mais donnait 1 à 1,5 dB de moins.
5. **Banc synthétique limité** : 1024 échantillons, sinusoïdes stationnaires,
   bruit blanc ou impulsions ; un seul type de transitoire par tirage ; pas de
   bruit coloré, pas de non-stationnarité, pas de signaux réels. Les
   conclusions ne se transposent pas directement à des signaux réels.
6. **Validation** : les hyperparamètres sont choisis sur 400 segments de
   validation par condition ; l'écart-type entre graines de test est très
   faible (< 0,1 dB), mais il ne mesure que la variabilité du jeu de test, pas
   l'incertitude du choix d'hyperparamètres.
7. **Non comparé** : pas de réseau neuronal dans ce chantier (volet fait par
   un autre chat), pas de RLS, pas de débruitage par poursuite d'atomes
   (matching pursuit), pas d'ondelettes db4/sym8 (seule l'ondelette à trous
   B3 spline a été implémentée, faute de PyWavelets installé).

## 6. Ce qui reste ouvert

- **Rendre l'étape 3 utile** : par exemple seuillage adaptatif des innovations
  de Kalman avec gain variable par segment, ou shrinkage spectral doux du
  résidu, ou re-filtrage Wiener guidé par l'erreur de prédiction.
- **Étape 2 plus performante et moins chère** : LPC local par RLS ou par
  poursuite de raies (estimée de fréquences du segment), filtre de Kalman à
  modèle sinusoïdal (harmonique) au lieu d'AR générique, ou pré-filtrage
  passe-bande adaptatif ; réduction du coût du DARE par segment
  (pré-calcul, ordre plus faible, ou approximation à gain fermé).
- **Un seul calage sans connaître le type de bruit** : détecter automatiquement
  la présence d'impulsions (test sur le MAD des résidus) et basculer les
  paramètres, au lieu de 5 calages séparés.
- **Comparer avec le volet neuronal** sur exactement ce banc et ces graines
  (mêmes JSON de test, mêmes métriques).
- **Tester sur signaux réels ou semi-réels** (EEG, audio, capteurs) et sur du
  bruit coloré / non stationnaire.

## 7. Reproductibilité

Depuis `agents/debruitage-algo/` :

```bash
python -m pytest -q tests
python scripts/executer.py              # ~8 min au total, ou --conditions une par une (~90 s)
python scripts/tableaux.py              # réécrit resume.json et affiche les tableaux
```

Dépendances : Python 3.12, numpy 2.5.5, scipy 1.18.1 (pas de PyWavelets).
Aucun poids, aucun corpus, aucun `__pycache__` n'est commité.
