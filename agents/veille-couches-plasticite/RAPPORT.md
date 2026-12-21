# Veille — couches expérimentales pour P.U.L.S.E. et la couche de reconnaissance

Date : 21/12/2026 (15 h 40 UTC, phase 1 ; 16 h 25 UTC, phase 2). Auteur : Buffy (chercheur Freebuff).
Branche : `freebuff/veille-couches-plasticite` (worktree `veille-couches-plasticite/`, basé sur
`origin/main` `de5fe94` puis commit `6f16e59`).
Aucun poids, aucun corpus, aucun `__pycache__` dans cette branche. Calculs : 1 thread CPU, un
processus, PC partagé avec la tranche d'entraînement lourde. Phase 1 : temps indicatifs mesurés
(comparaisons appariées). **Phase 2 : aucune mesure de temps machine** (les runs sont restés dans
la limite de 5 min par bras, sans chronométrer).

---

## 0. En bref — classement mis à jour après la phase 2

| Rg | Proposition | Preuve | Coût ajouté par pas | Gain observé / verdict |
|---|---|---|---|---|
| **1** | **Petit MoE épars en remplacement de l'adaptateur** (1 partagé + 12 experts fins, top-2) | **Mesurée** (banc synthétique, 5 graines) ; non testée sur P.U.L.S.E. | 59 404 p, **17 152 MACs/jeton** contre 66 112 p et **65 536** pour l'adaptateur dense → **÷ 3,82 MACs**, 10 % de params en moins | Exactitude pleine tête **0,8707 vs 0,8405** pour le dense (+0,030 ; 4/5 graines) et 0,8341 sans adaptateur (+0,037 ; 3/5). **Routage partiel** : 5–6 experts utilisés sur 12 (7 morts par graine), débit max 0,37, aucune spécialisation par tâche visible. **Retenu pour test sur P.U.L.S.E.** |
| **2** | **Calibration de confiance par température** (1 paramètre par tête ; variantes 2–3 params) | **Mesurée** (10 versions, 5 graines, normal + dur) | 1 paramètre, 0 calcul par pas ; seuil d'abstention ajusté sur un jeu séparé | ECE **0,299 → 0,040** (normal, ÷ 7,5) et **0,462 → 0,026** (dur, ÷ 18) ; à seuil visant 80 % de précision, précision acceptée **0,306 → 0,809** (normal) et **0 → 0,205** (dur). Mais **abstention reste 96,2 % (normal) / 99,5 % (dur)** : le refus devient fiable, pas la reconnaissance. **SRTS 10 scalaires : moins bon → écarté.** |
| **3** | **Tête à poids rapides en forme fermée** (ridge + features ReLU aléatoires gelées) | **Mesurée** : 6 tâches (phase 1) et **10 versions (phase 2)** | Features 48×192 + lecture 241×K ≈ **11,6 k MACs/jeton ≈ 2,5 % de l'adaptateur** ; pas d'Adam, mise à jour par résolution linéaire | 6 clés : 0,802 vs 0,816 (Adam 300 pas). **10 versions proches : 0,362 (normal) / 0,267 (dur)** contre MLP 0,447/0,303 et linéaire 0,318/0,249. Le 0,997 old/new **ne tient pas** ; reste une tête de secours rapide, pas la meilleure. |
| **4** | **SAE TopK post-hoc** pour les marques / features de reconnaissance | **Mesurée** (phase 1, 5 graines) | Encodeur 48→192 ≈ 9 408 p, ~9,2 k MACs/jeton (~2 % adaptateur) ; encodeur seul en inférence | Pureté-analogue **0,794 vs 0,762** (+0,032 ; 4/5), contraste **0,599 vs 0,469** (+0,129 ; 4/5) ; lecture concat ridge 0,780 vs 0,764, mais **sous la tête Adam 0,816** ; SAE seule perd (0,685). **Gain modeste, cible pureté.** |
| **5** | **Plasticité homéostatique par neurone** : resets SNR + AdaLin | **Mesurée** pour SNR : effet **nul** sur 6 tâches ; AdaLin non testé | SNR : 1 scalaire/neurone, 0 MAC ; AdaLin : +1 param/neurone (≤ 4 842 p) | Tâche 0,766 vs 0,768 ; routeur 0,371 vs 0,361 ; pureté 0,416 vs 0,430 ; **0 neurone mort** dans les deux bras. **Pas prioritaire** ; seulement sur flux longs (≥ 12 tâches). |

**Écartés après test en phase 2 :**
- **PKM comme adaptateur** : 0,668 (dot-product) / 0,756 (clés cosinus) contre 0,841 pour le dense,
  0/5 graines devant ; effondrement du routage (17 à 46 slots top-1 utilisés sur 1 024).
- **SRTS-BCe 10 scalaires** pour le refus : ECE correcte mais précision acceptée et couverture
  inférieures à la température simple à 1 paramètre.
- **PKM uniquement pour la table de clés de reconnaissance** : non testé comme tel ; la table
  produit reste un plan d'intégration, pas un résultat.

**Portée des mesures** : tout a été mesuré sur le **banc synthétique du sprint de reconnaissance**
(16 dimensions, 6 tâches, un étage caché de 64 neurones ; 10 versions proches pour la phase 2),
**pas sur le vrai P.U.L.S.E.** Les coûts P.U.L.S.E. sont des calculs de dimensions. Pour tenir dans
≤ 5 min et 1 thread, l'adaptateur dense de test fait 64→512→64 (66 112 p, 65 536 MACs/jeton) au lieu
de 48→4842→48 (469 722 p, 464 832 MACs/jeton) : le rapport de largeur est 8× au lieu de 101×. Les
paramètres totaux des bras sont proches (dense 66 112, MoE 59 404, PKM 72 800), ce qui rend la
comparaison des MACs actifs significative.

### Réponses directes aux 3 questions de la phase 2

1. **Hypothèse 2 (MoE ou PKM contre l'adaptateur dense)** : le **petit MoE** gagne **+3,0 points**
   d'exactitude (0,8707 vs 0,8405 ; 4/5 graines) avec **3,82× moins de MACs actifs par jeton** et
   10 % de paramètres en moins ; le routage top-2 tient (aucun expert n'écrase les autres) mais
   **7 experts sur 12 sont morts** et les tâches ne se spécialisent pas. Le **PKM échoue**
   (0,668/0,756 vs 0,841) avec effondrement sur quelques slots. Le dense 512 lui-même n'apporte que
   +0,0064 vs aucun adaptateur : le banc ne valide pas le choix d'une largeur dense.
2. **Tête à poids rapides sur 10 versions** : le 0,997 old/new **ne tient pas** ; avec 10 versions
   proches, la meilleure tête rapide (ridge + 512 ReLU aléatoires) obtient **0,362** (normal) et
   **0,267** (dur), contre **0,447** et **0,303** pour la tête MLP à 2 étages du sprint (elle-même
   loin d'être fiable). Elle dépasse le linéaire en normal, pas le MLP.
3. **Calibration post-hoc** : la température simple (1 paramètre) **corrige massivement la
   surconfiance** (ECE 0,299 → 0,040 normal ; 0,462 → 0,026 dur) et rend le seuil d'abstention
   réellement fiable : la précision acceptée au seuil visant 80 % passe de 0,306 à 0,809 en normal
   (et de 0 à 0,205 en dur). Mais comme les versions restent mal séparées, l'abstention reste
   **96,2 %** (normal) et **99,5 %** (dur) : on n'accepte qu'un petit sous-ensemble (~1–4 %), avec
   une précision conforme à la cible. La version SRTS à 10 scalaires n'améliore pas ce compromis.

---

## 1. Cadre, lectures et méthode

### 1.1 Contexte lu dans le dépôt

- `sprint-reconnaissance/RAPPORT.md` (commit initial `134fe92`) : clé `symbole + chiffre de session`
  avec tête de reconnaissance : clé seule 0,816 (paire 01 : 0,536) contre routeur 0,361 ; la mise à
  jour des voisins n'aide pas ; pureté des marques ≈ 0,43 ; le chiffre de session entre en collision
  quand il est dérivé de la session (corrigé en compteur cumulatif).
- Suivi 1 local `ce9982f`/`6dfa134` (worktree `sprint-reconnaissance`, **non poussé au moment de la
  rédaction**) : marquages affinés (top4, contrast4, weighted8) ≤ baseline all8 ; fusion apprise
  scalaire 0,760 / linéaire 0,802 < clé seule 0,816 ; 10 versions : reconnaissance 0,33 (clé
  cumulée) ; banc dur : clé seule 0,669, routeur 0,265, pureté all8 0,315.
- Suivi 2 local `ce9982f` : sur 10 versions, seule une **tête MLP à 2 étages sur le caché** améliore
  (0,464 ± 0,027 normal ; 0,332 ± 0,049 dur) contre linéaire 0,330/0,264 ; entrée brute et kNN
  d'empreintes ≈ hasard ; **porte de confiance** : abstention 0,3 % sur les tâches (aucun gain),
  97,8–100 % sur les versions pour viser 80 % de précision. Conclusion : la clé distincte ne rend
  pas les versions séparables dans le caché.
- `neurones-routeur` (RESULTS_V3) : routeur 50 voisins, gains de proximité 25 % ; référence du
  routage.
- `assemblage-v4` : tête spécialiste gated ≈ 0,0045 bpc pour un coût de 0,0013–0,0023 bpc ; déjà
  testée, à ne pas reproposer telle quelle.
- `assemblage-v7` / `v7-propre` : `d_mlp384` (642 978 p) retenu ; module clé seul neutre ; `CE_key`
  coûte ≈ 0,0022–0,0036 bpc ; largeur 512 non concluante ; pont mémoire Titans neutre (gate 0).
- `CONCEPTION` (systeme-deux-phases) : décomposition des 605 538 paramètres de P.U.L.S.E. —
  **adaptateur 469 722 p = 77,57 %** (`ResidualAdapter(48, 4842)`, soit 48→4842→48),
  embeddings 49 152, memory 18 772, ctm+readout 57 569, refine 10 226, norm 96 ; **0,454 s/pas**
  en 1 thread sur le socle réel.
- Code lu : `socle-e1/agents/socle-e1/pulse/model.py` (`PULSE`, `ResidualAdapter`, sortie
  zéro-initialisée, GELU) ; `repo/agents/assemblage-v7/src/v7_model.py` (`PulseV7`, `DenseBridgeMLP`,
  `KeyBridge` importé de `v3_model.py`) et `v3_model.py` (`KeyBridge` : 260 clés apprises, `q`,
  `out`, gate scalaire zéro-init, softmax d'attention, `task_mask`).
- Déjà échoué et non reproposé : raffineur de profondeur, tête spécialiste, mémoires neutres,
  SG-JEPA ; plus, côté sprint : marquages affinés, fusion apprise, kNN d'empreintes, porte de
  confiance naïve, chiffre de session avec collision.

### 1.2 Phase 1 — prototypes et validation du banc

Fichiers dans `code/` : `bench.py`, `recon.py`, `run_sprint.py` sont des **copies** du banc
`sprint-reconnaissance` (commit `6dfa134`), créditées comme telles ; `proto.py` est le prototype de
la phase 1. Les mesures sont dans `mesures/proto_{faast,sae,snr}.json`.

- 5 graines (0–4), mêmes tâches synthétiques, même réseau 64 neurones, même protocole séquentiel à
  6 tâches que le sprint (règle `align_act`, workspace, gel des colonnes).
- 1 thread (`OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `torch.set_num_threads(1)`), `python -B`.
- Durée totale mesurée : **2 min 29 s** (faast 47,3 s ; sae 40,3 s ; snr 54,7 s), chaque expérience
  < 5 min.
- Contrôle de fidélité : mon bras de référence Adam 300 pas sur le caché retrouve **0,8156** de
  clé-tâche (5 graines) contre **0,816** pour `key_only` du suivi 1 → la copie du banc est fidèle.
- Métrique de « pureté-analogue » du proto SAE (différente de la pureté 0,43 du sprint, **ne pas
  comparer directement**) : pour chaque tâche, on sélectionne le top-8 des features sur
  l'entraînement (par moyenne, ou par contraste avec la moyenne des autres tâches), puis on compte
  la part des entrées test dont la feature la plus active appartient à ce top-8. Contrôle et SAE
  sont mesurés avec exactement la même règle.

### 1.3 Phase 2 — nouveaux prototypes, protocoles et validations

- **Adaptateur (`code/adapter_exp.py`, `--arm ctrl|dense|moe|pkm|pkm_cos`)** : réseau `AdapterNet`
  héritant de `ReconNet`, avec un bloc résiduel `h → h + adapter(h)` inséré avant la tête de sortie
  (même emplacement que l'adaptateur final de P.U.L.S.E. avant `head(norm(h))`). Mêmes graines
  (0–4), mêmes 6 tâches, même initialisation de base (le générateur est consommé avant celle de
  l'adaptateur), même ordre de données, même budget : 150 pas par tâche (`align_act`, workspace 8,
  Adam lr 3e-3, batch 64) + 150 pas de nettoyage des têtes de sortie par tâche (adaptateur gelé
  pendant ce nettoyage, comme les autres paramètres hors tête). Aucun gradient de l'adaptateur
  n'est masqué par le workspace : l'adaptateur est global, comme dans P.U.L.S.E. Un processus par
  bras, 1 thread. Mesures : `mesures/plateau_adapter_*.json`.
  - Bras : `ctrl` (aucun adaptateur), `dense` (64→512→64, GELU, sortie zéro-init, 66 112 p),
    `moe` (expert partagé 64→64→64 + 12 experts 64→32→64, top-2, perte d'équilibrage 0,01, sortie
    zéro-init, 59 404 p), `pkm` (clés-produits 32×32 = 1 024 slots de valeurs 64-d, clés point,
    top-8, projection de sortie 64→64, 72 800 p), `pkm_cos` (même chose avec clés cosinus
    normalisées et échelle apprenable, 72 801 p).
  - Métrique principale : `task_acc_full` = exactitude de classification sur les 6 tâches en
    utilisant `hidden + adapter` puis la tranche de sortie de la tâche. (La métrique historique
    `task_accuracy` du banc, restreinte aux neurones marqués + voisins, ignore l'adaptateur : elle
    n'est **pas** comparable entre bras avec adaptateur et est seulement conservée dans les JSON.)
  - Validation : le bras `ctrl` redonne exactement la référence du banc (`task_acc` marquée
    0,7677, routeur 0,3608, pureté 0,4301, identiques au bras contrôle de `proto_snr`).
  - MACs par jeton : comptés analytiquement sur les multiplications-additions de l'adaptateur
    (biais exclus) ; vérifiés par les tests (`tests/test_plateau.py`).
- **10 versions et calibration (`code/versions_calib_exp.py`, `code/versions_lib.py`)** :
  `versions_lib.py` est une **copie** du suivi 2 du sprint (`ce9982f`), créditée ; le protocole est
  identique : tâche 0 ré-entraînée séquentiellement sur 10 versions (translations 0 à 2,25),
  instantanés des activations cachées 64-d, 128 exemples d'entraînement et 96 de test par version,
  hasard 0,10 ; banc normal (`build_tasks`) et banc dur (`build_hard_tasks`). 5 graines (0–4).
  - Partie têtes : entraînement sur les 128 exemples/version, 350 pas d'Adam (lr 1e-2, batch 128)
    pour `linear_hidden` et `mlp_hidden` (64→64 ReLU→10), comme `eval_heads` du sprint ; en plus,
    `ridge_hidden`, `ridge_rff256` et `ridge_rff512` en forme fermée (λ choisi sur 1/4 des lignes
    d'entraînement, grille 0,01–0,1–1–10, refit sur tout ; générateur `seed+404`).
  - Partie calibration : tête entraînée sur les **64 premiers** exemples/version, calibrée sur les
    64 restants, testée sur les 96 de test (même découpage que `head_logits` du sprint). Méthodes :
    `raw` (softmax brut), `temp_global` (1 température par NLL sur calibration), `temp_norm` et
    `temp_margin` (3 températures par tercile de norme L2 du caché ou de marge top-1−top-2),
    `platt_global` (2 scalaires), `risk_platt10` (10 scalaires inspirés de SRTS, pas le code
    officiel : modèle de risque logistique à 3 signaux [norme, marge, entropie] → 3 classes de
    risque → Platt par classe). Seuil d'abstention choisi sur la calibration pour viser une
    précision acceptée de 0,50/0,80/0,95 (même règle que `gated_by_precision`).
  - Validation : nos graines 0–2 redonnent exactement les moyennes du suivi 2 — normal : linéaire
    (0,340+0,275+0,374)/3 = 0,330, MLP (0,474+0,433+0,483)/3 = 0,464 ; dur : linéaire 0,264, MLP
    0,332. La porte `raw` redonne `gated_by_precision` au bit près (`raw_gate_matches_sprint=True`
    sur les 10 couples graine × banc). Mesures : `mesures/plateau_versions_{normal,hard}.json`.
- **Agrégation** : `code/aggregate_plateau.py` → `mesures/synthese_plateau.json`.
- **Tests** : `python -B -m pytest tests -q -p no:cacheprovider` → **7 passed** (formes, init
  zéro, gradients, routage MoE, factorisation PKM et bijection des clés, boucle d'entraînement
  gelée, tête ridge/RFF, métriques ECE/AUROC/température/porte).
- Aucune mesure de temps machine n'est enregistrée dans les JSON de phase 2.

### 1.4 Limites communes

Banc synthétique (16-d, 6 tâches, 64 neurones, 5 graines), pas le vrai P.U.L.S.E. ; l'adaptateur de
test est réduit à 512 unités cachées (au lieu de 4 842) pour tenir dans ≤ 5 min ; la version
« old/new » de la phase 1 n'utilisait que 2 versions, la phase 2 teste 10 versions mais toujours
des instantanés d'activations, pas un flux en ligne ; les tailles acceptées par les portes de
calibration sont petites (≤ 4 % des 960 exemples de test) ; les intégrations P.U.L.S.E. sont des
plans de branchement argumentés, non exécutés.

---

## 2. Proposition 1 — Tête de reconnaissance à poids rapides en forme fermée (FAAST + ReLU aléatoires)

### Source

- **FAAST** — *FAAST: Foldable, Adjustable, Accurate, and Scalable Test-Time Training*, Guangsheng
  Bao et al., mai 2026, **arXiv:2605.04651**, <https://arxiv.org/abs/2605.04651>. Code **MIT** :
  <https://github.com/baoguangsheng/faast> ; poids : `gshbao/faast-*` sur Hugging Face.
  L'auteur rapporte : adaptation qui égale ou dépasse la rétropropagation complète sur 10 tâches,
  > 90 % de temps d'adaptation en moins, jusqu'à 95 % de mémoire en moins, inférence en temps
  constant. **Non reproduit depuis le dépôt officiel** : le principe (poids rapides en forme
  fermée) est réimplémenté ici (`code/proto.py`, `code/versions_calib_exp.py`).
- Contexte poids rapides / mémoires : Titans, **arXiv:2501.00663** (code non officiel
  `lucidrains/titans-pytorch`, MIT) ; déjà testé dans le socle comme pont mémoire neutre — non
  reproposé ici en tant que module de séquence.

### Idée (3 lignes)

Au lieu d'entraîner une tête de reconnaissance par 250–350 pas d'Adam à chaque nouvelle version,
on calcule directement une lecture linéaire en forme fermée `W = (XᵀX + λI)⁻¹ XᵀY` sur des features
gelées `φ(h) = [h, ReLU(h W_r)]` (W_r aléatoire fixe, 4× ou 8× plus large). Seuls `(μ, σ, W)` ou la
matrice cumulée `A = XᵀX`, `B = XᵀY` sont conservés : les exemples peuvent être jetés. La clé de
version reste `(symbole, compteur cumulatif)`.

### Pourquoi cela peut augmenter la reconnaissance

- La mise à jour d'une version devient une résolution de système de taille 241 (ou 2×2 pour deux
  versions) au lieu d'une boucle de rétropropagation : on peut réidentifier une version sans
  optimiseur, sans conserver les exemples.
- Les features ReLU aléatoires apportent la non-linéarité qui manque au linéaire : sur le caché
  64-d, elles rattrapent presque la tête Adam sur 6 clés (0,802 vs 0,816) et **séparent parfaitement
  old/new** (0,997 vs 0,759). Mais la phase 2 montre que ce résultat ne se généralise pas à 10
  versions proches (voir ci-dessous).
- Pour la couche de reconnaissance de Timothée, c'est un **remplaçant direct de la tête de clé**
  (et non de la clé elle-même) : clé = symbole + version, tête = poids rapides recalculés à chaque
  version.

### Coût estimé

- Banc (64-d caché, 6 clés) : Adam 300 pas = **0,444 s** ; ridge pur = **0,0187 s** (~24× moins) ;
  ridge + ReLU aléatoires (64→256, φ de 321 dims) ≈ **0,105–0,166 s** (≈ 0,115 s moyen, ~4× moins).
  0 poids sauvegardé pendant le fit hors `μ, σ, W`.
- P.U.L.S.E. (h de 48-d au point `KeyBridge`) : `W_r` fixe 48×192 = 9 216 params non entraînables
  (~37 Ko) ; φ de dimension 240 ; lecture 241×K (K = nombre de clés ; K = 10 → 2 410 scalaires,
  ~10 Ko). MACs/jeton : 48×192 + 240×10 = **11 616** ≈ 2,5 % des 464 832 MACs de l'adaptateur.
  Mise à jour d'une version sur N = 128 exemples : 128×48×192 ≈ 1,2 M MACs + résolution 241×241
  (~4,7 M FLOPs) → quelques ms à ~0,1 s sur 1 thread. Mémoire d'état en ligne : `A` 241×241
  (58 081 scalaires, ~232 Ko) + `B` 241×K ; ou de simples prototypes par clé (~10 Ko).
- **Total : multiplicateur du pas ≈ 1,01–1,02**, hors coût d'une éventuelle passe de collecte de
  128 exemples par version.

### Intégration concrète

- **Socle P.U.L.S.E.** : ne pas toucher au backbone. Dans `base`, l'adaptateur final reste en place
  (`if self.base.adapter is not None: h = h + self.base.adapter(h)` dans `PulseV7.forward`).
  La tête rapide se branche sur le même `h` 48-d que `KeyBridge` reçoit dans `PulseV7.forward`
  (après `emb` + `base.memory`), ou en sortie de `base.norm` si l'on veut capter l'état le plus
  final. Rien n'est entraîné par rétropropagation : `W_r` est un buffer fixe, seul `W_fast` est
  calculé.
- **Couche de reconnaissance** : dans `PulseV7.forward`, remplacer/compléter
  `r_key, task_probs, key_task_logits = self.key(h)` par
  `φ = torch.cat([h, F.relu(h @ self.fast.W_r)], -1)` (48+192 = 240 dims) puis
  `logits = (φ - μ)/σ · W_fast` (avec biais). `KeyBridge` existant (260 clés, gate zéro-init)
  peut rester en parallèle pour ne rien casser ; sa `gate` part de 0. Pour la clé de version, garder
  le compteur cumulatif `total_mods` (aucune collision observée sur 5 graines dans le proto ; le
  chiffre de session, lui, collisionnait). Mise à jour : accumuler `A += XᵀX`, `B += XᵀY` à chaque
  version (ou refit sur un tampon de 128 exemples), choisir λ sur 25 % des lignes, puis
  `solve(A, B)`. Ne pas réintroduire `CE_key` en perte pleine sans vérifier : en v7 il coûte
  0,0022–0,0036 bpc ; utiliser la tête en post-hoc ou avec un poids très faible / gate.

### Risques

- **Séparabilité des versions** : mesuré en phase 2 — sur 10 versions proches, la tête rapide
  plafonne à 0,362 (normal) / 0,267 (dur), sous la tête MLP (0,447 / 0,303) et loin du 0,997
  old/new. Les features aléatoires ne créent pas d'information.
- Nécessite des **étiquettes** (clé de la version courante) et un petit jeu de validation pour λ.
- Aucun gradient vers le backbone : la tête ne pousse pas le modèle à rendre les versions
  séparables (contrairement à `CE_key`, qui a un coût bpc).
- Si le caché ne dérive pas entre versions (modèle qui n'apprend presque rien, ou gel), la
  séparation old/new s'effondre.
- La lecture est sur `h` 48-d dans P.U.L.S.E. (le banc testait 64-d) et après un autre point de
  coupe : à re-valider sur le vrai modèle.
- `ridge_fit_select` choisit λ sur un quart déterministe des lignes d'entraînement (risque de fuite
  faible mais réel : ces lignes servent aussi au refit final).

### Test phase 1 ≤ 5 min (exécuté, 47,3 s, 5 graines, 1 thread)

Protocole : banc du sprint, 6 tâches, 256 exemples d'entraînement par tâche, 3 bras appariés
(Adam 300 pas ; ridge ; ridge + ReLU aléatoires 256 gelées, graine `seed+404`), mêmes graines 0–4,
mêmes tâches, évaluation sur les tests de tâches et sur old/new (T1 ré-entraînée décalée, 128
exemples/version, tête Adam 250 pas vs ridge vs ridge+ReLU).

| Bras | Clé tâche (6) | Paire 01 | Version old/new | Temps moyen |
|---|---|---|---|---|
| Adam 300 pas (référence) | **0,8156** | 0,5363 | 0,7586 (250 pas) | 0,444 s |
| Ridge forme fermée | 0,7642 | 0,4988 | 0,8008 | **0,0187 s** |
| Ridge + ReLU aléatoires gelées | 0,8020 | 0,4969 | **0,9969** | ≈ 0,115 s |

- Clé tâche : ridge + ReLU reste **0,0136 sous Adam** (0/5 graines devant) ; ridge pur 0,051 sous
  Adam (0/5).
- Version old/new : ridge + ReLU gagne **5/5 graines** (+0,238 ; min 0,988).
- 0 collision old/new sur 5 graines (clé = symbole + compteur cumulatif).

### Retest phase 2 — 10 versions proches (5 graines, 1 thread, sans mesure de temps)

Protocole exact du suivi 2 du sprint (têtes entraînées sur 128 exemples/version, test sur 96,
hasard 0,10). Validation : nos 3 premières graines redonnent 0,330 / 0,464 (normal) et 0,264 /
0,332 (dur), comme le suivi 2.

| Tête (entraînée sur 128 ex./version) | Normal (10 versions) | Dur (10 versions) | Erreur abs. moy. (normal / dur) |
|---|---|---|---|
| `linear_hidden` (Adam 350) | 0,3177 ± 0,0391 | 0,2487 ± 0,0351 | 1,57 / 1,94 |
| `mlp_hidden` (64→64→10, Adam 350) — **meilleure** | **0,4465 ± 0,0311** | **0,3033 ± 0,0539** | 0,93 / 1,50 |
| `ridge_hidden` (forme fermée) | 0,3229 ± 0,0148 | 0,2831 ± 0,0370 | 1,57 / 1,84 |
| `ridge_rff256` (64 + 256 ReLU gelées) | 0,3523 ± 0,0127 | 0,2771 ± 0,0301 | 1,41 / 1,85 |
| `ridge_rff512` (64 + 512 ReLU gelées) | 0,3621 ± 0,0045 | 0,2665 ± 0,0307 | 1,38 / 1,87 |

- Normal : MLP − RFF512 = **+0,0844** (5/5 graines >) ; RFF512 − ridge = +0,0392 (5/5) ;
  MLP − linéaire = +0,1288 (5/5).
- Dur : MLP − RFF512 = **+0,0369** (4/5 graines >) ; RFF512 − ridge = −0,0167 (2/5 ; le RFF fait
  moins bien que le ridge pur en dur).
- **Verdict** : le 0,997 ne tient pas sur 10 versions proches. La tête rapide reste utile comme
  **tête de secours sans Adam** (elle dépasse le linéaire en normal, coût de mise à jour
  négligeable) ; pour la reconnaissance fiable de versions, la tête MLP à 2 étages reste la
  référence (et plafonne elle-même à ~0,45/0,30). Le plafond vient du caché, pas de la tête.

Reproduire :

```bash
cd agents/veille-couches-plasticite/code
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
python -B proto.py --exp faast --seeds 0 1 2 3 4 --out ../mesures          # phase 1, 6 clés + old/new
python -B versions_calib_exp.py --bench normal --seeds 0 1 2 3 4 --out ../mesures
python -B versions_calib_exp.py --bench hard --seeds 0 1 2 3 4 --out ../mesures
```

---

## 3. Proposition 2 — Petit MoE épars pour remplacer l'adaptateur (mesuré) ; PKM écarté

### Sources (liens réels vérifiés)

- **Product-Key Memory (PKM)** — Lample et al., 2019, **arXiv:1907.05242**,
  <https://arxiv.org/abs/1907.05242> (clés-produits, accès O(√N)).
- **Memory Layers at Scale** — Berges et al. (Meta), **arXiv:2412.09764**,
  <https://arxiv.org/abs/2412.09764> ; code officiel <https://github.com/facebookresearch/memory>.
  Rapporte : une couche mémoire clé-valeur entraînable dépasse des modèles denses à > 2× calcul et
  des MoE à calcul/params égaux, les gains étant concentrés sur les connaissances factuelles, sans
  augmentation des FLOPs par jeton.
- **PEER** — He (Google DeepMind), **arXiv:2407.04153**, <https://arxiv.org/abs/2407.04153> :
  retrieval par clés-produits sur des millions de tout petits experts (top-k). **Pas de code
  officiel trouvé** ; implémentation tierce `huyphan168/PEER` (incomplète).
- **DeepSeekMoE** — Dai et al., **arXiv:2401.06066** (ACL 2024), <https://arxiv.org/abs/2401.06066> ;
  code officiel <https://github.com/deepseek-ai/DeepSeek-MoE>. Experts fins + experts partagés ;
  l'article rapporte qu'un modèle de 16B atteint un modèle dense de 7B avec ≈ 40 % du calcul.
- **Fast-weight Product Key Memory (FwPKM)** — Zhao & Jones, **arXiv:2601.00671**,
  <https://arxiv.org/abs/2601.00671> (mise à jour par gradient de slots épars, type test-time
  training, contexte 4K→128K sur Needle-in-a-Haystack). **Aucun code trouvé.** Piste hybride
  P1+P2, non testée.
- **FWEM** — *Fast Weight External Memory*, **arXiv:2612.27029** ; code
  <https://github.com/sdkyuanpanda/FWEM>. Mémoire externe à poids rapides ; à surveiller.

### Idée (3 lignes)

Remplacer l'adaptateur dense final 48→4842→48 (469 722 p, 77,57 % des paramètres de P.U.L.S.E.) par
un **petit MoE fin** : un expert partagé (toujours actif) + des experts minuscules routés top-2.
Nous testons 1 partagé (64→64→64) + 12 experts (64→32→64), top-2, avec perte d'équilibrage.
La variante **PKM** (mémoire à clés-produits, 32×32 = 1 024 slots, top-8) a aussi été testée et
est **écartée** comme adaptateur (résultats ci-dessous) ; elle reste un plan possible pour une
table de clés de reconnaissance. La sortie est ajoutée en résidu, sortie zéro-initialisée comme
`ResidualAdapter`.

### Pourquoi cela peut augmenter l'intelligence / la reconnaissance

- L'adaptateur est le plus gros poste de paramètres et de MACs du modèle : le rendre épars libère
  du budget pour une meilleure capacité (ou un pas plus rapide), sans toucher au reste.
- Pour un MoE, DeepSeekMoE montre que la spécialisation fine + un expert partagé évite le gaspillage
  de paramètres des experts larges ; sur le banc, l'expert partagé garde un chemin dense commun.
- Une mémoire à clés-produits stocke des associations (contexte → valeur) avec O(√N) comparaisons ;
  pour la reconnaissance, les clés `(symbole, version)` deviennent des paires d'indices dans deux
  codebooks, sans collision tant que le nombre de paires < m² (1 024 pour m=32).

### Coût mesuré (banc) et calculé (P.U.L.S.E.)

| Bloc (banc 64-d) | Params | MACs / jeton | MACs vs dense | Mémoire fp32 |
|---|---|---|---|---|
| `ctrl` (aucun adaptateur) | 0 | 0 | — | — |
| `dense` 64→512→64 (GELU, sortie zéro-init) | 66 112 | **65 536** | 1× | ≈ 0,26 Mo |
| `moe` partagé 64→64→64 + 12 experts 64→32→64, top-2, porte 64→12 | **59 404** | **17 152** | **÷ 3,82** | ≈ 0,24 Mo |
| `pkm` 32×32 slots × 64, clés point, top-8, proj. sortie 64→64 | 72 800 | 7 680 | ÷ 8,53 | ≈ 0,29 Mo |
| `pkm_cos` idem avec clés cosinus + échelle apprenable | 72 801 | 7 680 | ÷ 8,53 | ≈ 0,29 Mo |

- Ces nombres sont **mesurés/comptés sur le banc** (params = somme des tenseurs, MACs = formule de
  la couche, biais exclus) ; P.U.L.S.E. avec l'adaptateur réel 48→4842→48 aurait 464 832 MACs et
  469 722 p pour le dense, et le même MoE transposé à d=48 (partagé 48→64→48 + 12 experts
  48→32→48, top-2) ferait ~12,9 k MACs et ~44,7 k p (÷ ~36 MACs).
- Pour tenir dans ≤ 5 min / 1 thread, la largeur dense testée est **512 (8× le caché)** au lieu de
  4 842 (101×) : les valeurs absolues d'exactitude ne sont pas transposables à P.U.L.S.E., mais
  les paramètres totaux des bras sont proches, ce qui rend la comparaison des MACs actifs et du
  routage pertinente.
- **Temps réel sur CPU** : non mesuré en phase 2 (consigne). Le surcoût PyTorch des petites
  opérations et des boucles d'experts reste à mesurer sur P.U.L.S.E. ; il peut réduire, voire
  annuler, le gain de MACs.

### Intégration concrète

- **Socle** : dans `socle-e1/agents/socle-e1/pulse/model.py`, `PULSE.forward` applique
  `h = h + self.adapter(h)` ; dans `agents/assemblage-v7/src/v7_model.py`, `PulseV7.forward`
  applique `h = h + self.base.adapter(h)` en fin de bloc, juste avant `base.head(base.norm(h))`.
  Remplacer cet appel par `h = h + self.bridge(h)` (mettre `base.adapter = None` ou
  `adapter_hidden=0` pour ne pas compter deux fois les paramètres). Tenseurs (P.U.L.S.E., d=48) :
  - `bridge.norm = LayerNorm(48)`, `bridge.gate = Linear(48, E)` (E = 4 à 12 ; le banc suggère
    que 4–6 experts actifs suffisent), `bridge.shared = Sequential(Linear(48,64), GELU,
    Linear(64,48))`, `bridge.experts[k] = Sequential(Linear(48,32), GELU, Linear(32,48))`.
    Sortie zéro-initialisée sur les dernières couches linéaires (comme `ResidualAdapter`), ou
    porte vectorielle initialisée à 0,1 (comme `DenseBridgeMLP.gate`). Entrée `h` de forme
    (B, L, 48) aplatie en (B·L, 48). Sortie (B, L, 48).
  - Entraînement : garder le protocole v7 (base gelée puis dégel, ou ordre B), perte LM + perte
    auxiliaire d'équilibrage (importance × charge, style Switch/DeepSeekMoE) et `z-loss` sur les
    logits de porte ; surveiller `experts morts`, charge max par expert et norme de sortie.
  - **Leçon du banc** : avec 12 experts, 7 sont morts dans chaque graine et les 6 tâches routent
    vers le même sous-ensemble de 5 experts ; commencer petit (4–6 experts), ou renforcer la perte
    d'équilibrage / ajouter du bruit de routage.
- **Couche de reconnaissance (plan non testé)** : table PKM `recon.K1, K2 ∈ R^{32×16}`,
  `V ∈ R^{1024×48}`, requête `W_q: 48→32` coupée en deux moitiés de 16 ; score
  `s_ij = q1·K1[i] + q2·K2[j]`, top-k (k=8). Pour une clé `(symbole, version)`,
  `id = idx_symbole × 32 + version`, `i = id // 32`, `j = id % 32` : bijection sans collision
  jusqu'à 1 024 paires (m=32). Le lookup coûte ~2 k MACs/jeton. Vu l'échec du PKM comme adaptateur,
  cette table ne doit être essayée que sur un vrai besoin de mémoire (beaucoup de clés), pas pour
  remplacer la tête de clé actuelle ; `CE_key` coûte 0,0022–0,0036 bpc en v7.

### Risques

- **Effondrement du routage (observé)** : 7/12 experts morts sur le banc, débit max 0,33–0,41,
  aucune spécialisation par tâche visible (toutes les tâches routent vers les mêmes 5 experts) ;
  la perte d'équilibrage 0,01 n'a pas suffi à répartir la charge.
- **Chute de capacité** : l'adaptateur 4842 réel est bien plus large que le dense 512 testé ; un
  MoE de ~60 k paramètres sur P.U.L.S.E. peut dégrader le bpc. Le test doit comparer à pas égaux
  et à même budget d'optimisation, pas seulement au coût.
- **PKM** : effondrement observé (17–46 slots top-1 utilisés sur 1 024 ; exactitude 0,668–0,756) ;
  surcoût de `gather` CPU ; code PEER non officiel/incomplet, FwPKM sans code.
- **Dérive** : la table de valeurs ou les experts doivent suivre si le backbone continue
  d'apprendre.
- **Extrapolation** : les résultats de Memory Layers/PEER/DeepSeekMoE sont à des échelles
  (millions à milliards de paramètres) sans garantie à 605 k ; le dense 512 lui-même n'apporte que
  +0,0064 vs aucun adaptateur sur ce banc.

### Test phase 2 ≤ 5 min par bras (exécuté, 5 graines, 1 thread, sans mesure de temps)

Protocole : `code/adapter_exp.py`, banc 6 tâches, caché 64, graines 0–4, 150 pas/tâche + 150 pas de
nettoyage des têtes, Adam lr 3e-3, batch 64. Métrique `full` = exactitude de classification des
6 tâches via `hidden + adapter` et la tranche de sortie de la tâche.

| Bras | Exactitude full (moy. ± écart-type) | Paire 01 full | Routeur (base) | Pureté (base) | Params | MACs/jeton |
|---|---|---|---|---|---|---|
| `ctrl` (sans adaptateur) | 0,8341 ± 0,0444 | 0,984 | 0,361 | 0,430 | 0 | 0 |
| `dense` 64→512→64 | 0,8405 ± 0,0312 | 0,858 | 0,366 | 0,394 | 66 112 | 65 536 |
| **`moe`** (partagé + 12 experts, top-2) | **0,8707 ± 0,0217** | 0,861 | 0,397 | 0,406 | 59 404 | **17 152** |
| `pkm` (clés point) | 0,6681 ± 0,0493 | 0,698 | 0,394 | 0,429 | 72 800 | 7 680 |
| `pkm_cos` (clés cosinus) | 0,7562 ± 0,0520 | 0,868 | 0,347 | 0,342 | 72 801 | 7 680 |

Écarts appariés sur l'exactitude full (même graine) :

| Comparaison | Écart moyen | Graines où le premier gagne |
|---|---|---|
| `moe` − `dense` | **+0,0302** | **4/5** |
| `moe` − `ctrl` | +0,0366 | 3/5 |
| `dense` − `ctrl` | +0,0064 | 2/5 |
| `pkm` − `dense` | **−0,1724** | 0/5 |
| `pkm_cos` − `dense` | **−0,0842** | 0/5 |

- **MoE** : 4/5 graines au-dessus du dense (+0,030 en moyenne ; écarts par graine : +0,040,
  −0,004, +0,035, +0,001, +0,080). Moins de paramètres (59 404 vs 66 112, −10 %) et **3,82× moins
  de MACs actifs par jeton**. Le routage top-2 fonctionne (pas d'effondrement sur un seul expert :
  charge max 0,33–0,41, entropie normalisée 0,84) mais **7 experts sur 12 sont morts dans chaque
  graine** (5–6 utilisés) ; sur la graine 0, les 6 tâches routent vers les mêmes experts 3, 4, 9,
  10, 11 dans des proportions proches → **pas de spécialisation par tâche**.
- **PKM** : échec net. En clés point, 7 à 29 slots top-1 utilisés sur 1 024 (moyenne 17,4), débit
  max 0,25, entropie 0,32 ; exactitude 0,668. En clés cosinus, 25 à 62 slots top-1 (moyenne 46),
  exactitude 0,756 : mieux, mais toujours **−0,084 sous le dense** et 0/5 graines devant.
- **Dense** : n'apporte que +0,0064 vs aucun adaptateur (2/5 graines devant) et dégrade la paire
  proche (0,984 → 0,858) ; sur ce banc, un adaptateur dense de largeur 512 n'est pas un bon
  investissement. La paire 01 et le routeur/pureté sont secondaires (le routeur est calculé sur le
  caché de base, avant l'adaptateur).
- **Verdict** : l'hypothèse « un petit MoE épars remplace l'adaptateur dense » est **soutenue sur
  ce banc** (+3 points d'exactitude à 3,8× moins de MACs), mais le routage n'est pas propre
  (7/12 experts morts, pas de spécialisation) et le résultat n'est **pas testé sur P.U.L.S.E.**
  Le PKM comme adaptateur est **rejeté**. Prochain test (non exécuté, ≤ 5 min, 1 thread) : sur les
  checkpoints de base v7, après la fin de la tranche lourde, geler la base et entraîner le pont
  (`DenseBridgeMLP(48,384)` vs MoE 48→partagé 64 + 4–6 experts 32, top-2) 64–100 pas × 3 graines,
  comparer bpc de validation, MACs actifs et charge des experts.

Reproduire :

```bash
cd agents/veille-couches-plasticite/code
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
for arm in ctrl dense moe pkm pkm_cos; do
  python -B adapter_exp.py --arm "$arm" --seeds 0 1 2 3 4 --out ../mesures
done
python -B aggregate_plateau.py
```

---

## 4. Proposition 3 — SAE TopK post-hoc comme couche de features pour marques et clé

### Sources (liens réels vérifiés)

- **Sparse Autoencoders Find Highly Interpretable Features in Language Models** — Cunningham,
  Ewart, Riggs, Huben, Sharkey, ICLR 2024, **arXiv:2309.08600**,
  <https://arxiv.org/abs/2309.08600> (sept. 2023, v3 oct. 2023).
- **JumpReLU SAEs** — Rajamanoharan et al. (DeepMind), **arXiv:2407.14435**,
  <https://arxiv.org/abs/2407.14435>.
- **Gemma Scope** — Lieberum et al. (DeepMind), **arXiv:2408.05147**,
  <https://arxiv.org/abs/2408.05147> ; SAE sur Hugging Face.
- **SAELens** (bibliothèque d'entraînement/chargement de SAE, architectures TopK et JumpReLU) :
  <https://github.com/decoderesearch/SAELens>.
- **Risque documenté — absorption de features** : Chanin et al., *A is for Absorption*, NeurIPS
  2025 (Oral), **arXiv:2409.14507**, <https://arxiv.org/abs/2409.14507> (les features hiérarchiques
  peuvent s'absorber et masquer des features plus fines).

### Idée (3 lignes)

Entraîner **hors ligne et sans étiquettes** un SAE TopK surabondant (largeur 4×, k=8) sur les
activations cachées ; en inférence, remplacer les « neurones » par les features SAE (8 actives par
exemple, ReLU + top-k). Les marques de tâche, le routeur et la tête de clé s'appliquent alors à des
features plus monosémantiques que les neurones polysémiques. L'encodeur seul est conservé (le
décodeur sert uniquement à l'entraînement).

### Pourquoi cela peut aider la reconnaissance

- La pureté des marques est le point faible du sprint (~0,43) : si une feature SAE est plus
  spécifique d'une tâche, le top-8 par tâche et le contraste entre tâches proches gagnent en
  lisibilité, et la clé peut pointer des features plutôt que des neurones partagés.
- C'est une couche **post-hoc sans entraînement du backbone ni du routeur** : elle se teste et se
  retire sans risque pour P.U.L.S.E.

### Coût estimé

- Sur le banc (64-d, largeur 256, k=8) : encodeur 64×256 + 256 = **16 640 p** ; décodeur
  256×64 + 64 = 16 448 p ; total **33 088 p** (≈ 132 Ko fp32), mais **encodeur seul en inférence**
  (≈ 66 Ko). MACs/jeton : 16 384 + top-k, soit ≈ 3,5 % des 464 832 MACs de l'adaptateur.
  Entraînement : 400 pas, batch 256, sur 1 536 activations → **2,39 s/graine** (1 thread).
- Sur P.U.L.S.E. (h 48-d → largeur 192, k=8) : encodeur 48×192 + 192 = **9 408 p** (~38 Ko) ;
  décodeur 192×48 + 48 = 9 264 p (jetable) ; total 18 672 p ; ≈ **9 216 MACs/jeton ≈ 2 % de
  l'adaptateur**. Entraînement hors ligne sur un échantillon d'activations (p. ex. 100 k–200 k
  jetons, quelques époques) : quelques minutes CPU, à faire une fois puis périodiquement.

### Intégration concrète

- **Point de prélèvement** : le même `h` 48-d que reçoit `KeyBridge` dans `PulseV7.forward`
  (après `emb` + `base.memory`), ou la sortie de `base.norm` avant `base.head`. Ne pas prendre le
  caché de l'adaptateur (4 842-d : trop large pour une SAE 4× à petit budget).
- **Modules / tenseurs** : `sae.enc = Linear(48, 192)`; en inférence
  `f = topk(ReLU(sae.enc(h)), k=8)` (vecteur creux de 192 dims, 8 non-nuls) ; `sae.dec` seulement
  pour l'entraînement (MSE de reconstruction). Le routeur et les marques travaillent sur les index
  de features 0..191 au lieu des neurones 0..63 (ou 0..47) ; la tête de clé reçoit la concaténation
  `[h, f]` (48+192 = 240 dims) → lecture ridge (proposition 1) ou linéaire entraînée. Les poids du
  routeur de voisins (25 %) restent inchangés : seuls les « neurones » indexés changent.
- **Cycle de vie** : entraîner la SAE sur les activations des 6 tâches (ou du corpus) ; la geler ;
  si le backbone continue d'apprendre, la retraîner périodiquement et **réindexer les marques**
  (risque de dérive des features) ; sinon, la retraîner seulement après un changement de version
  majeur.

### Risques

- **Absorption / splitting** : des features peuvent se scinder ou s'absorber (Chanin et al.,
  NeurIPS 2025) ; la pureté mesurée n'est pas une garantie de causalité ni de stabilité.
- **Perte d'information** : SAE seule dégrade la clé (0,685 vs 0,764) ; il faut la concaténation
  avec `h`.
- **Dérive des features** entre versions / tâches : les index de marques ne sont valables que pour
  l'encodeur courant.
- Hyperparamètres (largeur, k, lr, graines) : sur 5 graines, une graine (seed 3) est négative en
  pureté et contraste → sensibilité non nulle.
- Nécessite un jeu d'activations hors ligne ; ce n'est pas un mécanisme en ligne.
- Non testé avec la tête Adam 300 pas : la concat SAE (0,780) reste sous la référence Adam (0,816).
- La « pureté-analogue » du proto n'est pas la pureté du sprint (0,43) : ne pas comparer les
  valeurs entre les deux. Non retestée en phase 2 sur 10 versions.

### Test minimal ≤ 5 min (exécuté en phase 1, 40,3 s, 5 graines, 1 thread)

Protocole : mêmes modèles entraînés que le bras `align_act` (5 graines), activation cachée 64-d
de 6×256 exemples d'entraînement ; SAE TopK(64→256, k=8), Adam lr 1e-3, 400 pas, batch 256, sans
étiquettes ; évaluation pureté-analogue (top-8 par tâche sur train, part des entrées test dont la
feature la plus active est dans ce top-8), mode moyenne et mode contraste ; lecture par ridge
(λ sur 1/4 des lignes) sur features brutes vs SAE vs concat.

| Mesure (moyenne 5 graines) | Brut (64 neurones) | SAE TopK (k=8) | Concat `[h, f]` |
|---|---|---|---|
| Pureté-analogue (moyenne) | 0,7617 | **0,7939** (+0,032 ; 4/5) | — |
| Pureté-analogue (contraste) | 0,4694 | **0,5988** (+0,129 ; 4/5) | — |
| Clé tâche (lecture ridge) | 0,7642 | 0,6849 (−0,079) | **0,7805** (+0,016 ; 4/5) |
| Paire 01 | 0,4988 | 0,4695 | 0,5055 (3/5) |

- SAE : 33 088 params, MSE de reconstruction 1,500, 99,5 % des features actives avant top-k
  (L0 top-k = 8), entraînement 2,39 s/graine.
- Gains : pureté +0,032 (moyenne), contraste +0,129, lecture concat +0,016 — **modestes**, et le
  concat reste **sous la tête Adam 300 pas (0,816)** ; aucune amélioration nette de la paire
  proche (0,505 vs 0,499, 3/5 graines).
- Verdict : utile si l'objectif est la **pureté / interprétabilité des marques** ; pas un gain de
  reconnaissance démontré face à la meilleure tête.

Reproduire :

```bash
cd agents/veille-couches-plasticite/code
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
python -B proto.py --exp sae --seeds 0 1 2 3 4 --out ../mesures
```

---

## 5. Proposition 4 — Calibration de la confiance par température (1 param/tête) ; SRTS 10 scalaires écarté

### Sources (liens réels vérifiés)

- **Temperature scaling** — Guo, Pleiss, Sun, Weinberger, ICML 2017, **arXiv:1706.04599**,
  <https://arxiv.org/abs/1706.04599> (1 seul paramètre, post-traitement le plus simple).
- **SRTS-BCe** — *Signal-Routed Temperature Scaling: Low-Capacity Risk-Conditioned Calibration for
  Small Validation Budgets*, Wenhao Liang et al., **arXiv:2609.38936**,
  <https://arxiv.org/abs/2609.38936> (30 sept. 2026). 10 scalaires ajustés, préserve l'argmax,
  réduit l'ECE d'un facteur ≈ 3–4 sur la plupart des jeux, conçu pour de petits budgets de
  validation. **Code annoncé mais introuvable publiquement au 21/12/2026** : la variante
  `risk_platt10` testée ici est une réimplémentation inspirée (modèle de risque logistique à
  4 scalaires + Platt par classe de risque 3×2 = 10 scalaires), **pas le code officiel**.
- **SMART** — **arXiv:2506.23492**, <https://arxiv.org/abs/2506.23492> ; code
  <https://github.com/Misakaaaaaz/ICML2026-SMART> (calibration efficiente, alternative moderne).

### Idée (3 lignes)

Après l'entraînement, ajuster une température `T` par tête (clé, routeur) sur un petit jeu de
calibration séparé, en minimisant la log-vraisemblance négative (NLL). Les probabilités calibrées
`softmax(logits / T)` servent à décider s'il faut s'abstenir ou refuser, pas à changer le gagnant
de la tête. Aucun paramètre du modèle n'est modifié ; coût : 1 scalaire.

### Pourquoi cela peut aider la reconnaissance

- La tête de clé est **très surconfiante** : mesuré ici, confiance moyenne 0,675 pour une exactitude
  de 0,376 (normal) et 0,712 pour 0,250 (dur) ; ECE 0,299 / 0,462. Le seuil brut doit monter
  jusqu'à 0,99 ou 1,0 pour viser 80 % de précision, et la porte brute accepte alors soit rien
  (3/5 graines normal, 5/5 dur), soit un peu avec une précision réelle très basse (0,306 en
  moyenne normal, 0 en dur).
- Une température correcte rend la confiance interprétable : le seuil choisi sur calibration
  atteint réellement la précision visée, et l'on peut refuser proprement les versions mal
  reconnues au lieu de les accepter avec une confiance fausse.
- Coût quasi nul, sans entraînement du backbone : c'est le levier « sans entraînement » le moins
  risqué.

### Coût estimé

- **1 paramètre** (température globale par tête) ; 2 pour Platt global, 3 pour une température par
  tercile, 10 pour `risk_platt10`. Aucun calcul par pas d'entraînement ; ajustement sur 640 exemples
  de calibration (64/version) en quelques millisecondes à < 1 s CPU.
- Multiplicateur du pas ≈ 1,000.

### Intégration concrète

- **Modules / tenseurs** : `CalibLayer` après `KeyBridge` et après le routeur (dans
  `PulseV3.forward` : `task_probs`, `route_task_logits` ; dans `PulseV7.forward` : `task_probs`,
  `key_task_logits`). Version retenue : un scalaire `T` par tête ; confiance
  `p = softmax(logits / T).max`, prédiction inchangée (`argmax`). Seuil `τ` choisi sur le jeu de
  calibration pour viser une précision acceptée cible (0,80) : accepter si `p ≥ τ`, sinon
  s'abstenir / revenir au routeur (pour une version, le routeur ne connaît que la tâche et ne peut
  pas identifier la version → abstention comptée comme refus).
- **Ajustement** : découper un jeu de calibration **séparé du test et de l'entraînement de la
  tête** ; ajuster `T` par minimisation de la NLL multi-classe sur calibration ; recalculer `T` et
  `τ` après chaque version ou période (dérive des logits). Optionnel : 3 températures par tercile de
  norme du caché (`temp_norm`) — gain marginal.
- **Ne pas utiliser** la variante `risk_platt10` (10 scalaires) en l'état : elle n'a pas battu la
  température simple.

### Risques

- **Ne rend pas les versions reconnaissables** : la calibration ne change pas l'information dans le
  caché ; même calibrée, la tête MLP plafonne à ~0,45 (normal) / ~0,30 (dur) sur 10 versions, et
  l'abstention à 80 % de précision reste 96,2 % (normal) / 99,5 % (dur).
- **Couverture minuscule** : à 80 % de précision, seuls ~3,8 % des exemples (normal) et ~0,5 %
  (dur) sont acceptés ; la précision acceptée en dur (0,205) repose sur ~5 exemples sur 960, donc
  très bruitée. Ce n'est pas un système de reconnaissance de version utilisable seul.
- **Surconfiance des versions** : la calibration transforme la surconfiance en abstention massive
  (déjà observé dans le suivi 2) ; elle ne crée pas de séparabilité.
- Variance d'échantillonnage sur un petit jeu de calibration ; dérive entre versions.
- Recoupe le travail du sprint (porte de confiance, fusion apprise) : la fusion apprise reste sous
  la clé seule (0,802 vs 0,816), la calibration ne règle pas ce point.
- `risk_platt10` surapprend sur 640 exemples de calibration (précision acceptée 0,738 vs 0,809 pour
  la température simple en normal) ; code SRTS officiel indisponible.

### Test phase 2 ≤ 5 min (exécuté, 5 graines, 1 thread, sans mesure de temps)

Protocole : 10 versions proches, banc normal et banc dur, graines 0–4 ; tête `mlp_hidden`
(meilleure tête du sprint) entraînée sur les 64 premiers exemples/version, calibrée sur les 64
restants, testée sur 96/version (960 exemples de test). Seuil ajusté sur calibration pour viser
80 % de précision acceptée (et 50 %, 95 % en réserve dans les JSON). `raw` = softmax brut
(reproduit exactement `gated_by_precision` du sprint : `raw_gate_matches_sprint=True` sur les
10 couples graine × banc ; tête fit64 : exactitude 0,376 normal / 0,250 dur).

**Banc normal (moyenne 5 graines) :**

| Méthode | Params | Conf. moy. | ECE | Brier | AUROC | Abst. @80 % | Préc. acceptée @80 % | Justes acceptés @80 % | Abst. @50 % | Préc. acceptée @50 % |
|---|---|---|---|---|---|---|---|---|---|---|
| `raw` (softmax brut) | 0 | 0,675 | 0,299 | 0,313 | 0,662 | 0,979 | 0,306 | 0,016 | 0,592 | 0,526 |
| **`temp_global`** | **1** | 0,353 | **0,040** | 0,212 | **0,672** | **0,962** | **0,809** | **0,030** | 0,559 | 0,514 |
| `temp_norm` (3 terciles de norme) | 3 | 0,355 | 0,037 | 0,211 | 0,671 | 0,962 | **0,822** | 0,030 | 0,546 | 0,507 |
| `temp_margin` (3 terciles de marge) | 3 | 0,356 | 0,033 | 0,212 | 0,669 | 0,962 | 0,807 | 0,030 | 0,560 | 0,511 |
| `platt_global` | 2 | 0,373 | 0,033 | 0,214 | 0,662 | 0,969 | 0,755 | 0,023 | 0,612 | 0,527 |
| `risk_platt10` (inspiré SRTS) | 10 | 0,373 | 0,032 | 0,214 | 0,660 | 0,970 | 0,738 | 0,022 | 0,585 | 0,519 |

**Banc dur (moyenne 5 graines) :**

| Méthode | Params | Conf. moy. | ECE | Brier | AUROC | Abst. @80 % | Préc. acceptée @80 % | Justes acceptés @80 % | Abst. @50 % | Préc. acceptée @50 % |
|---|---|---|---|---|---|---|---|---|---|---|
| `raw` | 0 | 0,712 | 0,462 | 0,426 | 0,565 | 1,000 | 0,000 | 0,000 | 0,985 | 0,081 |
| **`temp_global`** | **1** | 0,248 | **0,026** | 0,183 | 0,585 | 0,995 | 0,205 | 0,003 | 0,973 | 0,297 |
| `temp_norm` | 3 | 0,252 | 0,029 | 0,184 | 0,582 | 0,991 | **0,339** | **0,004** | 0,968 | **0,385** |
| `temp_margin` | 3 | 0,248 | **0,015** | 0,183 | **0,589** | 0,995 | 0,205 | 0,003 | 0,968 | 0,382 |
| `platt_global` | 2 | 0,252 | 0,019 | 0,185 | 0,551 | 0,997 | 0,286 | 0,002 | 0,981 | 0,349 |
| `risk_platt10` | 10 | 0,253 | 0,038 | 0,188 | 0,547 | 0,995 | 0,186 | 0,002 | **0,958** | 0,259 |

- **Température globale (1 param)** : l'ECE est divisée par ~7,5–8 en normal et ~18 en dur (rapport
  des moyennes ; en moyenne par graine, facteur 8 en normal et 23 en dur) ; la confiance moyenne
  redevient proche de l'exactitude (0,353 vs 0,376 normal ; 0,248 vs 0,250 dur).
  À seuil visant 80 % de précision, l'abstention baisse un peu (0,979 → 0,962 normal ; 1,000 →
  0,995 dur ; 5/5 graines en normal, 2/5 en dur) et surtout la **précision acceptée réelle**
  passe de 0,306 à 0,809 (normal) et de 0 à 0,205 (dur) : le seuil tient enfin sa promesse.
  Par graine en normal, le brut n'acceptait rien sur 3/5 graines (τ=1) et acceptait 4–7 % à
  0,73–0,80 de précision sur les 2 autres ; la température accepte 0,3–9,4 % selon la graine à
  0,67–1,00 de précision.
- **Couverture** : même calibrée, la porte n'accepte que **3,8 %** des exemples en normal (~36/960)
  et **0,5 %** en dur (~5/960) au seuil 80 % ; autrement dit elle refuse ~96–99,5 % des versions.
  En dur, seules 2/5 graines acceptent quoi que ce soit à ce seuil (0,4 % et 2,0 %, précision
  0,50 et 0,53) ; `temp_norm` accepte sur 3/5 graines (0,3–3,4 %, précision 0,46–0,67).
- **3 températures par tercile** : `temp_norm` donne la meilleure précision acceptée en normal
  (0,822) et en dur (0,339, mais sur 3 graines seulement) ; `temp_margin` donne le meilleur ECE en
  dur (0,015). Gain marginal par rapport à 1 paramètre, à considérer seulement si un jeu de
  calibration confortable est disponible.
- **`platt_global` (2 params)** et **`risk_platt10` (10 params)** : ECE correcte mais moins bon
  classement des erreurs (AUROC 0,660–0,662 vs 0,662–0,672 pour le brut et la température en
  normal ; 0,547–0,551 vs 0,565 brut et 0,585 température en dur), donc précision acceptée et
  couverture inférieures à la température simple. Le modèle de risque
  s'appuie surtout sur l'entropie et les pentes Platt sont très écrasées sur la graine 0
  (a ≈ 0,46–0,76 en normal, ≈ 0,01 en dur) ; **10 scalaires ne valent pas mieux que 1** sur ce
  banc.
- **Tête rapide `ridge_rff512` (fit64 : 0,310 normal / 0,224 dur)** : ici le softmax brut est
  **sous-confiant** (confiance moyenne 0,146 / 0,155 ; ECE 0,167 / 0,076). La température remonte
  la confiance (0,274 / 0,193 ; ECE 0,059 / 0,050) et améliore surtout le seuil 50 % : abstention
  0,931 → 0,839 et précision acceptée 0,317 → 0,482 en normal ; en dur, `risk_platt10` porte la
  précision acceptée @50 % à 0,152 contre 0,050 brut. Au seuil 80 %, la couverture reste quasi
  nulle (abstention 0,984–1,000).
- **Verdict** : la calibration post-hoc **marche pour la confiance et le refus** (la surconfiance
  disparaît, le seuil de refus devient fiable, on accepte ~2 à 4 % des versions avec ~80 % de
  précision en normal au lieu d'accepter à 31 % ou de tout refuser), mais **elle ne règle pas la
  reconnaissance des versions** : l'abstention reste 96–99,5 %, et le gain de couverture est
  marginal. Retenir la **température simple à 1 paramètre par tête** ; écarter `risk_platt10`
  (10 scalaires) et ne pas compter sur la calibration pour améliorer le top-1. Sur les tâches, la
  porte de confiance du sprint n'apportait déjà rien (abstention 0,3 %) ; non retestée ici.

Reproduire :

```bash
cd agents/veille-couches-plasticite/code
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
python -B versions_calib_exp.py --bench normal --seeds 0 1 2 3 4 --out ../mesures
python -B versions_calib_exp.py --bench hard --seeds 0 1 2 3 4 --out ../mesures
python -B aggregate_plateau.py
```

---

## 6. Proposition 5 — Plasticité homéostatique par neurone (resets SNR + AdaLin)

### Sources (liens réels vérifiés)

- **Self-Normalized Resets (SNR)** — *Self-Normalized Resets for Plasticity in Continual Learning*,
  ICLR 2025, **arXiv:2410.20098**, <https://arxiv.org/abs/2410.20098> ; code officiel
  <https://github.com/ajozefiak/SelfNormalizedResets> (Apache-2.0). Réinitialise les unités
  inactives ; l'auteur rapporte des gains sur des flux de 100+ tâches (Meta-World, Pick-and-Place,
  grille procédurale).
- **AdaLin** — *AdaLin: Adaptive Linearity for Stable and Efficient Deep Network Training*,
  **arXiv:2505.09486**, <https://arxiv.org/abs/2505.09486> ; code officiel
  <https://github.com/RoozbehRazavi/AdaLin>. Composante linéaire par neurone ajoutée à tanh,
  `tanh(z) + α ⊙ z`, α de taille de la couche (1 param/neurone), pour limiter la saturation.
- **Metaplasticité neuromimétique** — **arXiv:2407.07133**, <https://arxiv.org/abs/2407.07133>
  (paramètres d'apprentissage dynamiques, plasticité à long terme).
- **MESU** — *A Brain-Inspired Bayesian Framework for Uncertainty Estimation*, **arXiv:2504.13569**,
  <https://arxiv.org/abs/2504.13569> ; Nature Communications 2025,
  <https://doi.org/10.1038/s41467-025-64601-w>. Échantillonne plusieurs poids en inférence :
  multiplierait le coût par le nombre d'échantillons → **écarté** pour le budget 2–4×.
- **MIRAS** — *MIRAS: A Unified Framework for Memory, Interaction, and Learning*, **arXiv:2504.13173**,
  <https://arxiv.org/abs/2504.13173>. Cadre théorique à surveiller, pas de test immédiat.

### Idée (3 lignes)

Tenir pour chaque neurone un état homéostatique léger : taux d'activation EMA et importance EMA
(par tâche). Un neurone non marqué dont le taux d'activation reste sous 1 % est **réinitialisé**
(entrées ré-initialisées, colonne de sortie mise à zéro, état Adam effacé) ; les neurones
importants sont protégés. En complément, AdaLin ajoute une pente linéaire apprenable par neurone
(`tanh(z) + α ⊙ z`) pour éviter que les unités saturent.

### Pourquoi cela peut aider

- Les entraînements séquentiels perdent de la plasticité et créent des neurones morts ; sur un
  adaptateur large (4 842 unités), c'est probable sur de longs flux. Réinitialiser les unités
  mortes rend de la capacité sans ajouter de paramètres, et l'importance par neurone peut servir à
  choisir quels neurones marquer / à quel point les protéger.
- Coût quasi nul, et mécanisme en ligne (pas de jeu de données hors ligne).

### Coût estimé

- SNR : 1 scalaire (EMA) et 1 compteur par neurone ; **0 MAC** ; reset occasionnel de `d_in` poids
  (48) et d'une colonne de sortie, négligeable. Sur P.U.L.S.E. : ~4 842 scalaires (19 Ko) si
  appliqué au caché de l'adaptateur ; ~48 scalaires si appliqué à `d_model`.
- AdaLin : +1 param/neurone ; sur 4 842 unités = 4 842 p (+0,8 % des 605 538 p) ; ~2 opérations
  par neurone (produit par α et addition).
- Multiplicateur du pas ≈ 1,000–1,005. Entraînement inchangé.

### Intégration concrète

- **Socle** : dans `ResidualAdapter.forward` (`pulse/model.py`), c'est la seule activation de
  l'adaptateur : `F.gelu(self.inp(x))`. Pour AdaLin, exposer
  `self.alpha = nn.Parameter(ones(hidden))` et calculer une activation du type `tanh(z) +
  self.alpha * z` (ou appliquer AdaLin aux unités CTM / `d_model` si l'on veut le gradient direct
  sans toucher 4 842 paramètres). Pour SNR, tenir dans le modèle un buffer `fire_ema` de taille
  `hidden` mis à jour en `no_grad` sur chaque batch
  (`ema = 0.99·ema + 0.01·(z > 0).float().mean(0)`), et un masque `protected` (neurones marqués /
  importants). En fin de tâche, pour les unités non protégées avec `fire_ema < 0.01` :
  réinitialiser la ligne `inp.weight[i]` (petite gaussienne `1/√d_in`), `inp.bias[i] = 0`,
  `out.weight[:, i] = 0`, et remettre à zéro les moments Adam correspondants.
- **Couche de reconnaissance** : ne jamais réinitialiser les neurones marqués ; calculer
  l'importance par contraste de tâches sur les unités non marquées (au lieu du marquage fixe all8) ;
  si un neurone marqué meurt, le réveiller par SNR plutôt que de le réinitialiser. Les voisins à
  25 % restent inchangés.

### Risques

- **Réinitialiser une feature rare mais utile** (un neurone à faible taux global peut être
  spécifique d'une tâche) → protéger les unités marquées/à contraste élevé.
- **Momentum Adam non effacé** : réinitialiser les poids sans les moments m/v d'Adam peut
  ré-injecter l'ancienne direction ; il faut remettre m=v=0 pour ces lignes/colonnes.
- Mettre la colonne de sortie à zéro change aussi la sortie résiduelle de l'adaptateur (le biais
  de la couche suivante, ici la norme/head, n'est pas touché).
- AdaLin ajoute des paramètres et un hyperparamètre ; sur un petit modèle, peut ralentir la
  convergence initiale ou interagir avec LayerNorm.
- **Aucun effet mesuré sur 6 tâches** ; ne se justifie que sur des flux longs / grands adaptateurs.

### Test minimal ≤ 5 min (SNR : exécuté en phase 1, 54,7 s, 5 graines, 1 thread ; AdaLin : non exécuté)

SNR — protocole : banc du sprint, 6 tâches séquentielles, 5 graines appariées ; bras contrôle =
`train_all(..., "align_act", seed)` ; bras SNR = même route avec, à la fin de chaque tâche, reset
des neurones non marqués dont le taux d'activation moyen sur `train_x` est < 1 % (W_in ~ N(0, 1/16),
b_in = 0, W_out[:, i] = 0) ; mêmes tâches, mêmes exemples. 27 resets au total sur 5 graines
(1 à 9 par graine).

| Mesure (moyenne 5 graines) | Contrôle | SNR | Écart |
|---|---|---|---|
| Exactitude tâche | 0,7677 | 0,7664 | −0,0013 |
| Routeur (global) | 0,3608 | 0,3707 | +0,0099 (4/5 graines >) |
| Paire 01 | 0,4438 | 0,4309 | −0,0129 |
| Pureté-analogue | 0,4301 | 0,4161 | −0,0139 |
| Neurones morts en fin | 0 | 0 | 0 |
| Temps / graine | 5,5 s | 5,5 s | ≈ 0 |

Lecture honnête : **aucun neurone mort à secourir** sur cet horizon, et l'effet est nul à
légèrement négatif (léger mieux du routeur sur 4/5 graines, compensé par une baisse de la paire
proche et de la pureté). Conclusion : ne pas intégrer en l'état ; refaire le test sur 12–20 tâches
ou sur le caché 4 842 de P.U.L.S.E. avec état Adam effacé si l'on veut vraiment conclure.

AdaLin — test proposé (≤ 5 min, non exécuté) : même banc, 6 et 12 tâches, 5 graines, bras contrôle
vs `tanh(z) + α⊙z` avec α initialisé à 1 (1 param/neurone) sur l'étage caché ; mesurer exactitude
tâche, routeur, pureté, saturation (part de `|z| > 3`) et neurones morts ; 2 bras × 5 graines × 2
horizons ≈ 2 min. Critère : gain ≥ +0,02 sur la tâche ou −50 % de neurones morts sur 12 tâches.

Reproduire SNR :

```bash
cd agents/veille-couches-plasticite/code
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
python -B proto.py --exp snr --seeds 0 1 2 3 4 --out ../mesures
```

---

## 7. Pistes examinées et écartées (avec motif)

| Piste | Sources | Motif d'écart |
|---|---|---|
| **Réseaux impulsionnels (SNN)** | p. ex. *Compression and Inference of SNNs on Resource-Constrained Hardware*, **arXiv:2511.12136** ; *Event-Driven Language Models with Sparse Neural Activity*, **arXiv:2608.30439** ; *Cannistraci-Hebb Training on Ultra-Sparse SNNs*, **arXiv:2511.05581** | Les gains publiés sont en énergie / matériel événementiel ou via implémentation C spécialisée, pas en intelligence par pas CPU. Sur PyTorch CPU dense, pas de gain de temps de mur ; dérouler T pas de temps augmente le coût d'entraînement. À revoir seulement si du matériel neuromorphique devient disponible. |
| **Attention éparse / locale, Mixture-of-Depths** | NSA, **arXiv:2502.11089** ; Mixture-of-Depths, **arXiv:2404.02258** | P.U.L.S.E. : séquence 128, d_model 48 ; l'attention est une petite part du coût, le goulot est l'adaptateur (77,6 %). NSA cible de longs contextes (kernels GPU) ; MoD saute des jetons pour économiser du calcul sans ajouter de capacité. Faible levier ici. |
| **Titans / mémoire neuronale dans le backbone** | **arXiv:2501.00663** ; code non officiel `lucidrains/titans-pytorch` (MIT) | Déjà testé dans le socle (module `MemoryBridge`/`TitansMemory`, gate zéro-init) : **neutre** en v3/v6. Non reproposé ; seule la lecture en forme fermée (proposition 1) est retenue, à un autre endroit (tête de reconnaissance). |
| **MESU (échantillonnage bayésien de poids)** | **arXiv:2504.13569** ; Nat. Commun. 2025 | Multiplie l'inférence par le nombre d'échantillons de poids → dépasse le budget 2–4× ; pas de test. |
| **Nested Learning / HOPE, MIRAS** | **arXiv:2512.24695** ; **arXiv:2504.13173** | Cadres multi-échelles intéressants mais complexes ; **pas de code officiel trouvé** pour HOPE (dépôts tiers seulement) ; pas de test ≤ 5 min crédible. À surveiller. |
| **FwPKM (poids rapides + clés-produits)** | **arXiv:2601.00671** | Très proche de P1+P2, mais **aucun code trouvé** et pas d'évaluation petite échelle ; listé comme évolution de la proposition 2. |
| **PKM comme remplacement de l'adaptateur** | Lample 2019 ; Memory Layers 2024 ; PEER 2024 (test phase 2) | **Mesuré et écarté** : 0,668 (clés point) / 0,756 (clés cosinus) contre 0,841 pour le dense (0/5 graines devant) ; routage effondré sur 17 à 46 slots top-1 en moyenne sur 1 024 (7 à 62 selon la graine et la variante). Utilisable seulement comme table de clés de reconnaissance (plan non testé), pas comme adaptateur. |
| **Calibration SRTS 10 scalaires (`risk_platt10`)** | **arXiv:2609.38936** (inspiration ; code non public) | **Mesurée et écartée pour le refus** : ECE correcte mais AUROC et précision acceptée inférieures à la température simple (0,738 vs 0,809 en normal au seuil 80 %) ; 10 paramètres pour 640 exemples de calibration. La température à 1 paramètre est retenue. |
| **Déjà échoué — ne pas reproposer** | RAPPORTs du dépôt | Raffineur de profondeur, tête spécialiste (v4), mémoires neutres (v3/v6), SG-JEPA (échec causal) ; côté sprint : marquages affinés, fusion apprise, kNN d'empreintes, porte de confiance naïve, chiffre de session avec collision. |

---

## 8. Sources vérifiées et statut d'implémentation

Toutes les URL ci-dessous ont été consultées ou vues dans les résultats de recherche le 21/12/2026 ;
les identifiants arXiv ont été recopiés depuis les pages ou les résultats, aucune citation n'est
inventée. « Code non trouvé » signifie qu'aucun dépôt officiel n'a été localisé pendant cette
veille, pas qu'il n'en existe pas. `code/versions_lib.py` est une copie du suivi 2 du sprint
(`sprint-reconnaissance`, commit `ce9982f`), pas une source externe.

| Référence | Lien | Code | Remarque |
|---|---|---|---|
| FAAST (Bao et al., 2026) | <https://arxiv.org/abs/2605.04651> | MIT : <https://github.com/baoguangsheng/faast> ; HF `gshbao/faast-*` | Poids rapides en forme fermée ; non reproduit depuis le dépôt officiel. |
| Titans (Behrouz et al., 2024/2025) | <https://arxiv.org/abs/2501.00663> | Non officiel : <https://github.com/lucidrains/titans-pytorch> (MIT) | Mémoire neuronale testée neutre dans le socle. |
| Product-Key Memory (Lample et al., 2019) | <https://arxiv.org/abs/1907.05242> | — | Clés-produits O(√N) ; testé comme adaptateur en phase 2 (échec). |
| Memory Layers at Scale (Meta, 2024) | <https://arxiv.org/abs/2412.09764> | Officiel : <https://github.com/facebookresearch/memory> | Couche mémoire clé-valeur ; gains factuels, sans surcoût FLOPs/jeton. |
| PEER (He, 2024) | <https://arxiv.org/abs/2407.04153> | **Officiel non trouvé** ; tiers incomplet `huyphan168/PEER` | Retrieval sur petits experts. |
| DeepSeekMoE (2024) | <https://arxiv.org/abs/2401.06066> | Officiel : <https://github.com/deepseek-ai/DeepSeek-MoE> | Experts fins + partagés ; inspiration du bras MoE testé. |
| Fast-weight Product Key Memory (2026) | <https://arxiv.org/abs/2601.00671> | **Non trouvé** | Hybride poids rapides + PKM ; horizon. |
| Fast Weight External Memory (2026) | <https://arxiv.org/abs/2612.27029> | <https://github.com/sdkyuanpanda/FWEM> | Mémoire externe à poids rapides. |
| SAE (Cunningham et al., ICLR 2024) | <https://arxiv.org/abs/2309.08600> | — | Features interprétables, superposition. |
| JumpReLU SAE (DeepMind, 2024) | <https://arxiv.org/abs/2407.14435> | — | Variante SAE. |
| Gemma Scope (DeepMind, 2024) | <https://arxiv.org/abs/2408.05147> | SAE HF ; bibliothèque <https://github.com/decoderesearch/SAELens> | SAE TopK/JumpReLU entraînables. |
| A is for Absorption (Chanin et al., NeurIPS 2025) | <https://arxiv.org/abs/2409.14507> | <https://github.com/lasr-spelling/sae-spelling> | Risque d'absorption des features. |
| Signal-Routed Temperature Scaling (SRTS-BCe, 2026) | <https://arxiv.org/abs/2609.38936> | **Public non trouvé** (annoncé par les auteurs) | Calibration 10 scalaires, petits budgets ; réimplémentation inspirée testée. |
| On Calibration of Modern Neural Networks (Guo et al., ICML 2017) | <https://arxiv.org/abs/1706.04599> | — | Temperature scaling (retenue). |
| SMART (2026) | <https://arxiv.org/abs/2506.23492> | <https://github.com/Misakaaaaaz/ICML2026-SMART> | Calibration efficiente. |
| Self-Normalized Resets (ICLR 2025) | <https://arxiv.org/abs/2410.20098> | Officiel : <https://github.com/ajozefiak/SelfNormalizedResets> (Apache-2.0) | Resets de neurones inactifs. |
| AdaLin (2025) | <https://arxiv.org/abs/2505.09486> | Officiel : <https://github.com/RoozbehRazavi/AdaLin> | Linéarité adaptative par neurone. |
| Metaplasticité neuromimétique (2024) | <https://arxiv.org/abs/2407.07133> | — | Plasticité à long terme. |
| MESU (2025) | <https://arxiv.org/abs/2504.13569> ; <https://doi.org/10.1038/s41467-025-64601-w> | — | Écarté (coût inférence). |
| MIRAS (2025) | <https://arxiv.org/abs/2504.13173> | — | Cadre théorique, à surveiller. |
| Nested Learning / HOPE (2025) | <https://arxiv.org/abs/2512.24695> | **Officiel non trouvé** | À surveiller. |
| NSA (DeepSeek, 2025) | <https://arxiv.org/abs/2502.11089> | — | Attention éparse native, longs contextes. |
| Mixture-of-Depths (DeepMind, 2024) | <https://arxiv.org/abs/2404.02258> | — | Calcul adaptatif par jeton. |
| SNN (2025–2026) | <https://arxiv.org/abs/2511.12136>, <https://arxiv.org/abs/2608.30439>, <https://arxiv.org/abs/2511.05581> | — | Gains énergie/matériel ; écarté ici. |

---

## 9. Ce qui reste incertain

1. **Toujours aucun test sur le vrai P.U.L.S.E.** Les cinq propositions et les trois expériences
   de phase 2 portent sur le banc synthétique à 64 neurones ; les coûts P.U.L.S.E. sont des
   calculs de dimensions. Le point de branchement 48-d, le vrai adaptateur 4842 et la dynamique
   réelle du caché peuvent changer les chiffres.
2. **MoE adaptateur** : le gain (+0,030 ; 4/5 graines) est mesuré avec un dense réduit à 512
   unités (8× au lieu de 101×) ; 7/12 experts sont morts et aucune spécialisation par tâche n'est
   visible. On ne sait pas si un MoE à 4–6 experts ou une perte d'équilibrage plus forte
   stabiliserait le routage, ni ce que cela donne en bpc sur P.U.L.S.E. ; le temps CPU réel n'a pas
   été mesuré.
3. **PKM** : rejeté comme adaptateur sur ce banc (0,668/0,756 vs 0,841 ; 17–46 slots top-1
   utilisés en moyenne sur 1 024, 7 à 62 selon la graine et la variante).
   On ne sait pas si un autre schéma (normalisation, température, initialisation, beaucoup plus de
   données) le sauverait ; ce n'est pas testé. La table de clés-produits pour la reconnaissance
   reste une hypothèse non testée.
4. **Tête à poids rapides** : sur 10 versions proches elle ne bat pas le MLP (0,362 vs 0,447
   normal ; 0,267 vs 0,303 dur) ; on n'a pas testé de RFF plus large (1 024, 2 048) ni de tête MLP
   à poids rapides. Le plafond de séparabilité des versions (~0,45 normal, ~0,30 dur) est dans le
   caché, pas dans la tête.
5. **Calibration** : elle corrige l'ECE et la précision acceptée, mais la couverture à 80 % de
   précision reste 3,8 % (normal) et 0,5 % (dur), sur 960 exemples de test (~36 et ~5 exemples
   acceptés) → chiffres bruités. Elle n'a pas été testée sur un flux en ligne (dérive entre
   versions) ni sur les tâches en phase 2. La variante `risk_platt10` n'est pas le code officiel
   SRTS.
6. **Gain de la SAE** : pureté +0,032 / contraste +0,129 est modeste, une graine sur cinq est
   négative, la lecture concat reste sous la tête Adam ; non retestée sur 10 versions ; l'effet sur
   la stabilité des marques dans le temps (dérive des features) n'est pas testé.
7. **Plasticité** : l'effet nul de SNR sur 6 tâches ne dit rien des flux longs ; AdaLin n'est pas
   testé ; l'effet sur le caché 4 842 de P.U.L.S.E. est inconnu.
8. **Horizon** : FwPKM, FWEM, Nested Learning/HOPE, MIRAS n'ont pas de code officiel ou pas de
   test à petite échelle ; ils restent des signaux de veille.

---

## 10. Reproduction et fichiers

```
agents/veille-couches-plasticite/
  RAPPORT.md                      ce document
  code/proto.py                   phase 1 : 3 expériences (faast, sae, snr)
  code/adapter_exp.py             phase 2 : adaptateur dense / MoE / PKM / PKM cosinus (5 graines)
  code/versions_calib_exp.py      phase 2 : 10 versions (têtes rapides) + calibration
  code/aggregate_plateau.py       agrégation -> mesures/synthese_plateau.json
  code/versions_lib.py            copie du suivi 2 du sprint (commit ce9982f, crédit)
  code/bench.py                   copie du banc sprint-reconnaissance (commit 6dfa134)
  code/recon.py                   copie (crédit sprint-reconnaissance)
  code/run_sprint.py              copie (crédit sprint-reconnaissance)
  code/tests/test_plateau.py      7 tests (formes, init, gradients, routage, PKM, tête, métriques)
  mesures/proto_faast.json        phase 1, 5 graines
  mesures/proto_sae.json          phase 1, 5 graines
  mesures/proto_snr.json          phase 1, 5 graines
  mesures/plateau_adapter_{ctrl,dense,moe,pkm,pkm_cos}.json   phase 2, 5 graines
  mesures/plateau_versions_{normal,hard}.json                 phase 2, 5 graines
  mesures/synthese_plateau.json   agrégats et écarts appariés
```

```bash
cd agents/veille-couches-plasticite/code
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
# tests (7 passés ; pas de cache pytest)
python -B -m pytest tests -q -p no:cacheprovider
# phase 1 (2 min 29 s mesurées, 1 thread)
python -B proto.py --exp all --seeds 0 1 2 3 4 --out ../mesures
# phase 2 — chaque commande = un bras, un processus, 5 graines, 1 thread (sans mesure de temps)
for arm in ctrl dense moe pkm pkm_cos; do
  python -B adapter_exp.py --arm "$arm" --seeds 0 1 2 3 4 --out ../mesures
done
python -B versions_calib_exp.py --bench normal --seeds 0 1 2 3 4 --out ../mesures
python -B versions_calib_exp.py --bench hard --seeds 0 1 2 3 4 --out ../mesures
python -B aggregate_plateau.py
```

Aucun poids, aucun corpus, aucun cache Python n'est inclus. Les seules données sont les JSON de
mesures (texte).
