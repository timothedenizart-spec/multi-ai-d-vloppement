# Veille — couches expérimentales pour P.U.L.S.E. et la couche de reconnaissance

Date : 21/12/2026 (15 h 40 UTC, phase 1 ; 16 h 25 UTC, phase 2 ; 17 h 00 UTC, phase 3 ; 17 h 20 UTC,
phase 4). Auteur : Buffy (chercheur Freebuff).
Branche : `freebuff/veille-couches-plasticite` (worktree `veille-couches-plasticite/`, basé sur
`origin/main` `de5fe94` ; commits `6f16e59` phase 1, `b6d0770` phase 2, `93f2825` phase 3, puis
commit de phase 4).
Aucun poids, aucun corpus, aucun `__pycache__` dans cette branche. Calculs : 1 thread CPU, un
processus, PC partagé avec la tranche d'entraînement lourde. Phase 1 : temps indicatifs mesurés
(comparaisons appariées). **Phases 2, 3 et 4 : aucune mesure de temps machine** (phase 4 : 3
graines, 400 pas, socle figé, un processus par phase train/éval, sans chronométrer ; le coût
P.U.L.S.E. de la phase 3 est un comptage de MACs, pas un temps).

---

## 0. En bref — classement mis à jour après la phase 4 (test sur le vrai socle)

**Résultat décisif de la phase 4 (vrai socle P.U.L.S.E., 3 graines, 400 pas, socle figé)** : le
**dense étroit 48→134→48 ne tient pas le bpc**. Sur test externe (v6), il perd **+0,2547 bpc**
(SE 0,0036 ; 0/3 graines) contre l'adaptateur 48→4842→48 réentraîné 400 pas dans les mêmes
conditions, soit 51× le seuil de +0,005 fixé ; dense 48→460→48 perd +0,1031 (SE 0,0016 ; 0/3) et
le MoE 6 experts top-2 équilibré (λ=0,01) perd +0,2311 (SE 0,0025 ; 0/3). L'adaptateur 4842
d'origine du checkpoint (2800 pas) reste à 1,9595 bpc externe, contre 2,0535 pour la référence
réentraînée et 2,3082 pour dense134. Le gain de capacité du banc synthétique **ne se transpose
pas** au vrai socle : à budget d'adaptation égal, la largeur 4842 est nécessaire. Seules la
calibration par température et la tête rapide (secours) restent retenues ; dense étroit et MoE6
sont écartés sur le vrai socle.

Rappel phase 3 : la perte d'équilibrage du MoE de phase 2 était sous `torch.no_grad()` (gradient
nul : `moe_legacy`, 0,8707, 7/12 experts morts) ; la vraie perte différentiable réveille les 12
experts et crée une spécialisation par tâche (NMI 0,24), mais fait tomber l'exactitude du banc à
0,813–0,832, déjà sous dense134 (0,8599).

| Rg | Proposition | Preuve | Coût ajouté par pas | Gain observé / verdict |
|---|---|---|---|---|
| **1** | **Calibration de confiance par température** (1 paramètre par tête ; variantes 2–3 params) | **Mesurée** (10 versions, 5 graines, normal + dur) | 1 paramètre, 0 calcul par pas ; seuil d'abstention ajusté sur un jeu séparé | ECE **0,299 → 0,040** (normal, ÷ 7,5) et **0,462 → 0,026** (dur, ÷ 18) ; à seuil visant 80 % de précision, précision acceptée **0,306 → 0,809** (normal) et **0 → 0,205** (dur). Mais **abstention reste 96,2 % (normal) / 99,5 % (dur)** : le refus devient fiable, pas la reconnaissance. **SRTS 10 scalaires : moins bon → écarté.** **Seul gain mesuré robuste.** |
| **2** | **Tête à poids rapides en forme fermée** (ridge + features ReLU aléatoires gelées) | **Mesurée** : 6 tâches (phase 1) et **10 versions (phase 2)** | Features 48×192 + lecture 241×K ≈ **11,6 k MACs/jeton ≈ 2,5 % de l'adaptateur** ; pas d'Adam, mise à jour par résolution linéaire | 6 clés : 0,802 vs 0,816 (Adam 300 pas). **10 versions proches : 0,362 (normal) / 0,267 (dur)** contre MLP 0,447/0,303 et linéaire 0,318/0,249. Le 0,997 old/new **ne tient pas** ; reste une tête de secours rapide, pas la meilleure. |
| **3** | **SAE TopK post-hoc** pour les marques / features de reconnaissance | **Mesurée** (phase 1, 5 graines) | Encodeur 48→192 ≈ 9 408 p, ~9,2 k MACs/jeton (~2 % adaptateur) ; encodeur seul en inférence | Pureté-analogue **0,794 vs 0,762** (+0,032 ; 4/5), contraste **0,599 vs 0,469** (+0,129 ; 4/5) ; lecture concat ridge 0,780 vs 0,764, mais **sous la tête Adam 0,816** ; SAE seule perd (0,685). **Gain modeste, cible pureté.** |
| **4** | **Plasticité homéostatique par neurone** : resets SNR + AdaLin | **Mesurée** pour SNR : effet **nul** sur 6 tâches ; AdaLin non testé | SNR : 1 scalaire/neurone, 0 MAC ; AdaLin : +1 param/neurone (≤ 4 842 p) | Tâche 0,766 vs 0,768 ; routeur 0,371 vs 0,361 ; pureté 0,416 vs 0,430 ; **0 neurone mort** dans les deux bras. **Pas prioritaire** ; seulement sur flux longs (≥ 12 tâches). |

**Écartés après test sur le vrai socle (phase 4) :**
- **Adaptateur dense étroit 48→134→48** : sur le banc synthétique (phase 3) il tenait 0,8599 à
  MACs égaux, mais sur le vrai socle P.U.L.S.E. il perd **+0,2547 bpc test externe** (SE 0,0036 ;
  0/3 graines) et de +0,250 à +0,261 sur val_full, test40 et test large contre la référence 4842 ;
  le critère « pas plus de 0,005 bpc perdu » est très loin d'être tenu. MACs ÷ 4,00 et params
  ÷ 4,07 sur le papier, mais bpc inacceptable dans ce protocole.
- **Petit MoE épars (6 experts, top-2, λ=0,01)** sur le vrai socle : **+0,2311 bpc test externe**
  (SE 0,0025 ; 0/3) contre la référence 4842, +0,217 à +0,233 sur les autres bancs. Le routage
  équilibré ne sauve pas le bpc.

**Écartés après test en phase 2 :**
- **PKM comme adaptateur** : 0,668 (dot-product) / 0,756 (clés cosinus) contre 0,841 pour le dense,
  0/5 graines devant ; effondrement du routage (17 à 46 slots top-1 utilisés sur 1 024).
- **SRTS-BCe 10 scalaires** pour le refus : ECE correcte mais précision acceptée et couverture
  inférieures à la température simple à 1 paramètre.
- **PKM uniquement pour la table de clés de reconnaissance** : non testé comme tel ; la table
  produit reste un plan d'intégration, pas un résultat.

**Portée des mesures** : les propositions 1–4 sont mesurées sur le banc synthétique du sprint de
reconnaissance (16 dimensions, 6 tâches, un étage caché de 64 neurones ; 10 versions proches pour
la phase 2). La phase 3 a mesuré les MACs sur l'architecture réelle de P.U.L.S.E. v7 : 605 538 p
vérifiés, dont 469 722 p (77,57 %) dans l'adaptateur 48→4842→48, qui porte **77,13 % des MACs du
forward** (602 688 MACs/jeton au total, 464 832 pour l'adaptateur). La phase 4 a entraîné pour de
vrai quatre adaptateurs (4842, 134, 460, MoE6) sur le vrai socle figé P.U.L.S.E. v7 (checkpoints
base_s0..2, 3 graines, 400 pas, lots identiques, AdamW lr 3e-3), puis évalué les quatre bancs du
projet : val_full, test40, test large v3, test externe v6. Le protocole complet d'entraînement
P.U.L.S.E. (base dégelée, milliers de pas) n'a pas été lancé ; le bpc du modèle complet et le
temps CPU réel ne sont pas mesurés.

### Réponses directes aux 3 questions de la phase 2

1. **Hypothèse 2 (MoE ou PKM contre l'adaptateur dense)** — *réponse de phase 2, corrigée par la
   phase 3 ci-dessous* : le **petit MoE** gagne **+3,0 points**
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

### Réponses directes aux 3 questions de la phase 3

1. **Équilibrage du MoE** : la perte différentiable **fonctionne** — 12/12 experts servent à
   λ=0,01 et 0,05 (11,2/12 à λ=0,001), charge max 0,37 → 0,21–0,28, entropie 0,84 → 0,85–0,88,
   NMI tâche-expert 0,068 → **0,236–0,243** (hasard ≈ 0,010) : spécialisation par tâche réelle mais
   partielle (~8 experts distincts par tâche). **Mais le gain d'exactitude disparaît** : 0,871
   (legacy) → **0,8133** (λ=0,001, 0/5), **0,8323** (λ=0,01, 0/5), **0,8255** (λ=0,05, 2/5) ;
   tous sous le dense134 (0,8599) à MACs égaux. Corrélation sur 20 points MoE :
   vivants~exactitude r=−0,476, NMI~exactitude r=−0,433.
2. **Effet de capacité** : **le gain du MoE n'est pas un effet épars robuste**. À MACs actifs
   égaux, le dense134 (17 350 p, 3,4× moins de paramètres que le MoE) fait **0,8599** ; le MoE
   legacy ne le dépasse que de **+0,0108 (2/5 graines)**. Le +0,030 contre dense512 venait surtout
   de la largeur 512 trop grande (dense134 dépasse dense512 de +0,0194, 3/5 ; dense460 de +0,0077,
   4/5). Le MoE legacy garde +0,0225 (4/5) contre dense460 (mêmes paramètres, 3,43× plus de MACs),
   mais c'est le régime à 7 experts morts ; les MoE équilibrés perdent contre dense460 (−0,0349,
   −0,0159, −0,0227).
3. **Coût sur le vrai socle P.U.L.S.E.** : mesuré sur l'architecture v7 (forward 1×128,
   FlopCounter, FLOPs/2 = MACs, aucun poids chargé) : **602 688 MACs/jeton** au total, dont
   464 832 pour l'adaptateur 4842 (77,13 %) et 137 856 pour le reste. Le MoE 12 experts top-2
   (d=48) ferait 12 864 MACs/jeton d'adaptateur (÷ 36,1), **150 720 MACs/jeton au total (÷ 4,00)**
   et 180 484 params (÷ 3,35). **Mais dense134 (48→134→48) fait exactement les mêmes
   150 720 MACs/jeton avec 148 862 params (13 046 pour l'adaptateur), soit 3,4× moins de
   paramètres que le MoE 12.** Estimation : le    forward est divisé par ~4 ; backward ≈ 2× forward
   suppose le même rapport ; **aucun temps CPU mesuré**, surcoût des petites opérations MoE inconnu.

### Réponse directe à la question de la phase 4 — le dense étroit tient-il le bpc ?

**Non, pas sur le vrai socle.** 3 graines (0–2), 400 pas, socle figé, mêmes lots (2801–3200),
même lr (3e-3), 4 bras ; critère : dense134 ne perd pas plus de 0,005 bpc sur test externe contre
ref4842. Résultat apparié test externe : **dense134 − ref4842 = +0,2547 bpc (SE 0,0036 ; 0/3
graines gagnantes)** — 51× le seuil. dense460 : +0,1031 (SE 0,0016 ; 0/3) ; moe6 : +0,2311
(SE 0,0025 ; 0/3). Sur val_full, test40 et test large, dense134 perd +0,250 à +0,261 bpc (0/3).
Le contrôle de capacité du banc synthétique **ne se transpose pas** : la piste dense étroit est
abandonnée pour le vrai P.U.L.S.E. dans ce protocole. Voir §3 et §1.5.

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
    `moe` (expert partagé 64→64→64 + 12 experts 64→32→64, top-2, sortie zéro-init, 59 404 p) — la
    « perte d'équilibrage 0,01 » de la phase 2 était calculée sous `torch.no_grad()` (gradient
    nul) : **aucun équilibrage effectif**, corrigé en phase 3 (§1.4) ; `pkm` (clés-produits 32×32 = 1 024 slots de valeurs 64-d, clés point,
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

### 1.4 Phase 3 — équilibrage réel, contrôles de capacité, MACs du socle

- **Correction phase 2** : dans `MoEAdapter.forward`, la perte Switch `E·Σ f_i·P_i` était sous
  `with torch.no_grad()` ; ajoutée à la perte dans `train_task`, elle n'avait aucun `grad_fn` et
  n'apportait **aucun gradient**. Les poids du MoE étaient donc ceux d'un MoE sans équilibrage
  (les entraînements étant par ailleurs identiques, les chiffres de `plateau_adapter_moe.json`
  restent valides comme référence « legacy », 0,8707).
- **Perte d'équilibrage réelle (`code/moe_lb_exp.py`, `--lam`)** : perte différentiable
  `E·Σ_e (P̄_e − 1/E)² + E·Σ_e (S̄_e − 1/E)²` où `P̄_e` est la probabilité moyenne de la porte et
  `S̄_e` la charge douce moyenne (poids top-2 routés vers e) ; elle pousse vers l'uniforme même les
  experts jamais sélectionnés (la perte Switch à f_i=0 ne le faisait pas). Testée à
  **λ = 0,001 / 0,01 / 0,05**, 5 graines 0–4, même banc, même budget 150+150 pas, mêmes modules
  (59 404 p, 17 152 MACs/jeton). Mesures : `mesures/plateau_moe_lb_{0p001,0p01,0p05}.json`.
- **Métriques de routage** : experts utilisés (part top-1 > 0) et morts (< 0,5 %), charge max,
  entropie normalisée de la charge top-1 et de la charge douce top-2, **NMI tâche × expert**
  (information mutuelle des comptes top-1 / H(tâche), avec moyenne de 40 permutations comme
  hasard), part majoritaire d'expert par tâche (et son hasard par permutation), pureté expert×tâche.
- **Contrôles de capacité (`code/adapter_exp.py`, bras `dense134` et `dense460`)** : même
  protocole, mêmes graines. `dense134` = 64→134→64 (17 350 p, 17 152 MACs/jeton, soit exactement
  les MACs actifs du MoE) ; `dense460` = 64→460→64 (59 404 p, 58 880 MACs/jeton, soit exactement
  les paramètres totaux du MoE). Mesures : `mesures/plateau_adapter_dense134.json`,
  `plateau_adapter_dense460.json`.
- **MACs et paramètres du vrai socle (`code/pulse_macs.py`)** : instancie la configuration v7
  exacte depuis `repo/agents/assemblage-v7/vendor/socle_e1/pulse` (`d_model=48`, `n_heads=2`,
  `n_subspaces=2`, `tie_output=True`, `adapter_hidden=4842`, `vocab_size=1024`, `seq_len=128`),
  sans charger de poids et sans entraînement ; vérifie 605 538 p au total, 469 722 p d'adaptateur,
  135 816 p sans adaptateur ; compte les FLOPs d'un forward 1×128 avec
  `torch.utils.flop_counter.FlopCounterMode` (calibré sur `Linear(48,4842)` : FLOPs = 2×MACs ;
  contrôle croisé base = modèle sans adaptateur, écart 0). Mesure : `mesures/plateau_pulse_macs.json`.
  Aucune mesure de temps.
- **Agrégation** : `code/aggregate_step3.py` → `mesures/synthese_step3.json`.

### 1.5 Phase 4 — test court sur le vrai socle P.U.L.S.E. (bpc)

- **Script** : `code/socle_adapter_exp.py` (`--part train|eval --seed 0..2 --steps 400`).
  Checkpoints réels `repo/agents/assemblage-v7/work/base/base_s{0,1,2}.pt` (P.U.L.S.E. v7,
  605 538 p dont l'adaptateur 4842 entraîné 2800 pas), config `make_cfg` du projet.
- **Socle figé** : emb, memory, CTM, refine, branches, head, norm, aux_scale gelés
  (`requires_grad=False`, mode eval). L'adaptateur d'origine du checkpoint est **retiré** et
  remplacé par un adaptateur neuf par bras, sortie zéro-initialisée, même graine d'init
  (`torch.manual_seed(seed)`) : `ref4842` = ResidualAdapter(48, 4842), `dense134`,
  `dense460`, `moe6` = MoE 1 partagé 48→64→48 + 6 experts 48→32→48, top-2, porte 48→6, perte
  d'équilibrage différentiable λ=0,01 (même classe que phase 3 : 25 462 p, 12 576 MACs/jeton).
  L'adaptateur d'origine 2800 pas est évalué à côté comme contexte (`base_orig`), hors
  comparaison 400 pas.
- **Entraînement apparié** : 400 pas, lots `token_batch(data, 8, 128, 2801..3200, seed)`
  identiques pour les 4 bras, même seed que la graine ; AdamW lr 3e-3, weight_decay 0,01,
  clip 1,0 ; CE_LM (+0,01×aux pour moe6). La sortie du trunk figé `(h, aux_logits)` est calculée
  une seule fois par lot puis partagée par les 4 bras (chacun a son optimiseur) : mathématiquement
  identique à 4 runs séparés (vérifié au bit près par `--smoke`, écart max 0,0 avec le forward
  direct). Un processus par graine et par phase (train puis eval), 1 thread, `MemoryGuard`
  5,80 Go.
- **Évaluation** : mêmes maths que `common.evaluate_val_batched` / `evaluate_phrases_batched` —
  `val_full` (4101 fenêtres), test40, test large v3 (275 phrases), test externe v6 (462 phrases),
  tokenisation et padding identiques. Contrôle : `base_orig` redonne les bpc du checkpoint au bit
  près (val_diff = 0,0 ; test40_diff ≤ 4,8e-8 pour les 3 graines). Aucun temps machine enregistré.
- **Agrégation** : `code/aggregate_socle.py` → `mesures/synthese_socle.json` (écarts appariés
  bras − ref4842, SE = écart-type apparié / √3, nombre de graines gagnantes).

### 1.6 Limites communes

Banc synthétique (16-d, 6 tâches, 64 neurones, 5 graines) pour les propositions 1–5 ; l'adaptateur
de test y est réduit à 512 unités cachées (au lieu de 4 842) ; la version « old/new » de la phase 1
n'utilisait que 2 versions, la phase 2 teste 10 versions mais toujours des instantanés
d'activations, pas un flux en ligne ; les tailles acceptées par les portes de calibration sont
petites (≤ 4 % des 960 exemples de test) ; les contrôles de capacité et l'équilibrage MoE sont
mesurés sur 5 graines (écarts-types 0,015–0,064). La phase 4 teste le vrai socle P.U.L.S.E. v7
mais seulement en protocole court : 3 graines, 400 pas, socle figé, adaptateur neuf (la référence
4842 réentraînée 400 pas reste sous l'adaptateur d'origine du checkpoint), lr unique 3e-3 non
réglé par largeur, pas de base dégelée ni de protocole complet. Les MACs P.U.L.S.E. sont comptés
sur l'architecture instanciée sans poids et sans temps CPU.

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
Nous testons 1 partagé (64→64→64) + 12 experts (64→32→64), top-2, avec perte d'équilibrage
(différentiable en phase 3 ; celle de la phase 2 était sous `no_grad`, donc sans effet).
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
| `dense134` 64→134→64 (contrôle, mêmes MACs que MoE) | 17 350 | **17 152** | 1× (÷ 3,82 vs dense512) | ≈ 0,07 Mo |
| `dense460` 64→460→64 (contrôle, mêmes params que MoE) | 59 404 | 58 880 | ÷ 1,11 | ≈ 0,24 Mo |
| `pkm` 32×32 slots × 64, clés point, top-8, proj. sortie 64→64 | 72 800 | 7 680 | ÷ 8,53 | ≈ 0,29 Mo |
| `pkm_cos` idem avec clés cosinus + échelle apprenable | 72 801 | 7 680 | ÷ 8,53 | ≈ 0,29 Mo |

- Ces nombres sont **mesurés/comptés sur le banc** (params = somme des tenseurs, MACs = formule de
  la couche, biais exclus). En phase 3, le socle P.U.L.S.E. réel a été instrumenté (architecture
  v7, forward 1×128, FlopCounter, sans poids ni entraînement) : **602 688 MACs/jeton au total**,
  dont **464 832 pour l'adaptateur 4842 (77,13 %)** et 137 856 pour le reste ; 605 538 p dont
  469 722 p d'adaptateur (77,57 %). Le MoE 12 experts transposé à d=48 (partagé 48→64→48 +
  12 experts 48→32→48, top-2, porte 48→12) a **44 668 p**, **12 864 MACs/jeton d'adaptateur**
  (÷ 36,1) et **150 720 MACs/jeton au total (÷ 4,00)** pour 180 484 p (÷ 3,35). Le contrôle
  dense 48→134→48 a 13 046 p d'adaptateur et **les mêmes 150 720 MACs/jeton** (148 862 p au
  total) : moins de paramètres que le MoE pour le même coût.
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
    auxiliaire d'équilibrage **différentiable** (importance + charge douce, vérifiée par
    `requires_grad` ; pas de `no_grad`) et `z-loss` sur les logits de porte ; surveiller
    `experts morts`, charge max par expert, NMI tâche×expert et norme de sortie.
  - **Leçon du banc (phases 2–3)** : sans équilibrage effectif, 7 experts sur 12 sont morts et
    toutes les tâches routent vers les mêmes 5 experts (exactitude 0,8707). Avec une vraie perte
    différentiable, les 12 experts servent et les tâches se spécialisent (NMI 0,24), mais
    l'exactitude tombe à 0,813–0,832, sous un simple dense 48→134→48 à MACs égaux (0,860).
    **Tester d'abord le dense étroit comme contrôle** ; n'essayer le MoE que s'il le bat à MACs
    égaux sur P.U.L.S.E., avec routage équilibré et 4–6 experts. **Phase 4 (vrai socle)** : ce
    contrôle ne tient pas — dense134 perd +0,255 bpc externe contre 4842 à budget égal (0/3) et
    dense460 +0,103 ; le MoE6 équilibré +0,231. Le large adaptateur reste requis pour le bpc dans
    ce protocole court.
- **Couche de reconnaissance (plan non testé)** : table PKM `recon.K1, K2 ∈ R^{32×16}`,
  `V ∈ R^{1024×48}`, requête `W_q: 48→32` coupée en deux moitiés de 16 ; score
  `s_ij = q1·K1[i] + q2·K2[j]`, top-k (k=8). Pour une clé `(symbole, version)`,
  `id = idx_symbole × 32 + version`, `i = id // 32`, `j = id % 32` : bijection sans collision
  jusqu'à 1 024 paires (m=32). Le lookup coûte ~2 k MACs/jeton. Vu l'échec du PKM comme adaptateur,
  cette table ne doit être essayée que sur un vrai besoin de mémoire (beaucoup de clés), pas pour
  remplacer la tête de clé actuelle ; `CE_key` coûte 0,0022–0,0036 bpc en v7.

### Risques

- **Effondrement du routage sans équilibrage (observé)** : 7/12 experts morts, charge max
  0,33–0,41, NMI tâche-expert 0,068. Avec la perte d'équilibrage réelle (phase 3) : 12/12 experts
  vivants, charge max 0,21–0,28, NMI 0,24, mais **exactitude 0,813–0,832 contre 0,871 avant et
  0,860 pour dense134** : le routage sain coûte le gain.
- **Contrôle de capacité (phase 3)** : le gain de +0,030 vs dense512 n'est pas un effet épars
  robuste : dense134 (mêmes MACs, 3,4× moins de paramètres que le MoE) fait 0,860 ; le MoE legacy
  ne le dépasse que de +0,011 (2/5 graines), et tous les MoE équilibrés sont en dessous.
- **Test vrai socle (phase 4, observé)** : à 3 graines × 400 pas sur socle figé, dense134 perd
  +0,2547 bpc (SE 0,0036 ; 0/3) sur test externe contre la référence 4842 réentraînée ; dense460
  +0,1031 ; MoE6 équilibré +0,2311. Le critère de +0,005 échoue ; la largeur 4842 reste requise
  dans ce protocole.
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
- **Verdict phase 2** : l'hypothèse « un petit MoE épars remplace l'adaptateur dense » est
  **soutenue sur ce banc** (+3 points d'exactitude à 3,8× moins de MACs), mais le routage n'est
  pas propre (7/12 experts morts, peu de spécialisation) et le résultat n'est **pas testé sur
  P.U.L.S.E.** Le PKM comme adaptateur est **rejeté**. Ce verdict de phase 2 est **corrigé par la
  phase 3 ci-dessous** : le gain ne survit ni à l'équilibrage réel ni au contrôle de capacité
  dense134 ; le test sur checkpoints P.U.L.S.E. reste non exécuté.

Reproduire :

```bash
cd agents/veille-couches-plasticite/code
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
for arm in ctrl dense moe pkm pkm_cos; do
  python -B adapter_exp.py --arm "$arm" --seeds 0 1 2 3 4 --out ../mesures
done
python -B aggregate_plateau.py
```

### Test phase 3 — équilibrage réel, contrôles de capacité (5 graines, même banc, sans temps machine)

**1) Équilibrage du MoE.** Perte différentiable importance + charge douce ; mêmes 59 404 p,
17 152 MACs/jeton. `moe_legacy` = phase 2, aux sous `no_grad` (aucun gradient d'équilibrage).

| Bras | Exactitude full (moy. ± écart-type) | Experts vivants / 12 | Morts (<0,5 %) | Charge max | Entropie top-1 | Entropie douce top-2 | NMI tâche×expert (hasard) | Part maj. par tâche (hasard) | Routeur | Pureté |
|---|---|---|---|---|---|---|---|---|---|---|
| `moe_legacy` (phase 2, sans équilibrage effectif) | **0,8707 ± 0,0217** | 5–6 (moy. 5,2) | 7 | 0,369 | 0,838 | — | 0,068 (≈0,004) | 0,421 | 0,397 | 0,406 |
| `moe` λ=0,001 | 0,8133 ± 0,0356 | 11,2 (11–12) | 1,6 | 0,263 | 0,817 | 0,855 | 0,237 (0,010) | 0,367 (0,268) | 0,422 | 0,489 |
| `moe` λ=0,01 | 0,8323 ± 0,0151 | **12,0 (12/12 chaque graine)** | 0,2 | 0,210 | 0,882 | 0,912 | 0,236 (0,011) | 0,309 (0,218) | 0,407 | 0,426 |
| `moe` λ=0,05 | 0,8255 ± 0,0639 | **12,0 (12/12 chaque graine)** | 0,6 | 0,284 | 0,851 | 0,883 | 0,243 (0,010) | 0,355 (0,286) | 0,415 | 0,398 |

- **Le routage s'équilibre et se spécialise** : à λ=0,01/0,05 les 12 experts servent à chaque
  graine, la charge max tombe de 0,37 à 0,21–0,28, l'entropie monte à 0,85–0,88, et la NMI
  tâche×expert passe de 0,068 à **0,236–0,243** contre ~0,010 au hasard : les tâches préfèrent des
  experts différents, mais chaque tâche utilise encore ~8 experts distincts sur 12 (spécialisation
  partielle). À λ=0,001, 11,2 experts servent en moyenne (1,6 « morts » < 0,5 %).
- **Le gain d'exactitude ne tient pas** : le MoE équilibré tombe à 0,8133 / 0,8323 / 0,8255.
  Écarts appariés vs `moe_legacy` : **−0,0574 (0/5)**, **−0,0384 (0/5)**, **−0,0452 (2/5)**. À
  λ=0,05 la variance explose (une graine à 0,728 ; sd 0,064). Sur les 20 points MoE (legacy +
  3 λ × 5 graines), la corrélation nombre d'experts vivants ~ exactitude est **r = −0,476** et
  NMI ~ exactitude **r = −0,433** : dans ces runs, plus d'experts vivants et plus de spécialisation
  vont avec **moins** d'exactitude.
- Les MACs actifs (17 152) et les paramètres (59 404) ne changent pas avec λ : le coût est constant,
  seul le routage change, et il change contre l'exactitude.

**2) Contrôles de capacité.** Même banc, mêmes 5 graines, même protocole 150+150 pas.

| Bras | Params | MACs/jeton | Exactitude full (moy. ± sd) | Paire 01 | Routeur | Pureté |
|---|---|---|---|---|---|---|
| `ctrl` | 0 | 0 | 0,8341 ± 0,0444 | 0,984 | 0,361 | 0,430 |
| `dense` 64→512→64 | 66 112 | 65 536 | 0,8405 ± 0,0312 | 0,858 | 0,366 | 0,394 |
| `dense134` 64→134→64 (mêmes MACs que MoE) | **17 350** | **17 152** | **0,8599 ± 0,0188** | 0,866 | 0,380 | 0,422 |
| `dense460` 64→460→64 (mêmes params que MoE) | **59 404** | 58 880 | 0,8482 ± 0,0256 | 0,857 | 0,377 | 0,392 |
| `moe_legacy` (phase 2) | 59 404 | 17 152 | 0,8707 ± 0,0217 | 0,861 | 0,397 | 0,406 |

| Comparaison appariée | Écart moyen | Graines où le premier gagne |
|---|---|---|
| `moe_legacy` − `dense134` | +0,0108 | **2/5** |
| `moe_legacy` − `dense460` | +0,0225 | 4/5 |
| `moe_legacy` − `dense` 512 | +0,0302 | 4/5 |
| `dense134` − `dense` 512 | +0,0194 | 3/5 |
| `dense460` − `dense` 512 | +0,0077 | 4/5 |
| `dense134` − `ctrl` | +0,0258 | 3/5 |
| `dense460` − `dense134` | −0,0117 | 2/5 |
| `moe` λ=0,001 − `dense134` | −0,0466 | 0/5 |
| `moe` λ=0,01 − `dense134` | −0,0276 | 0/5 |
| `moe` λ=0,05 − `dense134` | −0,0344 | 1/5 |

- **Le +0,030 du MoE contre dense512 n'est pas un effet épars démontré** : à MACs actifs égaux,
  le dense134 (3,4× moins de paramètres que le MoE, 17 350 p contre 59 404) fait 0,860 ; le MoE
  legacy ne le dépasse que de +0,011, sur 2/5 graines. Le dense134 dépasse aussi dense512 de
  +0,019 (3/5) : sur ce banc, **réduire la largeur dense est déjà un gain**, et le dense460 (mêmes
  paramètres que le MoE) ne fait pas mieux que dense134. Face au dense460, le MoE legacy garde
  +0,0225 (4/5) mais c'est le régime à 7 experts morts ; les MoE équilibrés perdent contre
  dense460 (−0,0349, −0,0159, −0,0227) et contre dense134.
- **Verdict phase 3** : l'équilibrage **réussit** (tous les experts servent, spécialisation par
  tâche réelle), mais **le gain du MoE disparaît** (0,871 → 0,813–0,832, sous dense134 0,860) ;
  et le contrôle de capacité montre que le gain initial contre dense512 provenait surtout d'une
  largeur dense trop grande, pas d'un avantage de routage épars. Sur ce banc, **un adaptateur dense
  étroit 64→134→64 est le meilleur compromis mesuré** (0,860 pour 17 350 p / 17 152 MACs).
- **Coût mesuré sur le socle réel** (architecture v7, 1 forward 1×128, sans poids ni entraînement,
  voir §1.4) :

| Adaptateur (d=48) | Params adaptateur | Params totaux P.U.L.S.E. | MACs adaptateur/jeton | MACs totaux/jeton | MACs vs actuel | Params vs actuel |
|---|---|---|---|---|---|---|
| `dense` 48→4842→48 actuel | 469 722 | 605 538 | 464 832 | 602 688 | 1× | 1× |
| `moe` 12 experts top-2 | 44 668 | 180 484 | 12 864 | **150 720** | **×0,250 (÷ 4,00)** | ×0,298 (÷ 3,35) |
| `moe` 6 experts top-2 | 25 462 | 161 278 | 12 576 | 150 432 | ×0,250 | ×0,266 (÷ 3,75) |
| `dense` 48→134→48 | **13 046** | **148 862** | 12 864 | **150 720** | **×0,250 (÷ 4,00)** | **×0,246 (÷ 4,07)** |
| `dense` 48→460→48 | 44 668 | 180 484 | 44 160 | 182 016 | ×0,302 | ×0,298 |
| `dense` 48→262→48 | 25 462 | 161 278 | 25 152 | 163 008 | ×0,270 | ×0,266 |

- Le socle actuel : 602 688 MACs/jeton au total (base 137 856 + adaptateur 464 832), soit
  **77,13 % des MACs du forward** dans l'adaptateur 48→4842→48 (et 77,57 % des paramètres).
  Remplacer par le MoE 12 experts divise les MACs du forward par **4,00** et les paramètres
  totaux par 3,35 ; mais **dense 134 fait exactement les mêmes MACs avec 3,4× moins de paramètres
  que le MoE 12** (148 862 p au total contre 180 484). Estimation honnête : à forward+backward ≈ 3×
  forward (supposition standard, non mesurée ici), le coût par pas d'entraînement suivrait le même
  rapport ~×0,25 ; **aucun temps CPU n'a été mesuré** et le surcoût des petites opérations MoE
  (boucle sur les experts, scatter) n'est pas compté dans les MACs. Sans entraînement sur P.U.L.S.E.,
  le bpc reste inconnu.

Reproduire (phase 3 ; un processus par bras, 1 thread, sans mesure de temps) :

```bash
cd agents/veille-couches-plasticite/code
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
for lam in 0.001 0.01 0.05; do
  python -B moe_lb_exp.py --lam "$lam" --seeds 0 1 2 3 4 --out ../mesures
done
for arm in dense134 dense460; do
  python -B adapter_exp.py --arm "$arm" --seeds 0 1 2 3 4 --out ../mesures
done
python -B pulse_macs.py
python -B aggregate_step3.py
```

Note : `plateau_adapter_moe.json` (phase 2) se reproduit avec
`python -B adapter_exp.py --arm moe --aux 0.01 --aux-mode switch_detached --seeds 0 1 2 3 4 --out ../mesures`.

### Test phase 4 — adaptateur étroit sur le VRAI socle P.U.L.S.E. (3 graines, 400 pas, socle figé)

Protocole détaillé §1.5. bpc plus bas = mieux ; `base_orig` = adaptateur 4842 d'origine du
checkpoint (2800 pas), hors comparaison ; `ref4842` = adaptateur 4842 neuf réentraîné 400 pas ;
chaque autre bras = même protocole 400 pas. Moyennes ± écart-type sur 3 graines.

| Banc | base_orig (2800 pas) | ref4842 (400 pas) | dense134 | dense460 | moe6 |
|---|---|---|---|---|---|
| val_full | 1,970377 | 2,065144 ± 0,007826 | 2,321731 ± 0,004932 | 2,169497 ± 0,007591 | 2,297328 ± 0,006250 |
| test40 | 2,185494 | 2,280218 ± 0,007606 | 2,530469 ± 0,012362 | 2,378873 ± 0,003307 | 2,497212 ± 0,011828 |
| test large v3 | 1,989645 | 2,086248 ± 0,008340 | 2,347759 ± 0,007066 | 2,191172 ± 0,007681 | 2,319670 ± 0,007902 |
| test externe v6 | 1,959479 | 2,053451 ± 0,007328 | 2,308179 ± 0,001480 | 2,156592 ± 0,007288 | 2,284531 ± 0,004180 |

Écarts appariés contre ref4842 (bras − ref ; négatif = mieux ; SE = sd apparié / √3) :

| Bras | val_full | test40 | test large | test externe | Graines gagnantes (test ext.) |
|---|---|---|---|---|---|
| `dense134` − `ref4842` | +0,256587 (SE 0,002849 ; 0/3) | +0,250251 (SE 0,003287 ; 0/3) | +0,261510 (SE 0,002048 ; 0/3) | **+0,254728 (SE 0,003557 ; 0/3)** | **0/3** |
| `dense460` − `ref4842` | +0,104353 (SE 0,001451 ; 0/3) | +0,098655 (SE 0,003336 ; 0/3) | +0,104924 (SE 0,001310 ; 0/3) | +0,103141 (SE 0,001639 ; 0/3) | 0/3 |
| `moe6` − `ref4842` | +0,232184 (SE 0,002904 ; 0/3) | +0,216995 (SE 0,002664 ; 0/3) | +0,233421 (SE 0,002504 ; 0/3) | +0,231081 (SE 0,002454 ; 0/3) | 0/3 |

- **Critère** : dense134 ne perd pas plus de 0,005 bpc sur test externe contre ref4842. Mesuré :
  **+0,2547 bpc, 0/3 graines, SE 0,0036** → critère **non tenu**, d'un facteur ≈ 51. Sur tous les
  bancs, dense134 perd +0,25 à +0,26 bpc ; dense460 +0,10 ; moe6 +0,22 à +0,23 ; aucun bras ne
  gagne une seule graine.
- **Contexte** : tous les adaptateurs neufs sont sous `base_orig` (adaptateur 4842 entraîné
  2800 pas avec le socle). Écart test externe vs base_orig : ref4842 +0,0939 ; dense460 +0,1971 ;
  dense134 +0,3487 ; moe6 +0,3251. Même la référence 4842 réentraînée 400 pas n'a pas rattrapé
  l'adaptateur d'origine : le protocole mesure le réapprentissage à budget égal sur socle figé,
  pas le bpc final du modèle complet. La perte d'entraînement finale (moyenne 3 graines) suit le
  même ordre : ref 3,834 ; dense460 4,055 ; moe6 4,338 ; dense134 4,392.
- **Verdict honnête** : **le dense étroit ne tient pas le bpc sur le vrai socle**. Le contrôle de
  capacité du banc synthétique (0,860 pour dense 134) ne se transpose pas à P.U.L.S.E. ; le MoE 6
  experts équilibré ne tient pas non plus (+0,231 bpc externe). Dans ce protocole, l'adaptateur
  large 48→4842→48 reste nécessaire pour le bpc. Limites : 400 pas, lr unique 3e-3 non réglé par
  bras, socle figé, 3 graines ; un entraînement plus long ou un lr plus fort pour les petits
  adaptateurs pourrait réduire l'écart, mais il faudrait aussi le faire pour la référence, et
  rien ne garantit un retour sous +0,005. À confirmer sur le protocole complet (base dégelée) ;
  le bpc final du modèle complet et le temps CPU réel ne sont pas mesurés.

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
| **Adaptateur étroit 48→134→48 (et 460, MoE6) sur le vrai socle** | Test phase 4 (socle réel v7, 3 graines, 400 pas) | **Mesuré et écarté sur le vrai socle** : dense134 +0,2547 bpc test externe (SE 0,0036 ; 0/3) contre ref4842, dense460 +0,1031, MoE6 équilibré +0,2311 ; critère ≤ +0,005 non tenu. Le contrôle de capacité du banc synthétique ne se transpose pas. |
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

1. **Test P.U.L.S.E. : court seul, pas le protocole complet.** Les propositions 1–4 restent
   mesurées sur le banc synthétique à 64 neurones ; la phase 3 a compté les MACs sur
   l'architecture réelle v7 ; la phase 4 a entraîné quatre adaptateurs sur le vrai socle figé
   (3 graines, 400 pas) et mesuré les 4 bancs du projet. Le protocole complet (base dégelée,
   milliers de pas), le temps CPU réel et le comportement en ligne ne sont pas testés.
2. **MoE adaptateur (écarté sur le vrai socle)** : sans équilibrage effectif, 0,8707 (+0,030 vs
   dense512 ; 4/5) mais 5–6 experts utilisés sur 12 et NMI 0,068. Avec la perte différentiable
   réelle (phase 3), 12/12 experts servent et la NMI monte à 0,24, mais l'exactitude du banc tombe
   à 0,813–0,832. Sur le vrai socle (phase 4), le MoE6 équilibré (λ=0,01) perd **+0,2311 bpc**
   test externe (SE 0,0025 ; 0/3) contre la référence 4842. On ne sait pas si une autre forme
   d'équilibrage, plus de pas ou la base dégelée changerait le verdict ; non testé.
3. **Adaptateur dense étroit 48→134→48 (écarté sur le vrai socle)** : sur le banc il fait 0,8599
   (3/5 vs dense512 ; +0,0108 vs MoE legacy sur 2/5) et coupe les MACs du forward par 4,00, mais
   sur le vrai socle P.U.L.S.E. (phase 4) il perd **+0,2547 bpc** test externe (SE 0,0036 ; 0/3)
   contre la référence 4842, et +0,250 à +0,261 sur les autres bancs ; dense460 perd +0,1031.
   Le critère ≤ +0,005 n'est pas tenu. Reste à voir si un entraînement plus long, un lr différent
   ou la base dégelée réduirait l'écart ; non testé, et rien ne garantit un retour sous +0,005.
4. **PKM** : rejeté comme adaptateur sur ce banc (0,668/0,756 vs 0,841 ; 17–46 slots top-1
   utilisés en moyenne sur 1 024, 7 à 62 selon la graine et la variante).
   On ne sait pas si un autre schéma (normalisation, température, initialisation, beaucoup plus de
   données) le sauverait ; ce n'est pas testé. La table de clés-produits pour la reconnaissance
   reste une hypothèse non testée.
5. **Tête à poids rapides** : sur 10 versions proches elle ne bat pas le MLP (0,362 vs 0,447
   normal ; 0,267 vs 0,303 dur) ; on n'a pas testé de RFF plus large (1 024, 2 048) ni de tête MLP
   à poids rapides. Le plafond de séparabilité des versions (~0,45 normal, ~0,30 dur) est dans le
   caché, pas dans la tête.
6. **Calibration** : elle corrige l'ECE et la précision acceptée, mais la couverture à 80 % de
   précision reste 3,8 % (normal) et 0,5 % (dur), sur 960 exemples de test (~36 et ~5 exemples
   acceptés) → chiffres bruités. Elle n'a pas été testée sur un flux en ligne (dérive entre
   versions) ni sur les tâches en phase 2. La variante `risk_platt10` n'est pas le code officiel
   SRTS.
7. **Gain de la SAE** : pureté +0,032 / contraste +0,129 est modeste, une graine sur cinq est
   négative, la lecture concat reste sous la tête Adam ; non retestée sur 10 versions ; l'effet sur
   la stabilité des marques dans le temps (dérive des features) n'est pas testé.
8. **Plasticité** : l'effet nul de SNR sur 6 tâches ne dit rien des flux longs ; AdaLin n'est pas
   testé ; l'effet sur le caché 4 842 de P.U.L.S.E. est inconnu.
9. **Horizon** : FwPKM, FWEM, Nested Learning/HOPE, MIRAS n'ont pas de code officiel ou pas de
   test à petite échelle ; ils restent des signaux de veille.

---

## 10. Reproduction et fichiers

```
agents/veille-couches-plasticite/
  RAPPORT.md                      ce document
  code/proto.py                   phase 1 : 3 expériences (faast, sae, snr)
  code/adapter_exp.py             phases 2–3 : adaptateur dense / MoE (aux différentiable + legacy) /
                                  PKM / PKM cosinus, contrôles dense134 et dense460
  code/moe_lb_exp.py              phase 3 : équilibrage MoE λ=0,001/0,01/0,05, spécialisation tâche×expert
  code/pulse_macs.py              phase 3 : MACs et params du socle P.U.L.S.E. réel (sans entraînement)
  code/socle_adapter_exp.py       phase 4 : adaptateurs 4842/134/460/MoE6 sur le vrai socle P.U.L.S.E.
  code/aggregate_socle.py         phase 4 : écarts appariés et SE -> mesures/synthese_socle.json
  code/versions_calib_exp.py      phase 2 : 10 versions (têtes rapides) + calibration
  code/aggregate_plateau.py       agrégation phase 2 -> mesures/synthese_plateau.json
  code/aggregate_step3.py         agrégation phase 3 -> mesures/synthese_step3.json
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
  mesures/synthese_plateau.json   agrégats et écarts appariés phase 2
  mesures/plateau_adapter_{dense134,dense460}.json            phase 3, contrôles de capacité
  mesures/plateau_moe_lb_{0p001,0p01,0p05}.json               phase 3, équilibrage réel (5 graines)
  mesures/plateau_pulse_macs.json                             phase 3, MACs/params socle réel P.U.L.S.E.
  mesures/synthese_step3.json     agrégats, écarts appariés et corrélations phase 3
  mesures/socle_adapter_train_s{0,1,2}.json                   phase 4, entraînement 400 pas (4 bras)
  mesures/socle_adapter_eval_s{0,1,2}.json                    phase 4, bpc val_full/test40/large/ext
  mesures/synthese_socle.json     phase 4, appariements, SE, graines gagnantes, critère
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
# phase 3 — chaque commande = un bras, un processus, 5 graines, 1 thread (sans mesure de temps)
for lam in 0.001 0.01 0.05; do
  python -B moe_lb_exp.py --lam "$lam" --seeds 0 1 2 3 4 --out ../mesures
done
for arm in dense134 dense460; do
  python -B adapter_exp.py --arm "$arm" --seeds 0 1 2 3 4 --out ../mesures
done
python -B pulse_macs.py
python -B aggregate_step3.py
# phase 4 — par graine : entraînement 400 pas puis évaluation (un processus par phase, 1 thread)
for s in 0 1 2; do
  python -B socle_adapter_exp.py --part train --seed "$s" --steps 400
  python -B socle_adapter_exp.py --part eval --seed "$s" --steps 400
done
python -B aggregate_socle.py
```

Aucun poids, aucun corpus, aucun cache Python n'est inclus. Les seules données sont les JSON de
mesures (texte).
