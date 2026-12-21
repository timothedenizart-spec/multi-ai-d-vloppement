# Veille — couches expérimentales pour P.U.L.S.E. et la couche de reconnaissance

Date : 21/12/2026 (15 h 40 UTC). Auteur : Buffy (chercheur Freebuff).
Branche : `freebuff/veille-couches-plasticite` (worktree `veille-couches-plasticite/`, basé sur `origin/main` `de5fe94`).
Aucun poids, aucun corpus, aucun `__pycache__` dans cette branche. Calculs : 1 thread CPU, PC partagé
avec la tranche d'entraînement lourde (donc les temps sont des ordres de grandeur, les comparaisons
sont appariées).

---

## 0. En bref — classement gain / coût estimé

| Rg | Proposition | Preuve | Coût ajouté par pas | Gain observé / attendu |
|---|---|---|---|---|
| **1** | **Tête de reconnaissance à poids rapides en forme fermée** (inspirée FAAST : ridge + features ReLU aléatoires gelées) | **Mesurée**, 5 graines | Features 48×192 = 9 216 mults + lecture 241×K ≈ **11,6 k MACs/jeton ≈ 2,5 % de l'adaptateur** ; poids 241×K (~10 Ko) + W_r fixe (~37 Ko) ; mise à jour en ~0,1 s au lieu de 0,44 s | Tâche (6 clés) : **0,802 vs 0,816** pour une tête Adam 300 pas (légèrement sous, jamais devant). Versions old/new : **0,997 vs 0,759** (5/5 graines). Mise à jour ~24× plus rapide (ridge pur) à ~4× (ReLU aléatoires). **Retenue.** |
| **2** | **PKM / petit MoE épars pour remplacer l'adaptateur 48→4842→48** (77,6 % des paramètres) | **Hypothèse** (non testée ici) ; sources officielles DeepSeekMoE et Memory Layers | Actifs ≈ **2–6,5 k MACs/jeton (PKM)** ou **13 k (MoE)** au lieu de **465 k** (35–200× moins) ; paramètres ~16–32 k au lieu de 469 722 ; mémoire < 0,15 Mo. Gain de temps réel sur pas CPU **non garanti** (petites opérations, gather) | Attendu : soit un bpc égal avec un pas plus rapide, soit un bpc meilleur à budget égal. **Fort levier coût, risque de chute de capacité / routage.** À tester en priorité 2. |
| **3** | **SAE TopK post-hoc** pour les marques / features de reconnaissance | **Mesurée**, 5 graines | Encodeur 48→192 ≈ 9 408 p, ~9,2 k MACs/jeton (~2 % adaptateur) ; entraînement hors ligne ~2,4 s (banc) ; encodeur seul en inférence | Pureté-analogue **0,794 vs 0,762** (+0,032 ; 4/5), contraste **0,599 vs 0,469** (+0,129 ; 4/5). Lecture concat ridge **0,780 vs 0,764** (4/5), mais **sous la tête Adam 0,816** ; SAE seule perd (0,685) ; paire01 inchangée (0,505 vs 0,499). **Gain modeste, cible pureté/interprétabilité.** |
| **4** | **Calibration post-hoc à petit budget** (SRTS-BCe, 10 scalars ; temperature scaling) sur routeur et clé | **Hypothèse** ; suivi 2 du sprint : porte de confiance inutile sur les tâches, abstention massive sur versions | 10 paramètres, ~10–20 opérations/échantillon, ~0 calcul d'entraînement | Gain d'exactitude attendu **faible** (fusion apprise ≤ clé seule : 0,816 ; c'est un outil de **calibration / abstention**, pas de top-1). À considérer seulement si l'on veut une confiance fiable. |
| **5** | **Plasticité homéostatique par neurone** : resets SNR + AdaLin | **Mesurée** pour SNR : effet **nul** sur 6 tâches ; AdaLin non testé | SNR : 1 scalaire/neurone, 0 MAC ; AdaLin : +1 param/neurone (≤ 4 842 p) | Tâche 0,766 vs 0,768 ; routeur 0,371 vs 0,361 (4/5 graines) ; paire01 0,431 vs 0,444 ; pureté 0,416 vs 0,430 ; **0 neurone mort** en fin dans les deux bras. **Pas prioritaire** ; ne se juge que sur flux longs (≥ 12 tâches) ou réseaux saturés. |

Tout ce qui est « mesuré » ci-dessus l'a été sur le **banc synthétique du sprint de reconnaissance**
(16 dimensions, 6 tâches, un étage caché de 64 neurones), **pas sur le vrai P.U.L.S.E.** Les coûts
sur P.U.L.S.E. sont des calculs explicites de dimensions, pas des mesures. Le détail des chiffres,
des protocoles et des limites suit.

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
  confiance, chiffre de session avec collision.

### 1.2 Prototypes et validation du banc

Fichiers dans `code/` : `bench.py`, `recon.py`, `run_sprint.py` sont des **copies** du banc
`sprint-reconnaissance` (commit `6dfa134`), créditées comme telles ; `proto.py` est le prototype de
cette note. Les mesures sont dans `mesures/proto_{faast,sae,snr}.json`.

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

### 1.3 Limites communes

Banc synthétique (16-d, 6 tâches, 64 neurones, 5 graines), pas le vrai P.U.L.S.E. ; la version
« old/new » n'utilise que **2 versions** (pas 10) et des instantanés d'activations, pas un flux en
ligne ; la machine est partagée avec la tranche lourde. Les intégrations P.U.L.S.E. sont des plans
de branchement argumentés, non exécutés.

---

## 2. Proposition 1 — Tête de reconnaissance à poids rapides en forme fermée (FAAST + features ReLU aléatoires)

### Source

- **FAAST** — *FAAST: Foldable, Adjustable, Accurate, and Scalable Test-Time Training*, Guangsheng
  Bao et al., mai 2026, **arXiv:2605.04651**, <https://arxiv.org/abs/2605.04651>. Code **MIT** :
  <https://github.com/baoguangsheng/faast> ; poids : `gshbao/faast-*` sur Hugging Face.
  L'auteur rapporte : adaptation qui égale ou dépasse la rétropropagation complète sur 10 tâches,
  > 90 % de temps d'adaptation en moins, jusqu'à 95 % de mémoire en moins, inférence en temps
  constant. **Non reproduit depuis le dépôt officiel** : le principe (poids rapides en forme
  fermée) est réimplémenté ici (`code/proto.py`, `RidgeHead`/`ridge_fit_select`).
- Contexte poids rapides / mémoires : Titans, **arXiv:2501.00663** (code non officiel
  `lucidrains/titans-pytorch`, MIT) ; déjà testé dans le socle comme pont mémoire neutre — non
  reproposé ici en tant que module de séquence.

### Idée (3 lignes)

Au lieu d'entraîner une tête de reconnaissance par 250–300 pas d'Adam à chaque nouvelle version,
on calcule directement une lecture linéaire en forme fermée `W = (XᵀX + λI)⁻¹ XᵀY` sur des features
gelées `φ(h) = [h, ReLU(h W_r)]` (W_r aléatoire fixe, ~4× plus large). Seuls `(μ, σ, W)` ou la
matrice cumulée `A = XᵀX`, `B = XᵀY` sont conservés : les exemples peuvent être jetés. La clé de
version reste `(symbole, compteur cumulatif)`.

### Pourquoi cela peut augmenter la reconnaissance

- La mise à jour d'une version devient une résolution de système de taille 241 (ou 2×2 pour deux
  versions) au lieu d'une boucle de rétropropagation : on peut réidentifier une version en quelques
  millisecondes, sans optimiseur, sans conserver les exemples.
- Les features ReLU aléatoires apportent la non-linéarité qui manque au linéaire : sur le même
  caché 64-d, elles rattrapent presque la tête Adam sur les tâches (0,802 vs 0,816) et **écrasent la
  reconnaissance old/new** (0,997 vs 0,759). C'est cohérent avec le suivi 2 du sprint, où la tête MLP
  à 2 étages est la seule à améliorer les versions (0,464 vs 0,330 sur 10 versions).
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
  le compteur cumulatif `total_mods` (aucune collision observée sur 5 graines dans le proto ;
  le chiffre de session, lui, collisionnait). Mise à jour : accumuler `A += XᵀX`, `B += XᵀY` à
  chaque version (ou refit sur un tampon de 128 exemples), choisir λ sur 25 % des lignes, puis
  `solve(A, B)`. Ne pas réintroduire `CE_key` en perte pleine sans vérifier : en v7 il coûte
  0,0022–0,0036 bpc ; utiliser la tête en post-hoc ou avec un poids très faible / gate.

### Risques

- **Plafond de séparabilité** : sur 2 versions old/new, 0,997 ; sur **10 versions proches**, le
  suivi 2 montre que même une tête MLP plafonne à 0,464 (normal) / 0,332 (dur). Les features
  aléatoires ne créent pas d'information : elles donnent une lecture non linéaire bon marché, pas
  une solution miracle à la dérive des versions. Non testé sur 10 versions ici.
- Nécessite des **étiquettes** (clé de la version courante) et un petit jeu de validation pour λ.
- Aucun gradient vers le backbone : la tête ne pousse pas le modèle à rendre les versions
  séparables (contrairement à `CE_key`, qui a un coût bpc).
- Si le caché ne dérive pas entre versions (modèle qui n'apprend presque rien, ou gel), la
  séparation old/new s'effondre.
- La lecture est sur `h` 48-d dans P.U.L.S.E. (le banc testait 64-d) et après un autre point de
  coupe : à re-valider sur le vrai modèle.
- `ridge_fit_select` choisit λ ∈ {0,01, 0,1, 1,0} sur un quart déterministe des lignes
  d'entraînement (risque de fuite faible mais réel : ces lignes servent aussi au refit final).

### Test minimal ≤ 5 min (exécuté, 47,3 s, 5 graines, 1 thread)

Protocole : banc du sprint, 6 tâches, 256 exemples d'entraînement par tâche, 3 bras appariés
(Adam 300 pas ; ridge ; ridge + ReLU aléatoires 256 gelées, graine `seed+404`), mêmes graines 0–4,
mêmes tâches, évaluation sur les tests de tâches et sur old/new (T1 ré-entraînée décalée, 128
exemples/version, tête Adam 250 pas vs ridge vs ridge+ReLU).

| Bras | Clé tâche (6) | Paire 01 | Version old/new | Temps moyen |
|---|---|---|---|---|
| Adam 300 pas (référence) | **0,8156** | 0,5363 | 0,7586 (250 pas) | 0,444 s |
| Ridge forme fermée | 0,7642 | 0,4988 | 0,8008 | **0,0187 s** |
| Ridge + ReLU aléatoires gelées | 0,8020 | 0,4969 | **0,9969** | ≈ 0,115 s |

- Clé tâche : ridge + ReLU reste **0,0136 sous Adam** (0/5 graines devant ; écart par graine
  −0,033 à −0,001) ; ridge pur 0,051 sous Adam (0/5).
- Version old/new : ridge + ReLU gagne **5/5 graines** (+0,238 en moyenne ; min 0,988).
- 0 collision old/new sur 5 graines (clé = symbole + compteur cumulatif).
- Coût banc : 47,3 s pour 5 graines.

Lecture honnête : ce n'est pas une amélioration du maximum de reconnaissance de tâche ; c'est un
**très bon compromis coût/précision** pour la mise à jour de versions, avec une perte faible sur
les tâches. Le gain énorme sur old/new est à relativiser (2 versions, instantanés) et à retester
sur 10 versions et sur P.U.L.S.E.

Reproduire :

```bash
cd agents/veille-couches-plasticite/code
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
python -B proto.py --exp faast --seeds 0 1 2 3 4 --out ../mesures
```

---

## 3. Proposition 2 — PKM / petit MoE épars en remplacement de l'adaptateur 48→4842→48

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
un bloc épars : soit un **petit MoE fin** (1 expert partagé + 8 experts minuscules, top-2), soit
une **mémoire à clés-produits** (m=16 → 256 slots de valeurs 48-d, accès O(√N)). Seuls k slots sont
lus par jeton : la capacité peut rester grande sans payer le calcul dense. La sortie est ajoutée en
résidu avec une porte initialisée à 0, comme `DenseBridgeMLP` en v7.

### Pourquoi cela peut augmenter l'intelligence / la reconnaissance

- L'adaptateur est le plus gros poste de paramètres et de MACs du modèle : le rendre épars libère
  du budget pour une meilleure capacité (ou un pas plus rapide), sans toucher au reste.
- Une mémoire à clés-produits stocke des associations (contexte → valeur) avec O(√N) comparaisons ;
  c'est la brique la plus directement utile pour la couche de reconnaissance : les clés
  `(symbole, version)` deviennent des paires d'indices dans deux codebooks, sans collision tant que
  le nombre de paires < m² (256 pour m=16, 1 024 pour m=32).
- Pour un MoE, DeepSeekMoE montre que la spécialisation fine + un expert partagé évite le gaspillage
  de paramètres des experts larges.

### Coût estimé (calculs de dimensions, pas mesures)

| Bloc | Params actifs | MACs / jeton | Mémoire fp32 |
|---|---|---|---|
| Adaptateur dense actuel (`ResidualAdapter(48, 4842)`) | 469 722 | 48×4842 + 4842×48 = **464 832** | ≈ 1,88 Mo |
| Petit MoE (partagé 48→64→48 = 6 448 p ; 8 experts 48→32→48 = 3 184 p chacun = 25 472 p ; porte 48→8 = 392 p ; combinaison 8×48→48 ≈ 384 p) | ≈ **32 300** | 6 448 + 2×3 184 + 392 + 2×48×48 ≈ **13 200** (~35× moins) | ≈ 0,13 Mo |
| PKM (m=16, 256 slots × 48 ; sous-clés 2×16×24 = 768 ; requête 48→16 = 768 ; valeurs 12 288 ; + projection 48→48 = 2 352) | ≈ **16 200** | 48×16 + 2×16×24 + 8×48 ≈ **1 920** sans projection de sortie ; + 48×48 ≈ **6 530** avec (~70–240× moins) | ≈ 0,065 Mo |

- **Temps réel sur CPU** : non garanti. À 48 dimensions, PyTorch enchaîne de petites opérations ;
  un `gather` de slots peut coûter plus cher qu'un `matmul` dense bien vectorisé. Objectif : pas
  plus lent que **0,454 s/pas** (1 thread), idéalement 1,5–3× plus rapide ; **à mesurer**.
- Multiplicateur de calcul du pas : ≤ 1 par construction (on remplace, on n'ajoute pas), ~0,028× le
  coût de l'adaptateur pour le MoE, ~0,004–0,014× pour PKM.
- Mémoire : < 0,15 Mo de paramètres supplémentaires (on en retire ~1,9 Mo).

### Intégration concrète

- **Socle** : dans `socle-e1/agents/socle-e1/pulse/model.py`, `PULSE.forward` applique
  `h = h + self.adapter(h)` ; dans `agents/assemblage-v7/src/v7_model.py`, `PulseV7.forward`
  applique `h = h + self.base.adapter(h)` en fin de bloc, juste avant `base.head(base.norm(h))`.
  Remplacer cet appel par `h = h + self.bridge(h)` (mettre `base.adapter = None` ou `adapter_hidden=0`
  pour ne pas compter deux fois les paramètres). Tenseurs :
  - MoE : `bridge.norm = LayerNorm(48)`, `bridge.gate = Linear(48, 8)`, `bridge.shared =
    Sequential(Linear(48,64), GELU, Linear(64,48))`, `bridge.experts[k] = Sequential(Linear(48,32),
    GELU, Linear(32,48))`, `bridge.combine = Linear(8, 48)` (ou moyenne pondérée des sorties
    d'experts) ; `bridge.out_gate` vecteur 48 initialisé à 0 (ou 0,1 comme `DenseBridgeMLP.gate`).
    Entrées : `h` de forme (B, L, 48) aplatie en (B·L, 48). Sortie : (B, L, 48).
  - PKM : `K1, K2 ∈ R^{16×24}` (codebooks), `W_q ∈ R^{48×16}`, `V ∈ R^{256×48}` (valeurs) ;
    `q = W_q h` coupé en `q1, q2 ∈ R^8` (ou 2×24 avec projection), score
    `s_ij = q1·K1[i] + q2·K2[j]`, top-k (k=8) → somme pondérée des `V[i*m+j]` ; `out_gate` 48
    initialisé à 0. Sortie (B, L, 48).
  - Entraînement : garder le protocole v7 (base gelée puis dégel ou ordre B), perte LM + perte
    auxiliaire d'équilibrage des experts (importance + charge, style Switch/DeepSeekMoE) et
    `z-loss` sur les logits de porte ; surveiller `experts morts` (part des jetons routés par
    expert) et la norme de `out_gate`.
- **Couche de reconnaissance** : table PKM dédiée `recon.V ∈ R^{256×48}` (prototypes ou logits de
  tâche/version) avec `K1, K2 ∈ R^{16×24}`, requête `q(h) = W_q h` (48→16, coupée en deux moitiés
  de 24 ou projetée en 2×24). Pour une clé `(symbole, version)`, `id = idx_symbole × 32 + version`
  (m=16 → 256 paires, soit 8 symboles × 32 versions ; passer à m=32, 1 024 paires, ou 3 sous-clés
  pour plus), puis `i = id // 16`, `j = id % 16` : **bijection sans collision** tant que
  `id < 256`. Le lookup coûte 48×16 + 2×16×24 + 8×48 ≈ 1 920 MACs/jeton. Remplacer/compléter la
  recherche par similarité de `KeyBridge` (260 clés, `q @ k.T`) par ce lookup puis, si l'on veut
  conserver la reconnaissabilité douce, un softmax sur les scores des top-k slots. Attention :
  `CE_key` coûte 0,0022–0,0036 bpc en v7 ; l'utiliser en post-hoc ou à poids faible.

### Risques

- **Effondrement du routage** : experts morts ou un expert qui absorbe tout ; nécessite perte
  d'équilibrage, température, monitoring.
- **Chute de capacité** : l'adaptateur 4842 est large ; un MoE de 32 k paramètres peut dégrader le
  bpc. Le test doit comparer à budget de pas égal et à paramètres actifs égaux, pas seulement au
  coût.
- **Code PEER non officiel / incomplet**, FwPKM sans code, Memory Layers testé par Meta à très
  grande échelle (gains concentrés sur le factuel) : transférabilité à 605 k paramètres inconnue.
- PKM exige des index discrets et des gather ; sur CPU, surcoût d'implémentation et de
  vectorisation à mesurer ; risque de collisions si l'on dépasse m² paires sans changer de base.
- La table de valeurs doit être mise à jour si le backbone continue d'apprendre (dérive des
  représentations).

### Test minimal ≤ 5 min, 1 thread (non exécuté — protocole prêt)

1. **Signal synthétique (≈ 1 min)** : sur le banc du sprint, comparer à 3 graines (0–2) le réseau
   caché 64 dense actuel contre un caché « petit MoE » (partagé 8 + 8 experts de 8, top-2) de même
   budget actif ; mesurer exactitude tâche, routeur, pureté, MACs actifs. Cela valide le branchement
   sans toucher à P.U.L.S.E.
2. **Banc P.U.L.S.E. (≤ 4 min)** : quand la tranche lourde est finie (après ~17 h 05 UTC), charger
   les checkpoints de base v7 (sinon 2 bras × 3 graines × 64 pas à 0,454 s/pas ≈ 2,9 min), geler la
   base, entraîner seulement le pont (bras A : `DenseBridgeMLP(48, 384)` ; bras B : petit MoE ou
   PKM décrit ci-dessus), 64 pas, 3 graines (0–2), mêmes exemples, évaluer le bpc de validation et
   le temps/pas. Critère de poursuite : bpc ≤ +0,01 du dense avec temps/pas ≤ 0,7×, ou bpc meilleur
   à temps égal. (Durée estimée 2,9 min de calcul + évaluations ; à vérifier avant lancement.)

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

Entraîner **hors ligne et sans étiquettes** un sae TopK surabondant (largeur 4×, k=8) sur les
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
  valeurs entre les deux.

### Test minimal ≤ 5 min (exécuté, 40,3 s, 5 graines, 1 thread)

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

## 5. Proposition 4 — Calibration post-hoc à petit budget (SRTS-BCe / temperature scaling)

### Sources (liens réels vérifiés)

- **SRTS-BCe** — *Signal-Routed Temperature Scaling: Low-Capacity Risk-Conditioned Calibration for
  Small Validation Budgets*, Wenhao Liang et al., **arXiv:2609.38936**,
  <https://arxiv.org/abs/2609.38936> (30 sept. 2026). 10 scalaires ajustés, préserve l'argmax,
  réduit l'ECE d'un facteur ≈ 3–4 sur la plupart des jeux, conçu pour de petits budgets de
  validation. **Code annoncé mais introuvable publiquement au 21/12/2026** : à réimplémenter depuis
  l'article si retenu.
- **Temperature scaling** — Guo, Pleiss, Sun, Weinberger, ICML 2017, **arXiv:1706.04599**,
  <https://arxiv.org/abs/1706.04599> (1 seul paramètre, étape de post-traitement la plus simple).
- **SMART** — **arXiv:2506.23492**, <https://arxiv.org/abs/2506.23492> ; code
  <https://github.com/Misakaaaaaz/ICML2026-SMART> (calibration efficiente, alternative moderne).

### Idée (3 lignes)

Après l'entraînement, ajuster une petite couche de calibration (10 scalaires : température
conditionnée par quelques statistiques de risque, ou température simple) sur un petit jeu de
validation séparé, **pour chaque tête séparément** (routeur et clé). Les probabilités calibrées
servent à décider s'il faut s'abstendre, revenir au routeur ou refuser (« je ne sais pas »), pas à
changer le gagnant d'une tête. Aucun paramètre du modèle n'est modifié.

### Pourquoi cela peut aider la reconnaissance

- Le suivi 2 montre que la tête de clé est **surconfiante** : la porte de confiance ne s'abstient
  que sur 0,3 % des tâches (aucun gain), et sur les versions il faut un seuil ≈ 0,99 pour viser
  80 % de précision, ce qui s'abstient sur 97,8–100 % des entrées. Une calibration correcte donne
  des probabilités exploitables (seuil d'abstention, marge, tri des requêtes).
- Pour la fusion routeur/clé, une fusion par produit de probabilités calibrées ou un poids dépendant
  de la confiance a une base saine, contrairement à une fusion linéaire brute.
- Coût quasi nul : c'est le seul levier « sans entraînement » qui ne touche pas au backbone.

### Coût estimé

- **10 paramètres** (3 classes de risque × 3 paramètres + 1 global) ; ~10–20 opérations par
  échantillon ; aucun calcul d'entraînement ; ajustement sur 5–15 % des exemples d'entraînement
  (64–128 exemples par tâche) en quelques millisecondes à < 1 s CPU.
- Multiplicateur du pas ≈ 1,000.

### Intégration concrète

- **Modules / tenseurs** : `CalibLayer` après `KeyBridge` et après le routeur (dans
  `PulseV3.forward` : `task_probs`, `route_task_logits` ; dans `PulseV7.forward` : `task_probs`,
  `key_task_logits`). Entrées : logits (B×K) et 6 statistiques par exemple — `max softmax`,
  marge top-1−top-2, entropie, norme L2 de `h`, part de masse des k premiers, indicateur de
  version nouvelle. Paramètres : `temp[r]` (3 classes de risque), `a[r]`, `b[r]`, `+ c` = 10
  scalaires ; logits calibrés = `logits / softplus(temp[r])` puis recalibrage des probabilités.
- **Décision** : `p_clé` calibrée ; si `max p_clé < τ` (τ fixé sur la courbe de risque), utiliser
  le routeur ou s'abstenir ; sinon clé. Pour un chiffre de confiance unique, combiner les
  probabilités calibrées (produit / somme pondérée) et **vérifier sur le banc** que le top-1 ne
  baisse pas sous la clé seule.
- **Ajustement** : découper un jeu de calibration **séparé du test** (et, idéalement, séparé aussi
  de l'entraînement de la tête — le suivi 1 utilisait le jeu d'entraînement, ce qui surestime).
  Comparer SRTS-BCe à la température simple (1 paramètre) avant de garder la version à 10 scalaires.

### Risques

- **Gain d'exactitude faible voire nul attendu** : dans le suivi 1, la fusion apprise (0,802) est
  sous la clé seule (0,816) ; la fusion n'est pas le levier. Le gain réel est la qualité des
  probabilités (ECE, NLL) et la courbe abstention/exactitude.
- **Surconfiance des versions** : la calibration ne peut pas séparer des versions que le caché
  confond (plafond 0,46 pour 10 versions) ; elle transforme la surconfiance en abstention massive
  (déjà observé).
- Variance d'échantillonnage sur un petit jeu de calibration ; dérive entre versions (recalibrer
  périodiquement).
- **Code public SRTS-BCe indisponible** ; la température simple (Guo 2017) est triviale à
  implémenter.
- Recoupe le travail du sprint (fusion apprise, porte de confiance) : ne pas dupliquer ; ne
  l'ouvrir que si l'objectif est la calibration/l'abstention.

### Test minimal ≤ 5 min, 1 thread (non exécuté — protocole prêt)

Sur le banc 6 tâches, graines 0–4 : réutiliser les logits de clé et de routeur du banc (déjà
produits en ≈ 6 s/graine) ; découper 15 % des exemples d'entraînement comme jeu de calibration
(séparé du test) ; ajuster (a) température simple et (b) SRTS-BCe 10 scalaires séparément pour
routeur et clé ; évaluer sur le test : ECE (15 bins), NLL, exactitude top-1, courbe
couverture/exactitude (seuil de confiance) et exactitude de la fusion par produit calibré contre
clé seule (0,816) et fusion apprise (0,802). Durée < 1 min pour les 5 graines. Critère : retenir
seulement si l'ECE baisse d'au moins 2× sans perte de top-1 et si l'abstention à 80 % de précision
acceptée est meilleure que la porte softmax brute.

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

- SNR : 1 scalaire (EMA) et 1 compteur par neurone ; **0 MAC** ; reset occasionnel de
  `d_in` poids (48) et d'une colonne de sortie, négligeable. Sur P.U.L.S.E. : ~4 842 scalaires
  (19 Ko) si appliqué au caché de l'adaptateur ; ~48 scalaires si appliqué à `d_model`.
- AdaLin : +1 param/neurone ; sur 4 842 unités = 4 842 p (+0,8 % des 605 538 p) ; ~2 opérations
  par neurone (produit par α et addition).
- Multiplicateur du pas ≈ 1,000–1,005. Entraînement inchangé.

### Intégration concrète

- **Socle** : dans `ResidualAdapter.forward` (`pulse/model.py`), c'est la seule activation de
  l'adaptateur : `F.gelu(self.inp(x))`. Pour AdaLin, exposer `self.alpha = nn.Parameter(ones(hidden))`
  et calculer une activation du type `tanh(z) + self.alpha * z` (ou appliquer AdaLin aux unités
  CTM / `d_model` si l'on veut le gradient direct sans toucher 4 842 paramètres). Pour SNR, tenir
  dans le modèle un buffer `fire_ema` de taille `hidden` mis à jour en `no_grad` sur chaque batch
  (`ema = 0.99·ema + 0.01·(z > 0).float().mean(0)`), et un masque `protected` (neurones marqués /
  importants). En fin de tâche, pour les unités non protégées avec `fire_ema < 0.01` : réinitialiser
  la ligne `inp.weight[i]` (petite gaussienne `1/√d_in`), `inp.bias[i] = 0`, `out.weight[:, i] = 0`,
  et remettre à zéro les moments Adam correspondants.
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

### Test minimal ≤ 5 min (SNR : exécuté, 54,7 s, 5 graines, 1 thread ; AdaLin : non exécuté)

SNR — protocole : banc du sprint, 6 tâches séquentielles, 5 graines appariées ; bras contrôle =
`train_all(..., "align_act", seed)` ; bras SNR = même route avec, à la fin de chaque tâche, reset des
neurones non marqués dont le taux d'activation moyen sur `train_x` est < 1 % (W_in ~ N(0, 1/16),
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
| **Déjà échoué — ne pas reproposer** | RAPPORTs du dépôt | Raffineur de profondeur, tête spécialiste (v4), mémoires neutres (v3/v6), SG-JEPA (échec causal) ; côté sprint : marquages affinés, fusion apprise, kNN d'empreintes, porte de confiance naïve, chiffre de session avec collision. |

---

## 8. Sources vérifiées et statut d'implémentation

Toutes les URL ci-dessous ont été consultées ou vues dans les résultats de recherche le 21/12/2026 ;
les identifiants arXiv ont été recopiés depuis les pages ou les résultats, aucune citation n'est
inventée. « Code non trouvé » signifie qu'aucun dépôt officiel n'a été localisé pendant cette
veille, pas qu'il n'en existe pas.

| Référence | Lien | Code | Remarque |
|---|---|---|---|
| FAAST (Bao et al., 2026) | <https://arxiv.org/abs/2605.04651> | MIT : <https://github.com/baoguangsheng/faast> ; HF `gshbao/faast-*` | Poids rapides en forme fermée ; non reproduit depuis le dépôt officiel. |
| Titans (Behrouz et al., 2024/2025) | <https://arxiv.org/abs/2501.00663> | Non officiel : <https://github.com/lucidrains/titans-pytorch> (MIT) | Mémoire neuronale testée neutre dans le socle. |
| Product-Key Memory (Lample et al., 2019) | <https://arxiv.org/abs/1907.05242> | — | Clés-produits O(√N). |
| Memory Layers at Scale (Meta, 2024) | <https://arxiv.org/abs/2412.09764> | Officiel : <https://github.com/facebookresearch/memory> | Couche mémoire clé-valeur ; gains factuels, sans surcoût FLOPs/jeton. |
| PEER (He, 2024) | <https://arxiv.org/abs/2407.04153> | **Officiel non trouvé** ; tiers incomplet `huyphan168/PEER` | Retrieval sur petits experts. |
| DeepSeekMoE (2024) | <https://arxiv.org/abs/2401.06066> | Officiel : <https://github.com/deepseek-ai/DeepSeek-MoE> | Experts fins + partagés. |
| Fast-weight Product Key Memory (2026) | <https://arxiv.org/abs/2601.00671> | **Non trouvé** | Hybride poids rapides + PKM ; horizon. |
| Fast Weight External Memory (2026) | <https://arxiv.org/abs/2612.27029> | <https://github.com/sdkyuanpanda/FWEM> | Mémoire externe à poids rapides. |
| SAE (Cunningham et al., ICLR 2024) | <https://arxiv.org/abs/2309.08600> | — | Features interprétables, superposition. |
| JumpReLU SAE (DeepMind, 2024) | <https://arxiv.org/abs/2407.14435> | — | Variante SAE. |
| Gemma Scope (DeepMind, 2024) | <https://arxiv.org/abs/2408.05147> | SAE HF ; bibliothèque <https://github.com/decoderesearch/SAELens> | SAE TopK/JumpReLU entraînables. |
| A is for Absorption (Chanin et al., NeurIPS 2025) | <https://arxiv.org/abs/2409.14507> | <https://github.com/lasr-spelling/sae-spelling> | Risque d'absorption des features. |
| Signal-Routed Temperature Scaling (SRTS-BCe, 2026) | <https://arxiv.org/abs/2609.38936> | **Public non trouvé** (annoncé par les auteurs) | Calibration 10 scalaires, petits budgets. |
| On Calibration of Modern Neural Networks (Guo et al., ICML 2017) | <https://arxiv.org/abs/1706.04599> | — | Temperature scaling. |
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

1. **Aucune proposition n'a été testée sur le vrai P.U.L.S.E.** Les trois mesures portent sur le
   banc synthétique à 64 neurones ; les coûts P.U.L.S.E. sont des calculs de dimensions. En
   particulier, le point de branchement 48-d (et non 64-d) et la dynamique réelle du caché peuvent
   changer les chiffres.
2. **Versions** : le 0,997 de la proposition 1 porte sur **2 versions** en instantané ; sur 10
   versions proches, le suivi 2 plafonne à 0,464 (MLP). On ne sait pas si les features ReLU
   aléatoires atteignent ce plafond à moindre coût ; il faut refaire le test `keys10` avec cette
   tête (protocole : 10 versions, 128 ex./version, 3 graines, identique au suivi 2).
3. **Gain de la SAE** : pureté +0,032 / contraste +0,129 est modeste, une graine sur cinq est
   négative, et la lecture concat reste sous la tête Adam ; l'effet sur la stabilité des marques
   dans le temps (dérive des features) n'est pas testé.
4. **Proposition 2 (PKM/MoE)** : entièrement hypothétique. Ni le bpc ni le temps de mur CPU ne
   sont connus ; les gains de Memory Layers/PEER/DeepSeekMoE sont rapportés à des échelles
   (millions à milliards de paramètres) sans garantie à 605 k. Le surcoût PyTorch CPU des petits
   `gather` peut annuler le gain théorique de MACs.
5. **Calibration** : le gain attendu en exactitude est faible ; l'ECE et la courbe
   d'abstention n'ont pas été mesurées ici, et le code SRTS-BCe n'est pas public.
6. **Plasticité** : l'effet nul de SNR sur 6 tâches ne dit rien des flux longs ; AdaLin n'a pas
   été testé ; l'effet sur le caché 4 842 de P.U.L.S.E. est inconnu.
7. **Horizon** : les pistes FwPKM, FWEM, Nested Learning/HOPE, MIRAS n'ont pas de code officiel
   ou pas de test à petite échelle ; elles restent des signaux de veille.

---

## 10. Reproduction et fichiers

```
agents/veille-couches-plasticite/
  RAPPORT.md                  ce document
  code/proto.py               prototype : 3 expériences (faast, sae, snr)
  code/bench.py               copie du banc sprint-reconnaissance (commit 6dfa134)
  code/recon.py               copie (crédit sprint-reconnaissance)
  code/run_sprint.py          copie (crédit sprint-reconnaissance)
  mesures/proto_faast.json    5 graines, résultats par graine + résumé
  mesures/proto_sae.json      5 graines
  mesures/proto_snr.json      5 graines
```

```bash
cd agents/veille-couches-plasticite/code
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
python -B proto.py --exp all --seeds 0 1 2 3 4 --out ../mesures
# mesuré : 2 min 29 s au total (faast 47,3 s ; sae 40,3 s ; snr 54,7 s), 1 thread
```

Aucun poids, aucun corpus, aucun cache Python n'est inclus. Les seules données sont les JSON de
mesures (texte).
