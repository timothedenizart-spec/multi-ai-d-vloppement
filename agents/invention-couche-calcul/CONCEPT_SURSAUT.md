# Concept 2 — SURSAUT : calcul conditionnel par erreur de prédiction interne

**Statut** : concept **non testé** dans cette campagne (prédictions écrites avant toute mesure ;
aucun résultat mesuré dans ce dossier).

## 1. Problème visé

Le pont dense 384 dépense exactement le même calcul pour tous les jetons : un jeton très
prévisible (`« le »` après `« dans »`) et un jeton surprenant (rareté, rupture de motif)
traversent la même unique passe. Les mécanismes de profondeur adaptative testés jusqu'ici
(boucle du mixer, raffineur de profondeur) étaient **inconditionnels** ou utilisaient une porte
apprise qui a shrunké vers zéro ; l'attention causale n'a rien donné sur le BPC. Il manque un
signal **interne, causal et gratuit** disant « ce jeton mérite un deuxième calcul ».

Hypothèse : l'**erreur de prédiction locale** de l'état pré-pont (surprise) est ce signal.
Elle est calculable sans étiquette, sans second modèle et sans regarder le futur.

## 2. Mécanisme exact

Soit `h_t ∈ R^48` l'état pré-pont du jeton `t` (`emb + memory` gelés).

1. **Prédicteur causal d'un pas** `P_θ : R^48 → R^48` (linéaire 48→48 + biais, 2 352 p) :
   ```
   ĥ_t = P_θ(h_{t-1})        (ĥ_0 = 0, causals ; h_{t-1} est l'état pré-pont précédent)
   e_t = h_t - ĥ_t           (vecteur de surprise)
   s_t = ||e_t||_2 / √48     (scalaire de surprise, détaché pour la sélection)
   ```
   Une petite perte auto-supervisée `λ_pred · moyenne(||e_t||²)` (λ_pred = 0,1) apprend au
   prédicteur à prédire l'état suivant ; le gradient principal peut aussi le modifier via `e_t`.

2. **Première passe (circuit partagé)** — le pont dense 384 du contrôle :
   ```
   δ1_t = G(LN(h_t)),   G = MLP 48→384→48, porte g_1 init 0,1
   h̃_t = h_t + δ1_t
   ```

3. **Deuxième passe conditionnelle** — uniquement pour les jetons de forte surprise.
   Pour chaque séquence, on garde la fraction `q = 25 %` des jetons ayant les plus grands `s_t`
   (ensemble `S`) ; les autres ne font rien :
   ```
   pour t ∈ S :  δ2_t = G(h̃_t + e_step)       (mêmes poids G, état interne mis à jour h̃_t)
                 δ_t  = δ1_t + g_2 ⊙ δ2_t      (g_2 ∈ R^48, init 0,1)
   pour t ∉ S :  δ_t  = δ1_t
   h_t ← h_t + δ_t
   ```
   `e_step ∈ R^48` (48 p) est un vecteur d'étape appris qui distingue la passe 2 de la passe 1.
   `G` réutilise **les mêmes poids** : aucun neurone supplémentaire n'est créé pour la passe 2.

Aucun autre module du socle n'est modifié : CTM, raffineur, branches, adaptateur et tête gelés.

## 3. Pourquoi cela pourrait augmenter l'intelligence sans coût explosif

- **Calcul adaptatif** : seuls ~25 % des jetons font la deuxième passe ; le coût ajouté est
  ~0,25 × le pont + le prédicteur (2 304 MACs), soit ≈ +11 500 MACs/jeton sur 634 819, ≈ ×1,018
  du v7. Les jetons faciles gardent le coût du contrôle.
- **Circuit recyclé avec état mis à jour** : la passe 2 lit `h̃_t` (l'état après correction 1)
  et un vecteur d'étape, au lieu d'être un réseau plus profond séparé. C'est une itération de
  calcul conditionnée par le contenu, pas une boucle inconditionnelle.
- **Signal de surprise endogène** : l'erreur `h_t − P(h_{t-1})` mesure ce que le flux d'état
  n'a pas pu anticiper. Elle est causale, sans étiquette, et coûte une matrice 48×48. Elle ne
  dépend ni d'un encodeur cible (pas JEPA/SG-JEPA) ni d'un second modèle.
- **Différence avec les pistes écartées** : pas d'attention (aucun mélange toutes paires) ;
  pas de TTT/poids rapides (le prédicteur est une couche fixe, pas une mise à jour de poids
  pendant le forward) ; pas de raffineur séparé ni de boucle du mixer (mêmes poids du pont,
  arrêt par surprise, ≠ DeltaNet) ; pas de distillation.

## 4. Coût estimé

| poste | params ajoutés | MACs / jeton ajoutés | commentaire |
|---|---:|---:|---|
| prédicteur `P` (48→48) | 2 352 | 2 304 | une fois par jeton |
| `e_step` + porte `g_2` | 96 | 96 | vecteurs 48 |
| 2e passe de `G` sur 25 % des jetons | 0 | 0,25 × 36 864 = 9 216 | poids partagés |
| **total ajouté** | **2 448** | **≈ 11 616** | **×1,018 du v7** |

Total avec le pont 384 : 642 978 + 2 448 = 645 426 p ; ~646 435 MACs/jeton (×1,018 du v7).
Mémoire : activations de la passe 2 sur 25 % des positions seulement (masque booléen `S`).
Nota : le top-q par séquence est batch-dépendant ; pour une génération à un jeton il faudrait
un seuil appris `τ` ou une porte d'arrêt. Le prototype de test utilise top-q par séquence
(évaluation par phrases entières), ce qui est une simplification à corriger avant usage libre.

## 5. Ce qui est falsifiable (prédiction chiffrée avant mesure)

Protocole apparié identique à NAB (socle gelé, 400 pas, lots 2801..3200, lr 3e-3, graines 0–2,
contrôle `controles/arm_base384_s*.json`).

Prédictions :
1. **H1** : Δ(SURSAUT − base384) sur `clean_ext` ≤ **−0,0010 bpc** en moyenne à 3 graines
   (attendu ≈ −0,0015 ± 0,0010), avec ≥ 2/3 graines négatives ; `clean_large` ≈ −0,0010 ;
   `val_sub256` ≈ −0,0010.
2. **H2 (diagnostic du signal)** : sur le banc `clean_ext`, la NLL moyenne des jetons
   sélectionnés (`S`) est supérieure d'au moins 15 % à celle des jetons non sélectionnés.
   Si l'écart est < 5 %, le signal de surprise n'est pas informatif et le concept est rejeté
   même si le BPC baisse par hasard.
3. **H3 (non-effondrement de la porte)** : `|g_2|` moyen final ≥ 0,05 (init 0,1) et la fraction
   de jetons sélectionnés reste 25 % par construction. Si `|g_2|` tombe sous 0,03 comme la porte
   de la 2e passe DeltaNet (0,019), la passe 2 est désactivée par l'optimiseur → rejet.
4. **Décision** : Go si H1 et H2 et H3 ; sinon rejet ou neutre assumé.

## 6. Risques

- **Surprise ≠ incertitude** : `||h_t − P(h_{t-1})||` mesure surtout un changement de norme ou
  la fréquence des jetons (les jetons rares sont aussi les plus surprenants) ; la sélection
  pourrait se concentrer sur des tokens OOV ou de ponctuation.
- **Sélection top-q non différentiable** : les jetons non sélectionnés ne reçoivent aucun
  gradient de la passe 2 ; le circuit peut osciller entre « faciles » et « difficiles ».
- **Passe 2 partagée** : réutiliser `G` sur `h̃_t + e_step` peut pousser les poids vers un
  compromis entre les deux régimes au lieu de spécialiser la passe 2.
- **Batch-dépendance** : top-q par séquence ne se transpose pas directement à la génération
  jeton par jeton ; il faut un seuil ou une porte apprise.
- **Coût mural** : même avec 25 % des jetons, l'indexation booléenne et le second forward
  partiel peuvent ajouter plus que leur coût en MACs ; à vérifier sous la limite de 5 min.
- **Protocole** : 400 pas gelés seulement ; un prédicteur qui a besoin de plusieurs centaines
  de pas pour se calibrer peut être pénalisé.
