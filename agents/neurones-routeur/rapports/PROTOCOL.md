# P.U.L.S.E. — protocole écrit AVANT les runs

Ce document fixe les critères et les mesures avant l'exécution. Aucun chiffre n'est supposé.
Chaque chiffre du rapport final vient d'une commande exécutée sur cette machine.

## 1. Banc d'essai : 8 tâches, même réseau, apprises dans l'ordre T1..T8

Entrée commune : vecteur de dimension 16. Sortie : logits partagés de taille 22, découpés en
tranches disjointes, une tranche par tâche (tête de sortie privée).

| id | nom | entrée | classes | nature |
|----|-----|--------|---------|--------|
| T1 | blob2 | 2 gaussiennes sur la dim 0 | 2 | classification |
| T2 | words3 | 3 prototypes ±1 + bruit | 3 | classification de « textes » courts |
| T3 | shapes3 | 3 sommets dans les dims 2,3,4 + bruit | 3 | classification de formes |
| T4 | parity4 | 4 bits Bernoulli(0.5), cible = parité | 2 | parité (non linéaire) |
| T5 | count4 | 6 bits, cible = min(nb de 1, 3) | 4 | comptage |
| T6 | seq3 | 3 jetons one-hot consécutifs, cible = jeton suivant | 3 | suite à apprendre |
| T7 | mod3 | deux one-hot 0..2, cible = (a+b) mod 3 | 3 | suite / arithmétique |
| T8 | match4 | 2 one-hot de 4 jetons + 8 dims de bruit, cible = « même jeton ? » | 2 | rappel court |

Tailles : 512 exemples d'entraînement, 256 de test par tâche, graine de génération fixée.
Les étiquettes de test ne servent qu'à mesurer, jamais à entraîner, taguer ou router.

## 2. Modèle

Un seul réseau, une couche cachée de neurones ReLU. Chaque neurone a :
- des poids d'entrée et de sortie (entraînables),
- une position 2D,
- éventuellement une étiquette `T<k>-<id>` (ex. `T3-014`).

Sortie : `y = h @ W_out.T + b_out` sur 22 colonnes, une tête par tâche.
La tête d'une tâche est gelée dès que la tâche est apprise, dans TOUS les bras.
Ainsi la différence entre les bras ne vient que de la couche cachée.

## 3. Les 4 mécanismes demandés

### 3.1 Croissance adaptative
- Départ : 16 neurones. Seuil d'erreur fixé d'avance : exactitude d'entraînement ≥ 0.90.
- Si le seuil n'est pas atteint après un bloc de 150 pas, on ajoute 8 neurones neufs
  (poids aléatoires, sortie initialisée petite mais non nulle) et on réessaie.
- Maximum 6 tentatives (donc 48 neurones ajoutés par tâche), plafond dur 160 neurones.
- Mesure : neurones ajoutés par tâche, total, et si le nombre d'ajouts par tâche se stabilise.

### 3.2 Étiquette de réussite
Règle écrite ici et appliquée telle quelle : une fois la tâche k apprise,
on calcule l'activation moyenne de chaque neurone actif sur le jeu d'entraînement de la tâche,
et on étiquette les **K = 8 neurones de plus forte activation moyenne** (à égalité, plus petit id).
Format : `T<k>-<id sur 3 chiffres>`, ex. `T3-014`. Les autres neurones actifs ne sont pas étiquetés.

### 3.3 Proximité et communication
- Positions initiales uniformes dans [-1, 1]².
- Après chaque tâche, attraction proportionnelle à la co-activation :
  `p_i += eta * sum_j w_ij (p_j - p_i) / sum_j w_ij`, `w_ij` = co-activation normalisée sur la
  tâche, `eta = 0.2`, déplacement plafonné à 0.05 par tâche (anti-effondrement).
- Communication probabiliste : `p(d) = exp(-d² / sigma²)`, `sigma = 0.7`.
  À chaque passe avant, un lien (i,j) est tiré selon `p(d_ij)` et transmet
  `h_i += gamma * c_ij * h_j`, `gamma = 0.5`, `c_ij` poids latéral fixe dans [-0.2, 0.2].
  Seuls les neurones actifs communiquent. En évaluation, on utilise l'espérance de `p` (pas de tirage).
- Ablation : bras `no_comm` (gamma = 0, mêmes positions, mêmes étiquettes).

### 3.4 Réseau routeur
Petit MLP séparé (52 → 48 → 8). Entrée : descripteur statistique de la tâche calculé
**uniquement sur des entrées non étiquetées** : moyenne, écart-type et moyenne des |x| par
dimension (48 valeurs) + norme moyenne, min, max, fraction |x| > 0.3 (4 valeurs).
Sortie : symbole de tâche (1 des 8). Entraîné hors ligne sur des descripteurs de sous-lots
du jeu d'entraînement, évalué sur des descripteurs de sous-lots du jeu de test.
Il ne voit jamais `y`. Exactitude mesurée séparément.

### 3.5 Activation par étiquette + halo
Pour la tâche k : actifs = neurones étiquetés `Tk-*` ∪ neurones encore non étiquetés
(capacité libre) ∪ halo.
Halo = les `round(halo_frac * H)` neurones les plus proches (distance 2D minimale à un neurone
étiqueté de la tâche), hors neurones déjà actifs.
Tous les autres neurones : activation forcée à 0 et poids restaurés bit à bit après chaque pas.
Halo testé : 0 %, 25 %, 50 %.

## 4. Bras comparés

| bras | croissance | étiquettes+masque | halo | communication |
|------|-----------|-------------------|------|----------------|
| `full` | oui | oui | 25 % | oui |
| `no_halo` | oui | oui | 0 % | oui |
| `halo50` | oui | oui | 50 % | oui |
| `no_growth` | non (H = 160 dès le départ) | oui | 25 % | oui |
| `no_comm` | oui | oui | 25 % | non |
| `mono` | non (H = taille finale du bras full) | non (aucun masque) | — | non |

`mono` reçoit le même nombre de pas par tâche (3 blocs de 150 pas, sans croissance) et les mêmes
têtes gelées. C'est le témoin de l'oubli catastrophique.

## 5. Critères décidés d'avance

1. **Apprentissage** : chaque tâche doit atteindre ≥ 0.80 d'exactitude de test après son
   apprentissage, sinon le bras échoue sur ce point.
2. **Rétention (critère capital)** : soit `P_k` l'exactitude sur les 3 premières tâches juste
   après leur apprentissage et `F_k` après toutes les tâches.
   `perte_bras = mean_{k=1..3}(P_k - F_k)`, idem pour `mono`.
   Le bras est **RETENU** si `perte_bras < 0.5 * perte_mono` (il perd moins de la moitié de ce
   que perd le monolithique) et si sa rétention finale moyenne sur T1..T3 est ≥ 0.80.
3. **Routage** : exactitude du symbole choisi ≥ 0.90.
4. **Sparsité** : part de neurones activés par tâche, mesurée ; écart au halo visé (25 %) rapporté.
5. **Croissance** : neurones par tâche et total ; croissance « stabilisée » si le nombre
   d'ajouts de la dernière tâche ≤ celui de la première.
6. **Coût** : paramètres, secondes par pas, RSS max, durée du run.

## 6. Plan d'exécution

- Graines : 0 et 1 sur les 6 bras (minimum 2, exigé). Graine 2 en plus sur `full` si le temps le permet.
- Runs séquentiels (un seul run lourd à la fois), plafond 20 min par run, horloge totale ≤ 120 min.
- Tests unitaires avant les runs.
- Sorties : un CSV par famille dans `results/` + `docs/RESULTS.md`.

## 7. Pièges assumés

- Un simple masque par tâche peut suffire à protéger la rétention. Le bras `no_growth` et
  l'ablation `no_comm` disent si la croissance et la communication y sont pour quelque chose.
- Le halo peut « emprunter » des neurones d'anciennes tâches : c'est le risque mesuré par 0/25/50 %.
- L'attraction peut effondrer les positions et saturer `p(d)` à 1 : on mesure la distance moyenne
  et `p` moyen, tâche par tâche.
- Aucune comparaison avec des chiffres du projet P.U.L.S.E. réel : tout est recalculé ici.
