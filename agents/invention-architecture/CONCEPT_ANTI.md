# Concept 2 — ANTI : auto-correction contrastive sur sa propre erreur top-1

**Statut** : prototypé et mesuré dans ce dossier (`RAPPORT.md`, bras `anti`, 400 pas,
socle v7 gelé, 3 graines). Prédictions ci-dessous écrites avant toute mesure du bras.

## 1. Problème visé

La perte d'entraînement v7 (`CE lissée 0,05`) dit seulement « monte le jeton correct ».
Elle ne dit pas **quel jeton faux le modèle préfère actuellement** au bon endroit. Or
l'erreur la plus informative est le jeton que le modèle confond déjà avec la cible : sa
propre erreur top-1. Un modèle qui apprend en ligne sur ses propres erreurs devrait
corriger ces confusions systématiques plus vite, sans étiquette supplémentaire et sans
second modèle. La distillation born-again (écartée) utilisait un professeur externe ; ici
le seul « négatif » est la prédiction courante du modèle lui-même, détachée.

## 2. Mécanisme exact

Pour chaque jeton `t` d'un lot, soit `z_t ∈ R^{1024}` les logits et `y_t` la cible.

1. **Erreur propre** (détachée, aucune rétropropagation à travers la sélection) :
   ```
   ŷ_t = argmax_{k ≠ y_t} z_{t,k}
   ```
2. **Marge contrastive auto-supervisée** :
   ```
   L_anti = (1/(B·T)) Σ_t  ReLU( z_{t,ŷ_t} − z_{t,y_t} + m ),    m = 0,5
   ```
   Le gradient pousse `z_{t,y_t}` vers le haut et `z_{t,ŷ_t}` vers le bas. La marge est
   nulle (donc aucun gradient) quand le bon jeton dépasse déjà le mauvais de plus de `m`.
3. **Perte totale** :
   ```
   L = CE_lissée(0,05)(z, y) + λ · L_anti,        λ = 0,1
   ```
   Le reste du réseau, l'optimiseur (AdamW, lr 3e-3, wd 0,01, clip 1,0) et le protocole
   sont identiques au contrôle.

`ŷ_t` est recalculé à chaque pas sur le lot courant : c'est un apprentissage en ligne sur
ses propres erreurs. Aucun paramètre, aucun état persistant, aucune mémoire ne sont
ajoutés.

## 3. Pourquoi cela pourrait augmenter l'intelligence sans coût explosif

- **Signal d'erreur plus riche** : la CE donne une pression sur 1024 classes proportionnelle
  à la probabilité ; la marge cible la confusion dominante, y compris quand la cible est
  déjà en tête mais de peu (`marge < m`). C'est un signal de marge adapté aux jetons
  hésitants, gratuit en paramètres.
- **Apprentissage sur ses propres erreurs** : la paire (cible, mauvais jeton élu) est
  exactement l'erreur que le modèle fait à ce stade ; elle évolue avec lui, comme un
  curriculum auto-généré par l'erreur.
- **Coût** : une sélection `argmax` sur 1024 valeurs par jeton (≈ 1 024 comparaisons) et
  quelques opérations élémentaires, soit ≈ 0,17 % des 634 819,5 MACs par jeton du v7.
  Aucun paramètre ajouté, aucun changement d'architecture.
- **Différence avec les pistes écartées** : pas de distillation (pas de professeur), pas de
  tête spécialiste, pas de porte de confiance au softmax (la marge agit pendant
  l'entraînement seulement, pas à l'inférence), pas de poids rapides ni de second passage.

## 4. Coût exact

| poste | contrôle | ANTI |
|---|---:|---:|
| paramètres pont | 37 440 | 37 440 |
| paramètres totaux | 642 978 | 642 978 |
| MACs pont / jeton | 36 864 | 36 864 |
| MACs totaux / jeton | 634 819,5 | ≈ 634 819,5 + ~1 100 ops ≈ ×1,0017 |
| ratio vs v7 par jeton | ×1,0000 | **≈ ×1,002** |
| état ajouté | 0 | 0 |

## 5. Prédictions chiffrées avant mesure

Protocole : socle `base_s{seed}.pt` gelé, 400 pas, lots 2801..3200, batch 8, séquence 128,
lr 3e-3, AdamW wd 0,01, clip 1,0, lissage 0,05, graines 0–2 ; bancs `wiki_ext` (critère) et
`wiki_large`. Δ = ANTI − contrôle (bpc, négatif = mieux).

- **H1** : `Δ(wiki_ext) ≤ −0,002`, au moins 2/3 graines gagnantes.
- **H2** : `Δ(wiki_large) ≤ −0,0015`, même signe que `wiki_ext` sur au moins 2/3 graines.
- **H3 (mécanisme)** : la marge active (`hinge_mean > 0`) sur une fraction non nulle des
  jetons à chaque pas, et la CE d'entraînement ne se dégrade pas de plus de 0,10 nat par
  rapport au contrôle au dernier pas (le terme anti ne doit pas casser l'apprentissage
  du langage).
- **H0 honnête** : la CE lissée est déjà bien calibrée ; une marge trop forte peut
  dégrader le BPC (`Δ ≥ 0`) ou n'apporter qu'un gain de marge sans effet sur la
  probabilité hors distribution. Un `|Δ| < 0,001` = « non démontré à ce budget ».

Ordre de grandeur attendu : −0,001 à −0,006 bpc (0,03–0,2 % relatif). Ce n'est pas une
hausse « considérable » d'intelligence ; c'est un test propre d'un mécanisme
d'apprentissage à coût quasi nul.

## 6. Risques

- **Conflit avec le lissage** : la CE lissée pousse déjà les logits hors cible vers une
  valeur basse ; la marge peut sur-pénaliser les jetons déjà bien classés si `m` ou `λ`
  sont trop grands. Un balayage `λ ∈ {0,03, 0,1, 0,3}` et `m ∈ {0,25, 0,5, 1,0}` serait
  nécessaire.
- **Sélection non différentiable** : `ŷ_t` change de pas en pas ; le gradient peut
  osciller entre plusieurs mauvais jetons. Le détachement de `ŷ_t` évite un gradient de
  second ordre mais pas l'instabilité de cible.
- **Effet sur la calibration** : forcer une marge peut rendre le modèle trop confiant ;
  le BPC d'évaluation peut s'améliorer ou se dégrader selon les cas.
- **3 graines** : faible puissance ; verdict limité à « signal » ou « non démontré ».
- **Un seul régime** : 400 pas sur socle gelé ; pas de mesure en phase conjointe ni
  prolongée.
