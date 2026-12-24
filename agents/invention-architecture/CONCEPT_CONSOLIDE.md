# Concept 3 — CONSOLIDE : trace éphémère consolidée en méta-plasticité par neurone

**Statut** : prototypé et mesuré dans ce dossier (`RAPPORT.md`, bras `consolide`, 400 pas,
socle v7 gelé, 3 graines). Les prédictions ci-dessous ont été écrites avant la mesure du
bras. Résultat : effet minuscule et cohérent (−3e-5 à −6e-5 bpc, 6/6 paires), seuils
H1/H2/H3 non atteints en ampleur ; non retenu en l'état.

## 1. Problème visé

Adam applique la même dynamique par paramètre à tous les neurones cachés du pont, alors
que leur crédit d'apprentissage réel n'est pas égal. Certains neurones reçoivent des
gradients qui **confirment** leurs pas précédents (leur direction est stable et utile) ;
d'autres oscillent (gradients qui contredisent le pas précédent). Un mécanisme
d'apprentissage « éphémère → lent » devrait mesurer cette cohérence dans la trace à court
terme et la consolider en une plasticité lente par neurone : accélérer les neurones qui
apprennent de façon cohérente, freiner ceux qui oscillent. C'est l'analogue, dans le
pont, d'une consolidation synaptique : la trace rapide (accord gradient / dernier pas)
devient une variable lente lisible pendant l'entraînement.

## 2. Mécanisme exact

Soit `j ∈ {1..384}` un neurone caché du pont dense v7, avec sa colonne de sortie
`W_out[:,j] ∈ R^48` et sa rangée d'entrée `W_in[j,:] ∈ R^48`.

1. **Trace éphémère** (par pas d'entraînement, avant la mise à jour) : soit
   `g_j = ∇_{W_out[:,j]} L_t` le gradient de la CE courante et `Δ_j(t-1) = W_out[:,j](t-1)
   − W_out[:,j](t-2)` le dernier pas réellement appliqué par l'optimiseur. On définit
   l'accord signé :
   ```
   u_j(t) = − ( g_j · Δ_j(t-1) ) / ( ||g_j||₂ · ||Δ_j(t-1)||₂ + ε )  ∈ [−1, 1]
   ```
   `u_j > 0` : la descente actuelle va dans le même sens que le dernier pas (crédit
   confirmé). `u_j < 0` : le gradient contredit le dernier pas (oscillation).
2. **Méta-plasticité lente** (une variable scalaire par neurone, initialisée à 1) :
   ```
   m_j ← clamp( m_j + η_m · tanh(κ · u_j(t)), 0,5, 1,5 )
   ```
   avec `η_m = 0,002`, `κ = 2`. `m_j` varie lentement (au plus ±0,002 par pas, borné).
3. **Mise à jour modulée** : au pas d'Adam, les mises à jour de la rangée d'entrée et de
   la colonne de sortie du neurone `j` sont multipliées par `m_j` :
   ```
   W_in[j,:]   ← W_in[j,:]   + m_j · AdamStep( W_in[j,:] )
   W_out[:,j]  ← W_out[:,j]  + m_j · AdamStep( W_out[:,j] )
   ```
   (le biais `b_in[j]` suit le même facteur). Les autres paramètres (LN, porte `g`) ne
   sont pas modulés.
4. **Réinitialisation** : `m_j` et `u_j` sont remis à leur valeur initiale au début de
   chaque run ; ce ne sont pas des paramètres appris par gradient, aucun poids nouveau
   n'est ajouté. À l'évaluation, `m_j` n'existe plus (inférence strictement égale au
   contrôle).

## 3. Pourquoi cela pourrait aider sans coût explosif

- **Crédit local par module** : chaque neurone caché reçoit une mesure locale de la
  cohérence de son propre apprentissage (produit scalaire gradient × dernier pas),
  sans rétropropagation supplémentaire ni loss auxiliaire.
- **Consolidation** : la trace rapide `u_j(t)` (une étape) est intégrée dans une variable
  lente `m_j`, qui borne l'amplitude des pas sur tout l'entraînement. C'est la version
  « méta-plasticité » de la consolidation mémoire éphémère → poids lents.
- **Coût** : zéro paramètre, zéro MAC à l'inférence ; à l'entraînement, deux produits
  scalaires de longueur 48 par neurone et par pas (≈ 37 000 multiplications, ~6 % du
  coût du pont, négligeable devant les 634 819,5 MACs/jeton du modèle).
- **Différence avec les pistes écartées** : pas de poids rapides ni TTT (aucune mise à
  jour de poids pendant le forward), pas de TTT en ligne, pas d'adaptateur, pas de
  routeur, pas de règle du premier neurone.

## 4. Coût exact

| poste | contrôle | CONSOLIDE |
|---|---:|---:|
| paramètres pont | 37 440 | 37 440 |
| paramètres totaux | 642 978 | 642 978 |
| MACs pont / jeton (inférence) | 36 864 | 36 864 |
| MACs totaux / jeton | 634 819,5 | 634 819,5 |
| ratio vs v7 par jeton | ×1,0000 | **×1,0000** |
| état d'entraînement ajouté | 0 | 2 × 384 scalaires (`m_j`, `u_j`) |

## 5. Prédictions chiffrées avant mesure

Protocole prévu : identique à `RAPPORT.md` (socle `base_s{seed}.pt` gelé, 400 pas, lots
2801..3200, batch 8, séquence 128, lr 3e-3, AdamW wd 0,01, clip 1,0, lissage 0,05,
graines 0–2 ; `wiki_ext` critère, `wiki_large` secondaire). Δ = CONSOLIDE − contrôle.

- **H1** : `Δ(wiki_ext) ≤ −0,0015`, au moins 2/3 graines gagnantes.
- **H2** : `Δ(wiki_large) ≤ −0,001`, même signe sur au moins 2/3 graines.
- **H3 (mécanisme)** : `m_j` se répartit réellement (écart-type final ≥ 0,05 ; au moins
  10 % des neurones sous 0,95 et 10 % au-dessus de 1,05) et la corrélation entre `m_j`
  final et l'utilité `U_j` finale est positive.
- **H0 honnête** : Adam normalise déjà chaque paramètre ; moduler par un scalaire lent
  peut n'ajouter que du bruit. Un `|Δ| < 0,001` signifie « non démontré à ce budget ».

## 6. Risques

- **Redondance avec Adam** : la normalisation par `√v` capte déjà une partie de
  l'échelle ; la modulation peut être neutre ou nuisible.
- **Signal `u_j` bruité** : le gradient d'un mini-lot est bruité ; le produit scalaire
  avec le dernier pas peut être dominé par le bruit, d'où le `tanh` et la borne ±50 %.
- **Dérive** : si `m_j` sature à 1,5 sur des neurones sur-confidents, l'oubli peut
  s'accélérer ; un ancrage vers 1 (`m_j ← m_j + η_m(tanh(κ u_j) − 0,01(m_j − 1))`) serait
  à ajouter avant un run long.
- **Non testé** : aucune affirmation de gain n'est faite ici ; le concept reste une
  proposition falsifiable.
