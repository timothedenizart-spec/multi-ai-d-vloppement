# Concept 3 — VITAL : neurones à vitalité et ré-adressage dynamique

**Statut** : concept non testé (aucune mesure dans ce dossier ; prédictions à tester plus tard).

## 1. Problème visé

Dans un pool routé comme NAB, la topologie est **statique** : les adresses `a_j`, les entrées
`u_j` et les sorties `v_j` sont fixées à l'initialisation, puis mises à jour par descente de
gradient. Deux pathologies apparaissent :
- des neurones meurent (jamais sélectionnés) et leur capacité est perdue ;
- des neurones sur-utilisés saturent et le routeur cesse d'explorer.

Le vivier de neurones devrait se **réorganiser pendant le forward** : la sélection d'un jeton
devrait modifier la disponibilité des neurones pour les jetons suivants (fatigue / récence),
et les neurones dormants devraient être ré-adressés vers les directions d'erreur résiduelles.

## 2. Mécanisme exact

Pool de `N` neurones (mêmes `u_j, b_j, v_j, a_j, c_j` que NAB), plus un état scalaire de
**vitalité** `V_j(t) ∈ [0,1]` par neurone, initialisé à 1, mis à jour causalement le long de la
séquence (état interne, non paramétrique) :

```
à chaque jeton t :
  s_{t,j} = a_j^T z_t + c_j - β · log(U_j(t-1) + ε)      (β scalaire appris, init 0,1)
  J_t     = TopK_k(s_t)
  w_{t,j} = k · softmax_{l ∈ J_t}(s_{t,l})
  δ_t     = g ⊙ Σ_{j ∈ J_t} w_{t,j} GELU(u_j^T z_t + b_j) v_j
  U_j(t)  = γ · U_j(t-1) + (1 - γ) · 1[j ∈ J_t]         (trace d'usage, γ = 0,99)
  V_j(t)  = 1 - U_j(t)                                   (vitalité = 1 - usage récent)
```

Le terme `-β log(U_j + ε)` est une **rétroaction homéostatique** : un neurone très récent est
moins récompensé, un neurone inutilisé est favorisé. La topologie active change donc pendant
le forward, sans poids supplémentaires (seulement `β` et `γ`).

**Ré-adressage (entre les pas d'entraînement)** : tous les `T = 100` pas, les neurones dont
`V_j` moyen est sous `θ = 0,05` sont considérés dormants. Pour chacun, on tire une direction
`r` parmi les jetons du dernier lot où l'erreur de prédiction est la plus forte (par exemple
les 5 % de jetons de plus grande perte CE), et on remplace :
```
a_j ← Normalize(z_t)          (adresse du jeton le plus mal prédit)
u_j ← a_j                     (ou interpolation 0,5 u_j + 0,5 a_j)
v_j ← petit bruit (0,5/√k)
```
Le neurone redevient actif sans modifier le routeur des autres neurones. Coût : O(N·d) tous
les 100 pas, négligeable devant 400–4 000 pas.

## 3. Pourquoi cela pourrait augmenter l'intelligence sans coût explosif

- **Capacité récupérée** : chaque neurone dormant est réaffecté à une direction d'erreur réelle
  du flux au lieu de rester mort. À calcul constant (mêmes k neurones actifs par jeton), le
  modèle utilise effectivement tout son pool.
- **Diversité de routage** : la trace d'usage `U_j` empêche un petit groupe de neurones de
  monopoliser les jetons ; elle agit comme une régularisation d'exploration gratuite (pas de
  perte auxiliaire à régler, pas de gradient supplémentaire).
- **Adaptation en ligne** : la fatigue est recalculée à chaque forward, donc le régime de
  calcul dépend du contexte de la séquence (un texte répétitif n'active pas les mêmes neurones
  qu'un texte technique), sans attention ni état matriciel.
- **Coût** : le terme `-β log(U+ε)` est une soustraction de `N` scalaires par jeton, soit
  N = 512 additions, négligeable. `U_j(t)` est O(N) par position, à comparer aux 36 912 MACs
  du pont NAB. Les paramètres ajoutés sont 1 scalaire (`β`) ; le ré-adressage ne change pas le
  nombre de paramètres.
- **Nouveauté pour le projet** : ce n'est ni un modèle à poids rapides (pas de mise à jour de
  matrices pendant le forward), ni une mémoire à clés (les adresses sont des paramètres du
  routeur), ni une boucle de profondeur (aucune passe supplémentaire). C'est une **dynamique
  homéostatique d'allocation** entre neurones.

## 4. Coût estimé (base NAB N=512, k=128)

| poste | params ajoutés | opérations ajoutées / jeton |
|---|---:|---:|
| coefficient `β` | 1 | 512 soustractions + 512 `log` (ou table de log) |
| trace `U` | 0 | 512 mises à jour EMA |
| ré-adressage /100 pas | 0 | 512 × 48 lectures/écritures occasionnelles |
| **total** | **1** | **~1 500 opérations (≈ 4 % des MACs du pont NAB)** |

Total : 74 945 p, ~36 912 MACs linéaires (+ log/EMA). Le coût reste ≈ ×1,0001 du v7.

## 5. Ce qui est falsifiable (prédiction pour un test futur, non mesurée ici)

Protocole recommandé : même protocole apparié que NAB, mais **plus long** (≥ 4 000 pas ou
socle dégelé), car le ré-adressage a besoin de temps pour agir. Comparaisons appariées :
`VITAL` vs `NAB statique` à nombre de neurones, k, pas et lr égaux.

Prédictions :
1. À 4 000 pas, Δ(VITAL − NAB statique) sur `clean_ext` ≤ **−0,0010 bpc**, ≥ 2/3 graines.
2. La fraction de neurones dormants (jamais sélectionnés sur les 200 derniers pas) chute
   d'au moins 50 % par rapport à NAB statique (ex. ≤ 1 % contre ≥ 2 %).
3. L'entropie normalisée de charge augmente d'au moins 0,03 par rapport à NAB statique.
4. **Falsification** : si à 400 pas l'effet est dans le bruit (< 0,0005 bpc), c'est attendu et
   ne condamne pas le concept ; si à 4 000 pas Δ > −0,0003 bpc ou si la fraction dormante ne
   baisse pas, le concept est rejeté.

## 6. Risques

- **Instabilité** : ré-adresser un neurone dont le gradient d'équilibrage est encore actif peut
  détruire une feature naissante ; il faut un seuil et une période prudents.
- **Boucle rétroactive** : `U_j` est une trace par neurone sur la séquence ; en évaluation par
  phrases longues (jusqu'à 455 jetons), la fatigue peut dériver vers une quasi-uniformité.
- **Bénéfice retardé** : à 400 pas gelés (protocole de ce dossier), le pool NAB n'a pas le temps
  de mourir ni de se ré-adresser ; le test à 400 pas serait peu informatif.
- **Confusion avec NAB** : il faut impérativement comparer à NAB statique, pas à `base384`,
  pour isoler l'effet de la vitalité.
- **Implémentation** : la trace `U` doit être vectorisée par séquence (pas de boucle Python
  lourde) ; sinon le surcoût mural peut dépasser le surcoût en MACs.
