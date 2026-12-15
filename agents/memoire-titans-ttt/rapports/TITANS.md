# Mémoire Titans et Test-Time Training — description du prototype

Deux mécanismes, un même but : adapter un petit modèle **pendant** l'inférence,
sans toucher (ou en touchant peu) à ses poids lents.

## 1. Mémoire associative (type Titans)

État : une matrice `M ∈ R^{d_k × d_v}` par séquence, `d_k = d_v = 32`, plus un
tampon de momentum `S` de même forme. `d_h = 128` (taille cachée du GRU).

À chaque pas `t`, à partir de l'état caché `h_t` :

```
k_t = k_t / ||k_t||        avec k_t = W_k h_t      (clé, normalisée)
v_t = W_v h_t                                     (valeur)
q_t = q_t / ||q_t||        avec q_t = W_q h_t      (requête de lecture)

# 1. oubli (variante « gate » seulement)
M ← M ⊙ σ(W_f h_t)                                (une porte par dimension de valeur)

# 2. surprise : gradient de la perte associative ½ ||M k_t − v_t||²
g_t = (M k_t − v_t) ⊗ k_t                         (produit extérieur)

# 3. mise à jour
M ← M − η g_t                                     (variante « none »)
S ← μ S − η g_t ;  M ← M + S                      (variante « momentum », μ = 0,9)

# 4. lecture (après écriture)
y_t = W_o (M q_t)   →   h_t ← h_t + y_t
```

`η = softplus(log_eta)` est **appris** : le modèle choisit l'amplitude de ses
mises à jour, ce qui évite de régler ce paramètre à la main.

Pourquoi ces trois éléments :

- **surprise** : `M` ne bouge que là où la reconstruction clé→valeur est fausse,
  donc l'écriture est sélective ;
- **momentum** : les directions d'écriture persistantes s'accumulent
  (mémoire à long terme), les directions contradictoires s'annulent ;
- **porte d'oubli** : `σ(W_f h_t)` décroît les traces non entretenues, ce qui
  évite la saturation de `M` quand le flux est long.

Le gradient de la perte de reconstruction est calculé analytiquement (produit
extérieur), pas par `autograd` à l'intérieur de la boucle : c'est la règle
d'apprentissage de la mémoire, pas une couche à entraîner. L'état `M` reste
dans le graphe (BPTT complet sur le contexte, 128 pas au plus), donc `W_k`,
`W_v`, `W_q`, `W_o`, `W_f` et `η` reçoivent un gradient.

`M` est transporté d'un bloc de contexte au suivant (`state`), et la mémoire
fonctionne donc sur un flux plus long que la fenêtre d'entraînement. Un test
vérifie que deux blocs avec état donnent exactement le même résultat que le
flux entier.

## 2. Test-Time Training (TTT)

Poids rapides de rang faible : `W = U·V`, `U ∈ R^{d_h × r}` appris, `r = 16`,
`V ∈ R^{r × d_h}` **réinitialisé à zéro au début de chaque séquence**.

Tâche auto-supervisée (proxy), causale : prédire `h_{i+1}` depuis `h_i`.

Dans un bloc `[s, e)` de 32 pas :

1. si `s > 0`, on prend les paires `(h_i, h_{i+1})` du bloc **précédent**
   (`i + 1 ≤ s − 1`) ;
2. on fait `n_inner = 2` pas de SGD sur `V` :
   `V ← V − lr · ∇_V ½ ||U V h_i − h_{i+1}||²`, gradient analytique,
   `lr = 0,05` ;
3. on applique `f_t = U V_t h_t` à tout le bloc courant, puis
   `h_t ← h_t + 0,5 · W_o f_t`.

Conséquences :

- **aucune fuite du futur** : la tête utilisée pour le bloc `b` n'a vu que des
  paires strictement antérieures au bloc. Un test le vérifie : modifier les
  tokens à partir de la position `p` ne change pas les sorties avant `p` ;
- le coût est celui de `2 × T/32` petits produits matriciels par passe
  avant, soit **~1,2 ms de plus par pas** en entraînement (mesuré, voir
  `results/cout.csv`) ;
- seule la tête apprend pendant l'inférence ; le GRU reste inchangé, ce qui
  évite l'oubli catastrophique que provoquerait une adaptation complète.

## 3. Ce qui n'est *pas* implémenté (limites assumées)

- pas de mémoire persistante entre les séquences : `M` et `V` vivent le temps
  d'une séquence, ils ne sont pas consolidés dans les poids lents ;
- pas d'attention : le socle est un GRU (choix pour tenir en CPU) ;
- TTT limité à une tête linéaire de rang 16 sur une cible auto-supervisée
  locale, pas une adaptation multi-couches ;
- le TTT n'est pas entraîné en méta-apprentissage (pas de boucle
  « apprendre à apprendre ») ; seule la tête est optimisée par la perte de langue.
