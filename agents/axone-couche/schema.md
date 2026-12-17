# Couche AXONE pour P.U.L.S.E. — schéma

## 1. Où la couche s'insère

Elle vit **dans l'état caché uniquement**, au même point que les ponts v6
(après `emb(x) + memory(h)`, avant CTM → refine → branches → adapter → tête) :

```
x (B,L) ids BPE 1024
  └─► h = base.emb(x) ; h = h + base.memory(h)
        └─► couche AXONE : h' = h + gate ⊙ (0.50 · Δ_principal + 1.08 · Δ_experts)
              gate = 0^48 à l'initialisation  ⇒  h' = h, logits identiques au socle
              aucune modification directe des logits, socle jamais modifié
      └─► CTM → refine → branches → adapter → head(norm(h)) + aux_scale·CTM
```

Vérifié : écart maximal des logits `axone − contrôle = 0.0` au pas 0
(`tests/test_axone_ref.py`). La porte est vectorielle (48), nulle au départ,
pour que le gradient de la porte soit non nul (la branche produit un Δ non nul
grâce aux vecteurs de sortie initiés à N(0, 0.05)).

## 2. Encodeur 256-D par hachage (non appris)

Port Python exact de `src/lib/model.ts` d'AXONE (vérifié contre Node 24) :

- `hashString` : FNV-1a 32 bits + mélange murmur (`0x01000193`, `0x85ebca6b`, `0xc2b2ae35`).
- `Rng` : mulberry32 (état 32 bits).
- `tokenEmbedding` : 256 tirages `u1 + u2 − 1` (somme de deux uniformes), normalisés L2.
- `stem` et `encodeSignal` / `encodeWeighted` (mêmes règles : poids de récence
  0,65→1,0, mots vides 0,1, bigrammes de contenu 0,4).

Pour la couche : la table des 1024 jetons BPE est précalculée avec
`tokenEmbedding(stem(jeton)) × poids_contenu` (1,0 contenu, 0,1 mot vide, 0 non alphanumérique).
Le signal de routage à la position t est la moyenne pondérée causale des 32 derniers
jetons (noyau 0,65→1,0, convolution 1D par canal), normalisée L2.
Adaptations : pas de terme bigramme dans le signal (coût des paires BPE), fenêtre
32 jetons BPE au lieu de 96 mots.

## 3. Routage : 5 familles, 72 experts

- 72 experts AXONE exportés depuis `axone_ref/corpus.ts` : T 24, R 16, C 12, M 10, V 10.
- Centroïdes 72×256 identiques à AXONE (`encodeWeighted` : nom+phrase ×5, mots-clés ×4,
  questions EXTRA ×2,5, spécialité ×1, connaissance ×0,55), normalisés.
- Par position :
  - `cos = cosinus(signal, centroïde)` ;
  - score mots-clés = présence de radicaux (stem) du jeton dans les 8 derniers pas,
    divisée par √(nombre de jetons de contenu), plafonnée à 1 (approximation BPE de
    `keywordsOf` par mots) ;
  - `base = 0.62·cos + 0.38·score_mots_clés` ;
  - score famille = `0.72·max + 0.28·moyenne(top 3)` ; bonus famille +0.015 ;
  - voisinage : `proximité = 0.72·score + 0.28·cos(ancre, candidat)`, top 50 (3..50) ;
  - softmax température 0,07 sur le voisinage ;
  - seuil d'incertitude 0,55 : si p(top) < 0,55, jusqu'à 3 experts (p ≥ 0,1 et
    écart de score < 0,12), poids ∝ p² ;
  - repli généraliste T-0001 (poids 0,55) si le meilleur score < 0,1.

## 4. Micro-neurones épars adressés par hachage

- **Principal** : capacité 4 000 000 d'adresses. Traits de contexte (poids AXONE) :
  n-grammes 1..4 (1,15 / 1,65 / 2,05 / 2,35), jeton −2 (0,45), saut (−3, dernier) (0,8),
  jeton −3 (0,25), sac de jetons de contenu distincts sur 8 pas (0,16), suffixe/préfixe
  (0,2 / 0,15, longueur > 4). Adressage : hachage 64 bits déterministe des ids BPE
  modulo 4 000 000. Seules les adresses touchées par les 1 400 lots d'entraînement
  (2801..4200) sont matérialisées (~1,36 M / 4 M) ; les autres sont ignorées à
  l'inférence (`createMissing=false`).
- **Experts** : capacité 1 000 000 d'adresses par expert. Traits : `n1:jeton` (1,15) et
  croisement `e1:expert×dernier jeton` (0,75). Adresses exactes `hashString` modulo 1 000 000 ;
  147 202 lignes uniques matérialisées sur 72×1 000 000 (≤ 2046 / expert).
- Activation : `a = tanh(g·x + b)` ; gradient à travers tanh vers gain `g` et biais `b`
  par rétropropagation ; clamps AXONE après chaque pas : `g ∈ [0,2; 2,5]`,
  `b ∈ [−1, 1]`, synapses `∈ [−6, 6]`. Mise à jour AdamW paresseuse : seules les lignes
  actives du lot bougent (pas de décroissance sur les lignes inertes).
- Sortie : par table, `z = Σ a·v` (v ∈ R⁸ par adresse), projection linéaire 8→48.

## 5. Combinaison 0.50 / 1.08 et softmax échantillonnée

- `Δ_principal` et `Δ_experts = Σ_k w_k · Δ(x_t, expert_k)` sont combinés avec les
  coefficients AXONE : `0.50·Δ_principal + 1.08·Δ_experts` (appliqués au résidu caché,
  pas aux logits).
- Tête auxiliaire de prédiction `Linear(8 → 1024)` sur `z_comb = 0.50·z_principal + 1.08·z_experts`,
  entraînée par **softmax échantillonnée** AXONE : 1 cible + 12 négatifs durs
  (top logits hors cible) + 4 négatifs aléatoires, perte `logsumexp(sélection) − logit(cible)`,
  poids 0,1 dans la perte d'entraînement (la perte principale reste CE_LM).

## 6. Ce qui ne transfère pas tel quel

- **Ordonnanceur par paquets persistants** (unités de travail et paquets en PostgreSQL,
  budget 3+17·puissance ms) : infra d'application ; la règle étape 10 interdit les paquets
  pour l'entraînement normal et la couche tient en RAM. Non utilisé ici.
- **Softmax échantillonnée comme objectif principal** : PULSE est un LM BPE à 1024 sorties ;
  elle devient une perte auxiliaire, la CE_LM reste le critère.
- **Génération heuristique** d'AXONE (pénalités de répétition, fréquence, noyau) : hors couche.
- **Traits condition / réponse** (`<reponse>`, croisement signal×condition) : pas de prompt
  réponse dans le corpus PULSE.
- **Capacités exactes 4M/1M** : conservées comme espace d'adressage ; matérialisation
  limitée aux adresses touchées (1,36 M et 147 202). La table principale utilise un
  hachage 64 bits d'ids BPE (pas `hashString` sur chaînes) pour tenir en CPU.

## 7. Banc de mesure

- Socles : 605 538 p, BPE 1024, dim 48, seq 128, 2800 pas, graines 0,1,2 (entraînés ici).
- Ordre B : conjoint 600 pas (lots 3601..4200, lr socle 1,5e-3, ponts 3e-3) puis
  ponts seuls 800 pas (lots 2801..3600, socle figé, lr ponts 3e-3), AdamW wd 0,01.
- Contrôle : socle seul, 600 pas, CE_LM, aucun pont.
- Référence v6 : pont MLP dense 384 seul (37 440 p, porte vectorielle 0,1), sans clé,
  sans mémoire, sans spécialiste, CE_LM.
- Métriques : `val_full` (4101 fenêtres), `val_sub256`, `test40` (`e10_test_phrases.csv`,
  40 phrases), test élargi (`test_large_v3.csv`, 275 phrases / 24 827 jetons), test externe
  v6 reconstruit (`test_ext_v6.csv`, 462 phrases / 40 620 jetons, sha256 `1ee14819…`),
  top-1 jeton, routage, pic RSS (garde 5,80 Gio), temps, paramètres.
- 3 graines minimum ; comparaisons appariées, SE = σ(ddof=1)/√n, p bilatéral Student.
