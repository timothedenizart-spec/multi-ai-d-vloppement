# Concept 1 — BOURGEON : réallocation de capacité par élagage et repousse alignée au gradient

**Statut** : prototypé et mesuré dans ce dossier (`RAPPORT.md`, bras `bourgeon`, 400 pas,
socle v7 gelé, 3 graines). Prédictions ci-dessous écrites avant toute mesure du bras.

## 1. Problème visé

Le pont v7 (48→384→48) a une largeur fixée à l'initialisation. En 400 pas sur socle gelé,
certains neurones cachés dérivent vers une utilité faible : petite colonne de sortie et/ou
faible activation moyenne. Ils consomment des paramètres et du calcul sans porter de
fonction. En parallèle, la direction résiduelle que la perte demande encore (le gradient
par rapport à l'état normalisé) n'est pas nécessairement couverte par les neurones
existants. Le pont ne se **réorganise** pas : il ne fait que déplacer des poids dans une
topologie et un vivier figés. Les mécanismes de routage testés (MoE top-1, NAB) changent le
calcul actif mais gardent un pool fixe ; VITAL (concept NAB d'un autre dossier) ré-adresse
des neurones routés sur les jetons les plus mal prédits. Ici, il n'y a ni routeur ni pool
supplémentaire : on réélague et on renaît **dans le pont dense**, à paramètres et MACs
constants.

## 2. Mécanisme exact

Soit le pont dense v7 :
`δ_t = g ⊙ W_out · GELU(W_in · LN(h_t) + b_in)`, avec `g ∈ R^48` (porte vectorielle),
`W_in ∈ R^{384×48}`, `W_out ∈ R^{48×384}`.

### 2.1 Utilité par neurone (trace éphémère, détachée)

Pour chaque neurone caché `j ∈ {1..384}`, sur le lot courant de `B·T` jetons :

```
a_j(t)   = GELU(w_in,j · LN(h) + b_in,j)          activation du neurone j
ρ_j(t)   = sqrt( mean_{b,t} a_j(t)^2 )             activation RMS
U_j(t+1) = 0,99 · U_j(t) + 0,01 · ||W_out[:,j]||₂ · ρ_j(t)     (init : première valeur)
```

`U_j` est une trace exponentielle non paramétrique de la contribution du neurone. Aucun
gradient ne passe par `U_j`.

### 2.2 Élagage et repousse alignée au gradient

Aux pas `s = 100, 200, 300` (pas de 400), on choisit les `k = 12` neurones de plus
faible `U_j` (3,1 % de 384) et on les remplace :

1. **Direction résiduelle** : après `loss.backward()`, on lit
   `g_h = ∂L/∂LN(h)` (moyenne sur les jetons du lot), et on pose
   `v = -g_h / ||g_h||₂ ∈ R^48`. `v` est la direction d'état qui réduit la perte.
2. **Nouvelle entrée** : pour chaque neurone élu `j`,
   `w_in,j ← (||W_in||_row_moy) · normalise(v + 0,15 · r_⊥)`, où `r_⊥` est un vecteur
   aléatoire orthogonal à `v` ; `b_in,j ← 0`. Les neurones renaissent alignés sur la
   direction du gradient résiduel, avec un petit bruit pour ne pas être identiques.
3. **Sortie silencieuse** : `W_out[:,j] ← 0`. Le neurone ne change pas la sortie à
   l'instant de la repousse ; dès le pas suivant, le gradient de la perte remplit sa
   colonne de sortie dans la direction qui réduit la perte, guidé par son activation
   alignée sur `v`.
4. **Mémoire d'optimiseur** : les moments Adam (`exp_avg`, `exp_avg_sq`) des rangées
   `W_in[j]`, `b_in[j]` et de la colonne `W_out[:,j]` sont remis à zéro. `U_j` est remis à
   la médiane courante pour ne pas être réélu au cycle suivant.
5. **Élagage** : la contribution des `k` anciens neurones (faible `U_j`) disparaît ; c'est
   le seul changement de sortie, borné par leur faible utilité.

Aucun autre module n'est touché (socle gelé, CTM, raffineur, branches, tête inchangés).

## 3. Pourquoi cela pourrait augmenter l'intelligence sans coût explosif

- **Réallocation de capacité** : la capacité perdue dans des neurones à faible utilité est
  rendue à des directions que la perte demande encore. C'est une forme de croissance
  dirigée par l'erreur, sans ajouter un seul paramètre ni un seul MAC à l'inférence.
- **Sécurité** : la repousse est silencieuse (colonne de sortie nulle), donc le modèle ne
  saute pas ; la porte `g` et les autres neurones restent intacts.
- **Coût quasi nul** : même largeur, mêmes tenseurs. La seule dépense est le calcul de
  `U_j` (384 multiplications par jeton, déjà sur des activations existantes) et une
  opération `O(k·d)` tous les 100 pas.
- **Différence avec les pistes écartées** : pas de routeur, pas de top-k (≠ MoE, ≠ NAB),
  pas de second passage (≠ SURSAUT), pas de poids rapides (≠ TTT), pas de règles du
  premier neurone, pas de tête supplémentaire. VITAL ré-adresse des neurones dans un pool
  routé NAB ; BOURGEON réélague et renaît dans le pont dense, sans routage.

## 4. Coût exact

| poste | contrôle | BOURGEON |
|---|---:|---:|
| paramètres pont | 37 440 | 37 440 |
| paramètres totaux | 642 978 | 642 978 |
| MACs pont / jeton | 36 864 | 36 864 |
| MACs totaux / jeton | 634 819,5 | 634 819,5 |
| ratio vs v7 par jeton | ×1,0000 | **×1,0000** |
| surcoût entraînement | 0 | ≈ +0,1 % (RMS + 3 repousses O(12·48)) |

## 5. Prédictions chiffrées avant mesure

Protocole : socle `base_s{seed}.pt` gelé, 400 pas, lots 2801..3200, batch 8, séquence 128,
lr 3e-3, AdamW wd 0,01, clip 1,0, lissage 0,05, graines 0–2 ; bancs `wiki_ext` (critère) et
`wiki_large`. Δ = BOURGEON − contrôle (bpc, négatif = mieux).

- **H1** : `Δ(wiki_ext) ≤ −0,002` (le bras bat le contrôle), au moins 2/3 graines
  gagnantes.
- **H2** : `Δ(wiki_large) ≤ −0,0015`, même signe que `wiki_ext` sur au moins 2/3 graines.
- **H3 (mécanisme)** : à la fin, les neurones renaissants ne sont pas massivement
  inutiles : leur utilité médiane reste ≥ 50 % de la médiane des neurones non touchés.
- **H0 honnête** : si les neurones élus étaient encore utiles, l'effet attendu est neutre
  ou négatif (`Δ ≥ 0`). Un `|Δ| < 0,001` signifie « mécanisme non démontré à ce budget »,
  pas « égalité prouvée ».

Ordre de grandeur attendu : petit (−0,002 à −0,008 bpc, soit < 0,25 % relatif), comme les
autres mécanismes de pont v7 (NAB : −0,006 bpc à n=6). Ce n'est pas un gain « considérable »
d'intelligence générale ; c'est un test falsifiable de réallocation à coût nul.

## 6. Risques

- **Élagage utile** : en 400 pas, peu de neurones sont morts ; élire les 12 plus faibles
  peut retirer des features naissantes utiles et ralentir l'apprentissage → Δ positif.
- **Bruit de repousse** : la direction `-g_h` est la moyenne du lot ; elle peut être
  dominée par quelques jetons faciles et ne pas représenter la fonction utile.
- **Churn** : 36 neurones touchés sur 384 (9,4 %) ; si `k` ou la fréquence sont trop grands,
  le pont oublie plus qu'il ne gagne. Un balayage `k ∈ {4, 8, 12}` et
  `rebirth_every ∈ {100, 200}` serait nécessaire avant toute conclusion.
- **3 graines** : puissance faible ; un écart de 0,002 bpc ne sera pas significatif à n=3
  (SE attendue ~0,001–0,002). Le verdict doit rester « signal » ou « non démontré ».
- **Un seul régime** : 400 pas sur socle gelé ; le comportement en phase conjointe
  (socle dégelé, 1400 pas) ou prolongée (4 000 pas) n'est pas mesuré ici.
