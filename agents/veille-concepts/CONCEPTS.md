# CONCEPTS — veille de mécanismes pour P.U.L.S.E. v7 (sans exploser le calcul)

Branche `freebuff/veille-concepts`, dossier `agents/veille-concepts/`.
Machine DESKTOP-K9A2S55, 24 décembre 2026. **Aucun entraînement lancé** ; aucun
processus d'un autre agent touché. Les chiffres de coût sont des calculs sur le
code réel du dépôt ; les prédictions sont des hypothèses écrites **avant mesure**.

Convention de preuve utilisée dans tout le dossier :

- **sourcé** : publié dans un papier ou un dépôt, lien dans `SOURCES.md` ;
- **hypothèse** : prédiction ou extrapolation, non mesurée ici ;
- **mesuré ici** : chiffre déjà produit par un rapport du dépôt (branche et
  dossier cités) ;
- **vérifié dans le code** : lu dans les sources réelles de la branche citée.

---

## 0. État réel du dépôt vérifié dans le code (avant toute idée)

Lu dans `freebuff/couche-experimentale` (d3a46a1) et `freebuff/confirmation-v7`
(a621754), qui embarquent le vendored `socle_e1/pulse/` et `v7_model.py` /
`v7_arms.py`.

### 0.1 Paramètres du socle (605 538 p)

| module | params | remarque |
|---|---:|---|
| `emb` (`Embedding(1024, 48)`) | 49 152 | **non lié** à la tête de sortie |
| `memory` (DeltaNet 2 têtes + n-gram) | 18 772 | 2 têtes de 24 dim |
| `ctm` (dont `readout` 48→1024) | 57 569 | le readout porte **50 176 p** = `head` |
| `refine` (ResidualRefiner) | 10 226 | pas d'attention softmax |
| `adapter` (`ResidualAdapter` 48→4842→48) | **469 722** | 77,6 % des params du socle |
| `norm` + `aux_scale` | 97 | |
| **total socle** | **605 538** | |

Le pont v7 `DenseBridgeMLP` (48→384→48 GELU + porte vectorielle statique 48,
init 0,1) ajoute **37 440 p** et **36 864 MACs/jeton**. Total v7 :
**642 978 p**, **634 819,5 MACs/jeton** (597 955,5 socle + 36 864 pont).

L'adaptateur 48→4842→48 du socle coûte 464 832 MACs/jeton, soit **77,7 %** du
calcul du socle et **73,2 %** du calcul total v7. C'est le poste dominant ; tout
ajout de 6–10 k params/MACs reste sous +2 % du total.

### 0.2 Réponses aux deux questions posées

1. **La tête de sortie partage-t-elle `W_embed` ? NON.**
   `make_cfg` fixe `tie_output=True` (`agents/confirmation-v7/src/common.py`
   l. 98). Dans `PULSE.__init__`, `tie_output=True` fait
   `ctm.readout.weight = head.weight` et `ctm.readout.bias = head.bias`. La tête
   `head` (48→1024, 50 176 p) partage donc ses poids avec le **readout du CTM**,
   pas avec `emb` (49 152 p), qui reste une matrice distincte. Conséquence :
   lier `emb` et `head` demanderait de défaire le partage CTM, ou de lier les
   trois (voir concept C7).

2. **L'adaptateur étroit écarté était-il un delta résiduel à porte ? NON.**
   L'ancien « dense étroit » (`freebuff/veille-couches-plasticite`, phase 4,
   commit `fbdf110`) est `ResidualAdapter(d_model=48, hidden=134)` :
   `out(GELU(inp(x)))`, sortie initialisée à zéro, **sans porte**, encore moins
   une porte dépendante de l'entrée. Il perd **+0,2547 bpc** test externe
   (0/3 graines) contre la référence 48→4842→48. Le pont v7 `DenseBridgeMLP`
   est aussi résiduel (`h + gate * out(GELU(inp(norm(h))))`) mais sa porte est un
   **vecteur statique de 48 scalaires appris** (init 0,1), identique pour tous
   les jetons. `PORTE-DELTA` (`y = x + g(x)·Δ(x)`, `g` dépendant de `x`) n'est
   donc ni l'un ni l'autre. En revanche l'idée de porte résiduelle a déjà été
   effleurée dans le dépôt : `dynamic_gate` mesuré neutre sur l'ancien banc
   (qui fuitait dans `val.txt`, `freebuff/sprint-ponts`) et `scalargate`
   (porte scalaire **statique**) implémenté mais **non mesuré**
   (`ajustements-noyau`).

### 0.3 Déjà mesuré ici (à ne pas reproposer comme neuf)

- `ls005` (lissage 0,05) : **retenu et par défaut v7** ; 10/10 graines,
  −0,0084 / −0,0067 bpc sur `wiki_ext` / `wiki_large` (socle gelé, 400 pas).
  Confirmé sur protocole complet v7 : −0,071 / −0,058 bpc (6 graines).
- Pont dense 384 : retenu (−0,0108 bpc élargi, 10/10) ; largeur 512 partielle.
- `ema099` (EMA des poids du pont, β=0,99, 400 pas, lr constant) :
  **écarté**, dégrade **+0,0042 / +0,0031 bpc**, 0/6 graines.
- `cosine` (lr): écarté, +0,0050 / +0,0042.
- `rmsnorm` neutre/défavorable ; `nobias` et `tie` (pont entrée/sortie)
  dégradent ; `relu2` prometteur mais non retenu à la confirmation v7 (p=0,10) ;
  `swiglu256` partiel (p=0,05, +128 p) ; `all3` ≈ `ls005`.
- NAB : gain −0,0069 bpc `wiki_large` (p=0,035, 5/6), −0,0058 sur `wiki_ext`
  (p=0,10) ; coût ×2 du pont, ×1,058 du total.
- AXONE : ancre fixe alpha=0,1 garde 89–92 % de l'effet.
- ANTI favorable non significatif (3 graines), BOURGEON neutre, CONSOLIDE
  négligeable (<0,001 % relatif).
- Écartés : JEPA/SG-JEPA, TTT/fast weights, Titans, tête spécialiste, refineur
  de profondeur, PKM, MoE top-1 sur le pont, adaptateur étroit, réseau de
  voisins, règles du premier neurone, têtes plus profondes, portes de confiance
  au softmax, distillation born-again, attention causale ajoutée (nulle),
  SDM/PKM jouet, boucle du mixer, adaptateur dense étroit, MoE6.
- GatedV est **en cours de test dans un autre chantier** (`gatedv-wt`, dossier
  `agents/gatedv/` non commité au 24/12) : ce dossier ne le mesure pas et ne
  touche pas à ce worktree.

### 0.4 Où se trouvent les « valeurs V » dans P.U.L.S.E.

Le socle n'a **aucune attention softmax** : `refiner="residual"`, et le pont
d'attention causale testé dans `veille-couches-raisonnement` était nul. Les
seules valeurs agrégées sont :

- `DeltaNetMemory.v_proj(x)` : `v` de forme `(B, L, 2, 24)`, écrit dans l'état
  `S` par la règle delta puis relu par `q` ;
- les sorties des branches résiduelles / du CTM (pas des « V » d'attention).

Donc « GatedV » dans ce dépôt signifie concrètement **SiLU sur `v_proj(x)` dans
DeltaNet** (avant écriture/lecture), ou une porte apprise sur ce même `v`.

---

## 1. Synthèse des candidats

| # | concept | rôle | params ajoutés | MACs/jeton ajoutés | % du total v7 | source | statut vs premier rapport |
|---|---|---|---:|---:|---:|---|---|
| C1 | **GatedV** (`SiLU(V)` sur DeltaNet) | architecture | 0 | ~192 ops | +0,03 % | GatedV 2026 ; Qiu 2025 | retenu du 1er rapport, précisé |
| C1b | **Value-state gate** (`σ(v·w_h)`) | architecture | 48 | 48 | +0,008 % | Bu 2025 | nouveau (variante C1) |
| C1c | **G1/G2 gated attention** | architecture | 192 à 2 352 | 48 à 2 304 | ≤ +0,36 % | Qiu 2025 | nouveau, inapplicable sans attention |
| C2 | **LAWA** (moyenne de poids) | apprentissage | 0 | 0 inférence | 0 % | Kaddour 2022 ; Sanyal 2023/24 | retour d'une piste écartée (`ema099`) |
| C3 | **PORTE-DELTA** (`x + g(x)Δ(x)`) | couche exp. | 6 752 à 11 808 | 6 536 à 11 520 | +1,0 à +1,8 % | ReZero ; Gated Res. ; Review Res. | retenu du 1er rapport, chiffré |
| C4 | **ReZero** (α scalaire init 0) | architecture | 1 / bloc | 1 | ~0 % | Bachlechner 2021 | nouveau |
| C5 | **z-loss / softcap** | apprentissage | 0 | ~2 048 (softcap) | +0,32 % | PaLM ; Gemma 2 | softcap déjà codé non mesuré |
| C6 | **PDR** (prédiction du token passé) | apprentissage | 0 si tête liée | +1 CE | ~0 % | ACL 2019 | nouveau |
| C7 | **Lier emb = head** | architecture | −49 152 (ou 0) | 0 | 0 % | Press & Wolf 2017 ; Inan 2017 | nouveau, risque élevé |
| C8 | **Muon** (optimiseur) | apprentissage | 0 | NS sur matrices | CPU +56–70 % | Jordan 2024 ; 2509.24406 | nouveau, coût temps élevé |
| C9 | `dropout10`, `init025` | apprentissage | 0 | 0 | 0 % | déjà codés | déjà en file dans le dépôt |

---

## 2. C1 — GatedV : auto-porte `SiLU(V)` sur les valeurs

**Problème visé.** Les valeurs écrites dans la mémoire DeltaNet sont linéaires
et non bornées ; elles portent à la fois le signal utile et le bruit. Une
non-linéarité douce sur `V` avant agrégation donne une porte par canal, sans
paramètre, et stabilise l'écriture.

**Mécanisme exact (sourcé).**
`Ṽ = SiLU(V) = V ⊙ σ(V)` appliqué à la projection de valeurs avant agrégation
(GatedV, arXiv:2611.02145 : 2,33 M params, PPL 59,1→57,9, −2,0 %, 5/5 graines ;
26,16 M : −2,4 %, 3/3 ; surcoût ~0,7 % de latence). Dans P.U.L.S.E. :

```
# DeltaNetMemory.forward, avant la boucle sur t
v = self.v_proj(x).view(b, length, heads, dh)
v = F.silu(v)                      # C1 : seule ligne ajoutée
# le reste (v_pred, delta, state, readout) est inchangé
```

**Pourquoi ça aiderait sans coût explosif.** 0 paramètre ; 48 canaux × ~4 ops
par position ≈ 192 ops/jeton, soit **<0,03 %** des 634 819,5 MACs/jeton. Rien
à ajouter au pont ni au socle entraîné (compatible avec les checkpoints
`base_s*.pt` existants, on peut réentraîner le pont seul sur un socle encodé
avec GatedV, ou dégeler le socle).

**Coût.** 0 p ; ~192 ops/jeton (forward), backward ≈ ×2. Sur total v7 :
×1,0003.

**Prédiction chiffrée (hypothèse, écrite avant mesure).** Le premier rapport
annonçait **−0,010 bpc sur `wiki_large`**. À 0,6 M sur Wikipedia, je révise à
**−0,004 à −0,010 bpc `wiki_large`** et **−0,003 à −0,008 `wiki_ext`**, avec un
seuil de décision **Δ ≤ −0,002 bpc et ≥ 5/6 graines**. Signe incertain : à
l'échelle 0,6 M la DeltaNet n'est pas une attention et `v` est normalisé par
la règle delta.

**Risques.**
- `Σ` de SiLU ≠ identité : au pas 0, la sortie change ; il faut réentraîner au
  moins le pont (pas de gain gratuit sur un modèle gelé).
- SiLU n'est pas borné vers le haut : pas de protection contre les grands `v`.
- Peut interagir avec `beta` (le pas d'écriture) et `alpha` (l'oubli), déjà
  sigmoïdes.
- Le papier GatedV est un préprint récent (nov. 2026), non répliqué
  indépendamment.

**Nouveauté / retour.** Nouveau dans le dépôt ; vérifié par recherche dans le
code : aucun `SiLU` sur `v_proj` dans les branches lues. Retour indirect : une
porte sur V sans paramètre est la version gratuite de C1b/C1c, et
l'attention causale ajoutée au pont a été mesurée nulle — GatedV modifie le
socle existant, pas un pont ajouté.

**Variantes d'amélioration (ordre de mesure).**

1. **V1** : `v = SiLU(v)` (ci-dessus), 0 p. À mesurer en premier.
2. **V2** : porte sigmoïde scalaire par tête apprise,
   `v = σ(v · w_h + b_h) · v`, `w_h, b_h ∈ R` par tête (Bu et al.,
   arXiv:2510.09017) : 4 p (2 têtes × (1+1)) ou 2 p sans biais, 2 MACs/jeton ;
   ou par canal `w ∈ R^48` (48 p, 48 MACs). Utile si SiLU seul sature mal.
3. **V3** : `v = SiLU(v)` **et** `q = SiLU(q)` (symétrie) — à ne tester que si
   V1 gagne ; risque de casser la normalisation `F.normalize(q)`.
4. **V4** : `v = v ⊙ tanh(v)` (comparaison donnée par GatedV : moins bon chez
   l'auteur, à garder comme contrôle si V1 est positif).
5. **G1/G2 (C1c)** : uniquement si une attention est réintroduite un jour.
   Avec l'architecture actuelle (sans attention softmax) ces variantes n'ont
   pas de support ; elles sont listées pour mémoire (coût : G1 headwise 2
   scalaires/tête = 4 p, G2 élément par élément `W_g ∈ R^{48×48}` = 2 352 p).

---

## 3. C2 — LAWA : moyenne des derniers checkpoints

**Problème visé.** Le modèle final d'un run à lr constant et court (400 pas
sur le pont, ou 1 400 pas en v7 complet) est un point bruité sur une
 trajectoire encore descendante. Moyenner les poids de plusieurs checkpoints
réduit la variance sans toucher au coût d'inférence.

**Mécanisme exact (sourcé).** LAWA (Kaddour, arXiv:2209.14981) : file FIFO de
`k` derniers checkpoints espacés de `ν` pas ;
`θ_LAWA = (1/k) Σ_{i=1..k} θ_{T-(k-i)ν}`. Recette LLM (Sanyal et al.,
arXiv:2306.03241 ; COLM 2024) : fenêtre glissante de checkpoints espacés de ν,
moyenne uniforme, démarrée à 10–15 % du run, avec un lr élevé. GPT2-small
(125 M) : 2,963 → 2,917 val loss (LAWA), mieux qu'EMA 2,949 et SWA 2,952.
Ajroldi et al. (ICML 2025, arXiv:2502.06761) : l'avg accélère ~30 % du temps
pour une cible donnée, et une EMA bien réglée égale LAWA avec moins de
mémoire ; le gain final est faible quand le lr décroît déjà. Note : Kaddour
utilise `k=6` par défaut et observe une dégradation vers `k>16`.

**Pourquoi ça aiderait sans coût explosif.** 0 paramètre, **0 MAC ajouté en
inférence** (on évalue un seul jeu de poids moyenné) ; pendant
l'entraînement, il suffit d'un buffer de moyenne (37 440 flottants pour le
pont) ou d'écrire des checkpoints ; aucun gradient supplémentaire.

**Coût.** 0 p, 0 MAC/jeton. Stockage : 37 440 floats (~150 Ko) par checkpoint
pont ; pour le socle+bridge, 642 978 floats (~2,6 Mo) par checkpoint.

**Prédiction chiffrée (hypothèse, écrite avant mesure).** Le premier rapport
annonce **−0,008 bpc**. **Je révise** : `ema099` (β=0,99, fenêtre effective
~100 pas) a déjà été mesuré ici et **dégrade** +0,0042 / +0,0031 bpc (6/6
graines) sur 400 pas de pont, parce que la trajectoire descend encore ;
`cosine` dégrade aussi. LAWA à fenêtre courte (40–100 pas) est un compromis
entre gain de variance et retard. Prédiction : **−0,004 à +0,002 bpc** à
400 pas ; gain possible **−0,003 à −0,008** seulement en fin de phase gelée
(800 pas, où la pente ralentit) ou avec un lr plus élevé. Seuil de rétention :
**Δ ≤ −0,003 bpc et ≥ 5/6 graines** sur `wiki_ext`.

**Risques.**
- Délai de moyenne : si la perte descend, moyenner retarde (démontré par
  `ema099` ici).
- Les gains publiés viennent de runs longs avec lr élevé / décroissance ou
  annealing ; ici lr constant, petits modèles.
- Moyenner des checkpoints de **graines différentes** (model soup) est
  dangereux : l'ordre des neurones diffère, le soup uniforme s'effondre sur
  des LM (Wortsman 2022, BERT-large CoLA 63,1→1,90). À ne faire que sur une
  même trajectoire.
- Pas de BatchNorm dans PULSE (LayerNorm seulement) : aucune statistique à
  recalculer, ce qui simplifie la recette.

**Nouveauté / retour.** **Retour d'une piste écartée** : `ema099` est
l'ancêtre direct de LAWA dans ce dépôt (moyenne exponentielle des poids du
pont, 400 pas, écartée). LAWA change la recette (moyenne uniforme des k
derniers checkpoints, fenêtre plus courte, potentiellement lr plus élevé), pas
le principe. Le premier rapport, fait sans le dépôt, ne connaissait pas
`ema099` ; ce dossier corrige l'optimisme.

**Recette exacte pour mesure sans réentraîner** (détaillée dans `SELECTION.md`) :
checkpoints de la phase gelée (800 pas) ou du protocole réduit (200+200),
espacement ν ∈ {10, 25, 50}, k ∈ {4, 5, 8}, moyenne arithmétique des
`state_dict` flottants du pont uniquement (le socle est identique pendant la
phase gelée), évaluation directe `evaluate_phrases_batched` (batch 16, `eval()`,
`torch.no_grad()`). Aucun gradient, aucun pas d'entraînement en plus.

---

## 4. C3 — PORTE-DELTA : delta résiduel à porte dépendante de l'entrée

**Problème visé.** Le pont v7 a une porte **statique** `g ∈ R^48` (même pour
chaque jeton) : il ne peut pas moduler la correction selon le contexte (un
jeton facile vs un jeton rare / une ponctuation vs un mot). Une porte
`g(x)` scalaire ou vectorielle permet d'ouvrir ou fermer la correction par
position.

**Mécanisme exact.** Pour un état caché `x ∈ R^48` :

```
Δ(x) = W_out · GELU(W_in · LN(x))          (MLP 48→h→48, biais)
g(x) = w_out · tanh(W_g · LN(x) + b_g)     (scalaire, W_g: 48×r, w_out: r, init 0)
y    = x + g(x) · Δ(x)
```

Avec `w_out = 0` à l'initialisation, `g(x) = 0` **exactement** pour toute
entrée : la sortie est identique au bit près à `x` au départ (porte à zéro),
et la porte devient dépendante de l'entrée dès le premier pas de gradient.
On peut aussi utiliser une porte vectorielle `g(x) ∈ R^48` (coût 2 352 p).

**Pourquoi ça aiderait sans coût explosif.** Le MLP `Δ` est étroit (h=64 ou
96) et la porte est un petit goulot `r=8` ; l'ensemble reste à ~1–2 % des
MACs totaux v7, très loin du facteur 2–4 autorisé. Le mécanisme est compatible
avec le contrat `x → delta` de la couche expérimentale (`couche.py`) : la porte
zéro garantit l'identité au départ, comme pour NAB.

**Coût (conventions v7 : MACs linéaires forward, hors biais/norm/activations).**

| variante | Δ | porte | params | MACs/jeton | % total v7 |
|---|---|---|---:|---:|---:|
| P0 (contrôle) | — | scalaire statique | 1 | 0 | 0 % |
| **P1** | 48→64→48 | scalaire `r=8` | **6 752** | **6 536** | **+1,03 %** |
| P2 | 48→96→48 | scalaire `r=8` | 9 856 | 9 608 | +1,51 % |
| P3 | 48→96→48 | vectorielle 48 | 11 808 | 11 520 | +1,81 % |
| P4 (contrôle) | 48→64→48 | statique `g ∈ R^48` | 6 448 | 6 144 | +0,97 % |

Détail P1 : norm 96 ; `W_in` 48×64+64 = 3 136 ; `W_out` 64×48+48 = 3 120 ;
porte `W_g` 48×8+8 = 392 ; `w_out` 8 = 400 ; total 96+3 136+3 120+400 = 6 752.
MACs : 3 072 + 3 072 + 384 + 8 = 6 536. (Le premier rapport annonçait
4 609 p / −0,005 bpc : notre configuration est explicite et vérifiable, et
son coût diffère selon la taille de Δ et de la porte.)

**Prédiction chiffrée (hypothèse, écrite avant mesure).** Premier rapport :
**−0,005 bpc**. Je retiens **−0,002 à −0,005 bpc `wiki_large`** en protocole
400 pas (socle gelé) ; **−0,003 à −0,008** en protocole complet 600+800. Seuil
**Δ ≤ −0,002 bpc et ≥ 5/6 graines**. La littérature tempère : Review Residuals
(arXiv:2606.31859) ne trouve **aucun gain de porte résiduelle à 60 M**
(1,6805 vs 1,6891 nats, plain légèrement meilleur), gain seulement à partir de
590 M. Notre modèle est 100× plus petit ; le gain attendu est donc surtout un
signal, pas une certitude.

**Risques.**
- Porte morte : `g(x)` peut rester proche de 0 et ne jamais s'ouvrir (comme la
  porte `unknown` du dépôt restée à 0). Surveiller `mean |g|` et
  `max |g|` ; prévoir un warmup ou une variante `g = σ(...)` centrée.
- Double porte avec le pont v7 (`DenseBridgeMLP` a déjà une porte statique
  0,1) : risque de redondance ; le contrôle P4 (même Δ, porte statique) isole
  l'effet « dépendant de x » de l'effet « MLP étroit ajouté ».
- `g(x)` dépend de chaque position : aucune fuite de causalité (opération
  point par point), mais vérifier qu'aucun pooling ne mélange les positions.
- L'idée de porte résiduelle est un classique ; la vraie question est de
  savoir si elle paie à 0,6 M. Retour partiel : `dynamic_gate` (ancien banc
  qui fuitait) était neutre ; `scalargate` (statique) n'est pas mesuré.

**Nouveauté / retour.** Nouveau dans le code v7 (aucune porte dépendante de
`x` dans `DenseBridgeMLP`, `ResidualAdapter` ni les portes de branches CTM) ;
mais **retour/concept classique** (ReZero, Highway, Gated Residual Network) et
**proche d'une piste écartée** (adaptateur étroit, qui n'avait pourtant pas de
porte). À présenter comme test falsifiable, pas comme découverte.

**Variantes à mesurer (ordre).** P4 contrôle → P1 (scalaire `r=8`, h=64) →
P2 (h=96) → P3 (vectorielle) ; puis balayage `r ∈ {4, 8, 16}` et init de
`w_out` à 0,05 si la porte reste morte ; enfin porte sigmoïde `σ` au lieu de
`tanh` pour comparer.

---

## 5. Au-delà du premier rapport : autres concepts examinés

### C4 — ReZero (`x + α·F(x)`, α scalaire init 0)

- **Problème** : accélérer la convergence et stabiliser la profondeur sans
  porte riche. **Mécanisme (sourcé)** : `x_{i+1} = x_i + α_i F(x_i)`, un
  scalaire `α_i` par bloc, initialisé à 0 (Bachlechner et al.,
  arXiv:2003.04887 ; convergence 56 % plus rapide sur Transformer 12 couches
  enwiki8).
- **Dans PULSE** : 1 paramètre par bloc résiduel (pont, branche, CTM),
  1 multiplication/jeton ; quasi gratuit. **Prédiction** : neutre à −0,002 bpc
  (accélération de convergence surtout utile aux runs longs). **Risque** :
  α=0 gèle le gradient au pas 0 sauf si `F` a un biais/une norme ; à tester
  avec `α` initialisé à 0 mais gradient non nul (le terme `α·F(x)` a bien un
  gradient sur α à l'init, car `∂/∂α = F(x)`). **Nouveauté** : nouveau ici ;
  cousin de `scalargate` (statique, non mesuré) et de PORTE-DELTA (`g(x)` au
  lieu de α fixe).

### C5 — z-loss et logit softcap

- **Problème** : sursaut de logits et sur-confiance (calibration hors
  domaine). **Mécanisme (sourcé)** : z-loss `L_z = λ·log²(Σ exp(logits))`,
  λ=1e-4 (PaLM, arXiv:2204.02311) ; softcap Gemma 2 :
  `logits ← c·tanh(logits/c)` (arXiv:2408.00118).
- **Coût** : z-loss 0 p, quelques ops par jeton ; softcap 0 p, ~2 048 ops
  (+0,32 % MACs, déjà chiffré dans `ajustements-noyau/pistes/softcap`).
- **Prédiction** : |Δ| < 0,001 bpc ; surtout un gain de stabilité/calibration.
- **Statut** : **softcap est déjà implémenté mais NON MESURÉ** dans
  `ajustements-noyau` (bras `softcap`, cap=10) ; z-loss n'existe pas dans le
  dépôt. Ce n'est donc pas neuf, juste une case à cocher si un run long devient
  instable.

### C6 — PDR (Past Decode Regularization)

- **Problème** : régulariser un LM sans paramètre supplémentaire en forçant
  l'état à prédire aussi le jeton **précédent**. **Mécanisme (sourcé)** :
  ajouter une perte croisée sur `y_{t-1}` à partir de l'état de `t` (ACL 2019,
  P19-1142 : −1,8 PPL PTB, −2,3 PPL WikiText-2 sur AWD-LSTM).
- **Dans PULSE** : réutiliser la tête liée `head` sur `norm(h_t)` pour prédire
  `x_t` (jeton d'entrée) ; 0 paramètre ajouté, +1 CE par position.
- **Prédiction** : −0,001 à −0,004 bpc (hypothèse). **Risque** : PDR a été
  montré sur des RNN ; sur un LM causal à 0,6 M, le signal inverse peut nuire
  ou ne rien faire ; coût entraînement +~15 %. **Nouveauté** : absent du dépôt
  et du premier rapport ; **non retenu** cette fois (LAWA est plus sûr car
  strictement gratuit en inférence).

### C7 — Lier `emb` et la tête de sortie

- **Constat vérifié dans le code** : actuellement `head` partage ses poids
  avec `ctm.readout` (`tie_output=True`), pas avec `emb`. Trois options :
  (a) lier les trois (`emb = head = ctm.readout`) → **−49 152 p** (7,6 %),
  0 MAC ; (b) détacher le CTM et lier `emb = head` → 0 p net ; (c) ne rien
  faire.
- **Source** : Press & Wolf 2017 (arXiv:1608.05859), Inan et al. 2017
  (arXiv:1611.01462) : le partage entrée/sortie aide les petits LM. Mais
  `ajustements-noyau` a mesuré ici que lier entrée/sortie du pont **dégrade**
  significativement (+0,0135 / +0,0117 bpc, 0/6) ; et le readout CTM partagé
  est un choix explicite du socle.
- **Prédiction** : (a) risque de dégradation +0,005 à +0,02 bpc ; (b) neutre
  à ±0,003. **Non retenu** ; à tester seulement si on cherche à réduire les
  paramètres pour un déploiement silicium.

### C8 — Muon (optimiseur orthogonalisé)

- **Mécanisme (sourcé)** : momentum SGD + orthogonalisation Newton–Schulz des
  mises à jour 2D (Jordan 2024, blog ; arXiv:2509.24406 : 48–52 % des FLOPs
  d'AdamW à 30–200 M ; record nanoGPT).
- **Coût** : 0 p, +1 buffer de momentum par matrice ; sur CPU, Newton–Schulz
  sur les matrices du pont (48×384) et du socle (48×4842) peut coûter 56–70 %
  du temps par pas (OptML 2026, paper57). **Prédiction** : gain de données
  possible mais **plus lent en temps mural** sur CPU ; non retenu faute de
  budget temps, à prototyper seulement si le temps par pas n'est pas le goulot.

### C9 — `dropout10` et `init025`

- Déjà codés et **non mesurés** dans `ajustements-apprentissage` (dropout 0,10
  sur l'activation cachée du pont ; init 0,25 au lieu de 0,5 pour la sortie du
  pont). 0 p, 0 MAC. **Prédiction** : ±0,002 bpc. Ce ne sont pas des concepts
  nouveaux ; ils sont en file d'attente dans le dépôt.

### C10 — Autres pistes écartées d'avance (pour mémoire)

- **Gated Attention G1/G2** (Qiu et al., arXiv:2505.06708) : utile sur LLM
  1,7 B–15 B (PPL 6,026→5,820 pour G2 ; 5,761 pour G1) mais suppose une
  attention softmax ; le pont d'attention causale ajouté au socle a été mesuré
  **nul** ici (`veille-couches-raisonnement`). À ne rouvrir que si l'attention
  revient.
- **Gated DeltaNet / Mamba / RWKV** : déjà dans le socle (DeltaNet) ou hors
  échelle (cf. premier rapport).
- **Grokfast** (arXiv:2405.20233) : ne sert que si grokking ; non observé.
- **Schedule-Free** (arXiv:2405.15682) : adapté aux horizons longs, AdamW
  compétitif aux budgets courts (arXiv:2509.01440) ; `cosine` a déjà échoué ici.
- **Hyper-connexions, muP, MTP** : coût ou complexité hors budget 0,6 M.

---

## 6. Ce que ce dossier ne mesure pas

- Aucun chiffre de bpc nouveau : GatedV, LAWA et PORTE-DELTA sont des
  **prédictions** ; GatedV est en cours de test ailleurs (`gatedv-wt`).
- Les coûts sont des comptages sur le code (params, MACs linéaires) ; le temps
  mural réel n'est pas mesuré (machine partagée).
- Les gains publiés viennent de modèles plus grands (2,33 M à 15 B) ; aucune
  étude ne mesure ces mécanismes à 0,6 M / d_model 48 / contexte 128 / CPU.
