# SG-JEPA pour les mots — conception de la couche et banc « logique des mots »

Branche `freebuff/sg-jepa-conception`, dossier `agents/sg-jepa-conception/`.
Conception + recherche seulement : aucun entraînement lourd, aucun poids, aucun corpus brut,
aucun `__pycache__`. Le run long « palier 2 par 2 » (`work10/agents/etape10-palier2/work/run_palier2`)
n'a été ni touché, ni arrêté, ni modifié.

Tous les chiffres de ce document viennent soit d'un JSON commité dans ce dépôt (source citée),
soit d'une commande exécutée dans ce dossier (`src/build_bench.py`, `src/chiffrage.py`, sorties
dans `mesures/`). Les estimations sont marquées « estimé » et dérivées explicitement.

---

## 0. Résumé de la conception

- **Idée** : ajouter au socle P.U.L.S.E. (BPE 1024, dim 48, 12 couches, 605 538 p) une couche
  SG-JEPA entraînée **conjointement** avec lui. La couche lit les états cachés du socle,
  encode un mot (ou groupe de mots) en latent `z ∈ R^256`, prédit récursivement l'évolution
  des latents sous une **action** (transformation logique : genre, nombre, négation, temps,
  ordre, catégorie…) conditionnée par une **gravité** (type de relation, famille de mots,
  registre, schéma de phrase), avec une perte multi-pas pondérée vers les pas proches et
  SIGReg. Elle réinjecte sa représentation dans le socle par un pont dont la **porte est
  initialisée à zéro** (le socle reste intact au pas 0).
- **Semigroup** : on ajoute ce que le papier SG-JEPA ne fait pas explicitement : deux
  transformations successives doivent composer (`T2∘T1`), l'inverse doit revenir (`T∘T^{-1} = id`),
  et l'ordre compte quand les transformations ne commutent pas. C'est une perte auxiliaire
  `L_comp` en plus de la perte de rollout.
- **Banc** : `assets/banc_logique_mots.csv` — 524 lignes (461 phrases + 63 mots isolés),
  8 778 jetons BPE, 6 tâches, 10 gravités, tous les mots validés dans le dictionnaire du socle,
  **zéro 8-gramme de tokens commun avec `train.txt` et avec `val_sub256`**
  (sha256 CSV `61e0f5e7eb67bc958043e0ccf561f0a37a92318cb761ef005d32a1e48547581a`).
- **Chiffrage** : couche GRU = 534 720 p (socle + couche = 1 140 258 p ; 411 392 p en SSM,
  599 744 p en Transformer). RAM attendue ≈ 1,0–1,3 Gio (pic), très loin de la garde 5,80 Gio.
  Temps de référence mesuré : socle direct 0,893 s/pas (2 800 pas, 1 thread), accéléré
  0,538 s/pas (médiane ABBA 40 pas). Coût de la couche : hypothèse +15 à +30 % par pas,
  **à mesurer sur 50 pas avant tout run long**. Cœur 3 bras × 3 graines ≈ 1,9 h machine
  (1 thread, séquentiel) ; avec ablations et variante ≈ 3,9 h.
- **Verdict possible** : honnête, y compris négatif. La piste JEPA latérale sur le LM a déjà
  été rejetée sur `freebuff/module-jepa` (`+0,1010 bpc` contre témoin, 2 graines, 4 000 pas) ;
  ce prototype diffère (tâches déterministes, conditionnement action/gravité, SIGReg,
  porte à zéro) et doit donc être jugé sur le même banc propre, pas sur une intuition.

---

## 1. Recherche web vérifiée (17 décembre 2026)

### 1.1 SG-JEPA — papier exact, code, résultats

- **Papier** : Andy Zeyi Liu (Yale), Haoran Sun (Yale, co-premier), Lucas Baker (Jump Trading),
  Randall Balestriero (Brown), John Sous (Yale, correspondant), *Semigroup-JEPA: Latent
  Dynamics Consistency for Zero-Shot Physics Generalization*, **arXiv:2609.10464v1**, 9 septembre
  2026 — https://arxiv.org/abs/2609.10464 (HTML : https://arxiv.org/html/2609.10464).
- **Page projet** : https://sg-jepa.github.io/ . **Code** : https://github.com/sg-jepa/sg-jepa
  (MIT, 1 commit, Python 3.10–3.12, PyTorch 2.11 + CUDA 12.8, B200 ; entraînement et MuJoCo
  exigent un GPU CUDA). **Poids** : https://huggingface.co/datasets/sg-jepa/sg-jepa
  (8 safetensors d'inférence, commit épinglé `a0345d01…`).
- **Base** : LeWorldModel (LeWM, arXiv:2603.19312 ; code https://github.com/lucas-maes/le-wm) et
  LeJEPA (arXiv:2511.08544) pour SIGReg.

### 1.2 Vérification point par point de la description de Timothée

| Point décrit | Statut | Preuve dans le papier / code |
|---|---|---|
| Encodeur ViT-Tiny, 12 couches, 3 têtes, largeur 192 → latent 256-D | **confirmé** | §2.1 : ViT-Tiny (12 couches, 3 têtes, largeur 192), jeton [CLS] final `h_t ∈ R^192` projeté en `z_t ∈ R^256` par un projecteur à une couche cachée ; encodeur initialisé aléatoirement, entraîné conjointement. Appendix E.2 utilise aussi ViT-Small (D=384). |
| Encodeur d'actions + paramètre de condition (« gravité ») injectés | **confirmé** | §2.1 : `c_t = q_ψ(u_t, g)`, `q_ψ` = convolution temporelle + MLP SiLU → `c_t ∈ R^256` ; `g` z-scoré avec les statistiques du train ; en chute libre (`u` absent), un scalaire `g` est quand même entré dans le conditionnement d'action. Le paramètre physique entre **par l'action**, pas par une porte séparée. |
| Prédicteur temporel : GRU en référence, SSM ou Transformer | **confirmé** | §2.1 : trois choix. GRU = 3 couches résiduelles, largeur 512, MLP largeur 2048, dropout 0,1, 14,57 M p, concaténation de l'action à chaque couche. SSM = même profondeur/largeur/schéma de concaténation, blocs Mamba/S6 sélectifs. Transformer = 6 couches, 16 têtes, largeur 256, MLP 2048, AdaLN, 14,98 M p (Original LeWM). |
| Fenêtre de 20 latents | **confirmé, avec nuance** | H=20, K=5, γ=0,95 sont les réglages principaux (2D et 3D) ; ablation H ∈ {5,10,20,30} × profondeur {2,3,4} (H=40 OOM sur un B200) : H=20 meilleur compromis ; Appendix D.6 (OGBench-Cube, DMC Reacher) utilise H=10/K=5. En test 2D : 64 images par épisode, H=20, rollout 44 pas. |
| Prédiction récursive multi-pas | **confirmé** | Entraînement : K=5 pas, chaque latent prédit est réinséré dans la fenêtre d'historique, qui glisse avec les actions ; les latents cibles viennent du même encodeur entraînable **sans stop-gradient** (SIGReg suffit contre l'effondrement). |
| Perte multi-pas pondérée plus fort sur les pas proches | **confirmé** | « discounted K-step autoregressive rollout loss » ; γ=0,95 retenu par balayage {0,90, 0,95, 0,98, 1,00, 1,05} (Appendix D.3, meilleur NMSE et vitesse à 44 pas). Les poids géométriques sont donc 1 ; 0,95 ; 0,9025 ; 0,857 ; 0,814 pour K=5. |
| SIGReg (anti-effondrement) | **confirmé** | §2.1 et Appendix C.1 : SIGReg sur les latents encodés seulement, 1024 projections aléatoires, 17 nœuds ; coefficient λ_sig choisi par famille de tâches : 0,72 (plan 2D), 0,18 (Approach Ball, Arm Catcher Ball), 0,72 (Arm Paddle Ball), 0,09 (Franka) ; balayage {0,09, 0,18, 0,36, 0,72, 1,44}. Origine : LeJEPA (Balestriero & LeCun, arXiv:2511.08544, 11 nov. 2025), test d'Epps–Pulley sur projections 1D, quadrature trapézoïdale à 17 nœuds, λ unique, sans stop-gradient ni EMA ni teacher. |
| ×2 moins d'erreur de prédiction vs DINO-WM | **confirmé au sens « jusqu'à »**, pas universel | Résumé : « reduces open-loop prediction error by up to 2× on two-dimensional datasets ». Square à 44 pas (Table 8) : position 1,034 (GRU) / 1,148 (SSM) vs 2,006 (DINO-WM), soit −48 % / −43 % ; vitesse 1,915 / 2,007 vs 3,082 (−38 % / −35 %) ; rotation 0,236 / 0,249 vs 0,341 (−31 % / −27 %). Sur le triangle, DINO-WM garde l'avantage en rotation et certaines erreurs courtes. Approach Ball 3D : position moyenne −34 % vs DINO-WM (§3 et Table 10), pas ×2. |
| ×2,5 de réussite de contrôle robotique 3D vs DINO-WM | **confirmé pour une tâche** | Arm Catcher Ball : 23,3 % vs 9,5 % (README GitHub, soit ×2,45) ; à la gravité d'entraînement 42,3 % vs 16,0 % (Appendix F.2 ; « more than doubles », +13,8 points). Franka Paddle-to-Basket : entrée stricte 30,36 % (GRU) vs 27,60 % (DINO-WM), pas ×2,5. Donc « jusqu'à ×2,5 » = meilleure tâche, pas la moyenne. |
| Essais : chute libre, projectiles, bras robotiques | **confirmé** | 8 jeux MuJoCo : 2D `right_triangle`, `square` (corps rigides plans, gravité train N(4 ; 0,5²) bornée à 0,1 ; test sur la grille de 25 valeurs −2 à 10) ; 3D `approach_ball`, `arm_catcher_ball`, `arm_paddle_ball`, `franka_basket` (train N(9,8 ; 2²), test 25 valeurs dont Pluton/Lune/Mars/Vénus) ; + OGBench-Cube et DMC Reacher en annexe. « Chute libre » = cas sans action externe où seul `g` est conditionné. |
| « Semigroup » | **différent de ce qu'on ajoute** | Le papier nomme SG-JEPA d'après la **cohérence dynamique sous gravités variées** (modèle théorique des cartes de transition indexées par la loi, Appendix H) ; il n'a **pas** de perte algébrique explicite de composition `T2∘T1`, d'inverse ou de non-commutativité. Notre `L_comp` (§2.6) est une extension propre à ce projet, à valider. |
| Ce qui n'est pas trouvable | — | Pas de données textuelles, pas de variante « mots », pas de code CPU : le dépôt officiel exige CUDA. Pas de chiffre par graine dans l'article pour les résultats principaux (sauf ablations ciblées). |

Entraînement officiel (pour situer, non reproductible ici) : 20 époques, lot 64, optimiseur hybride
Muon 1e-4 (tenseurs 2D) + AdamW 5e-5 (wd 1e-3), 8 000 épisodes d'entraînement par tâche, RAM
hôte 61–116 GiB dans les ablations. Rien de cela n'entre sur ce PC (4 cœurs, 7,75 Gio, CPU seul).

### 1.3 JEPA pour le langage (ce qui existe, ce que ça dit)

- **LeJEPA** — Balestriero & LeCun, arXiv:2511.08544 (nov. 2025) : embeddings isotropes
  gaussiens optimaux, SIGReg par projections + test d'Epps–Pulley (ECF contre gaussienne,
  intégrale par trapèzes à 17 nœuds, `num_slices` 256–1024), perte `λ·SIGReg + (1−λ)·L_pred`,
  λ ≈ 0,05 par défaut, ~50 lignes de code, sans heuristique.
- **LeWorldModel (LeWM)** — Maes, Le Lidec, Scieur, LeCun, Balestriero, arXiv:2603.19312
  (mars 2026) : JEPA stable de bout en bout depuis les pixels, `L_pred` = MSE de next-embedding
  + SIGReg, un seul hyperparamètre, ~15 M p, code `lucas-maes/le-wm`.
- **LLM-JEPA** — Huang, LeCun, Balestriero, arXiv:2509.14252 (sept. 2025, ICLR 2026, code
  `galilai-group/llm-jepa`) : garde la perte next-token du LLM et ajoute une perte JEPA entre
  deux vues du même savoir (texte/code) ; gains sur NL-RX, GSM8K, Spider, RottenTomatoes,
  familles Llama3, OpenELM, Gemma2, Olmo. **ER-JEPA** (Pu, Fan, Lian, arXiv:2609.36952,
  sept. 2026) ajoute un rejeu épisodique.
- **VL-JEPA** — Chen et al. (Meta FAIR et al.), arXiv:2512.10942 (ICLR 2026) : prédit des
  **embeddings continus** de textes cibles au lieu de tokens ; −50 % de paramètres entraînables
  à données/encodeur égal, décodage sélectif ≈ ×2,85 moins d'opérations de décodage.
- **Text-JEPA / Symbolic-JEPA** — conversion langage naturel → logique du premier ordre (FOL) :
  Text-JEPA (AsiaIR 2025 / chapitre Springer, préimpression liée arXiv:2507.20491) : blocs
  cibles masqués, encodeur de contexte, prédicteur de représentations cibles ; **Symbolic-JEPA**
  (ACM TIST, DOI 10.1145/3856815, déc. 2026) : graphizer NL/FOL, encodeur SANE, attention SGAT,
  prédicteur à micro-attention, dataset ParaLogic (9 344 échantillons). **Attention** :
  « T-JEPA » (ICLR 2025) est pour les **données tabulaires**, pas du texte.
- **NextLat** — Teoh et al. (Microsoft Research), arXiv:2511.05963 (nov. 2025) : ajoute à un
  Transformer une prédiction auto-supervisée de l'état latent suivant (la cible utilise le
  token suivant) ; pousse vers des états de croyance compacts. **StepJEPA** (arXiv:2611.40377,
  nov. 2026) étend la prédiction JEPA au niveau des étapes de raisonnement avec SIGReg.
- **Risque documenté** — *The JEPA Paradox in Language: The Geometry of Linguistic Alternatives*,
  arXiv:2607.23531 : une prédiction latente déterministe (MSE) échoue quand un contexte admet
  plusieurs complétions valides (variance conditionnelle élevée → centroïde dégénéré,
  effondrement de rang, faible transfert ; reproduit sur 5 graines avec I-JEPA et T-JEPA).
  **Conséquence pour nous** : le banc de transformations de mots est **déterministe** (une
  seule cible par (mot, action)), donc la condition de faible variance conditionnelle tient ;
  on ne demande pas au prédicteur de « deviner » la suite libre d'un texte.
- **Antécédent local** — branche `freebuff/module-jepa` : JEPA latente auxiliaire sur un LM
  BPE 512 (~275–342 k p), **rejetée** (meilleur bras `aux_sh` : +0,1010 bpc contre témoin,
  2 graines, 4 000 pas ; effondrement réparé mais coût gradient/langue persistant). Le présent
  plan en tient compte : porte à zéro, budget de pas strictement égal, métriques bpc **et**
  tâches logiques, verdict négatif accepté.

---

## 2. Conception de la couche SG-JEPA pour les MOTS, reliée au socle P.U.L.S.E.

Schéma : `schemas/architecture.md`. Paramètres exacts : `mesures/chiffrage.json` (calculés par
`src/chiffrage.py`).

### 2.1 Vue d'ensemble du flux (un pas d'entraînement)

```
tokens BPE x (B, L=128)
   │
   ▼
 emb(x) ─► memory(h)                       (socle, inchangé)
   │  h_pre (B, L, 48)  ← états cachés lus par la couche
   ├─► pool par mot (moyenne des tokens BPE du mot) ─► s_w (B, W, 48)
   │        └─► Encodeur E_word (48→256→256) ─► z_w (B, W, 256) = latents SG-JEPA
   │
   ├─► Prédicteur P (GRU / SSM / Transformer) : (z_{w-H+1..w}, action a_w, gravité g)
   │        └─► z_hat_{w+1..w+K} (rollout récursif K=4) et latents composés
   │
   ├─► Injection : pour chaque token du mot w, h ← h + gate ⊙ W_out(z_w)   (gate ∈ R^48, init 0)
   │
   ▼
 CTM → refine → branches → adapter → norm → head → logits BPE (1024)
```

- **Ce que lit la couche** : `h_pre` après `emb + memory`, exactement le point d'injection où
  `d_mlp384` a prouvé un gain (`+0,011 bpc` vs contrôle sur banc propre, 3/3 graines ; v7 :
  642 978 p, `DenseBridgeMLP 48→384→48` + porte 48). On ne relit pas après le CTM pour rester
  à un seul passage avant/arrière et rester compatible avec l'accélérateur bit-exact.
- **Ce qu'elle injecte** : la représentation latente `z_w` du mot (encore lisible, aucune fuite
  de cible : `z_w` est calculée depuis le même mot à la même position), projetée 256→48 par
  `W_out` et ajoutée à tous les tokens BPE du mot avec une **porte vectorielle de 48
  paramètres initialisée à 0,0 exactement**. Au pas 0, `h` est donc bit-identique au socle
  (test obligatoire : écart max logits = 0,0 avant/après branchement). La porte peut sortir de
  0 par gradient ; contrairement à v7 (porte 0,1), on suit la consigne « initialisée à zéro ».
- **Pourquoi lire et injecter au même point** : la couche est un vrai pont récurrent
  (latent lisible → prédiction → injection), pas une tête auxiliaire posée à côté. Le socle
  et la couche sont entraînés conjointement (phase A ci-dessous), puis la couche peut être
  prolongée seule socle gelé (phase B, comme v7).

### 2.2 Encodeur de mots

- Unité = **mot** (suite de tokens BPE entre séparateurs ; `W` mots par phrase, `W ≤ 128` en
  pratique 40–80 par lot de 8 fenêtres). Pour les groupes de mots, on concatène les latents
  des mots de la fenêtre d'historique, pas de pooling de phrase.
- `s_w = moyenne des h_pre` sur les tokens BPE du mot `w` (les tokens BPE couvrent 1 à ~6
  caractères ; longueur `len_tok(w)` stockée).
- `z_w = Lin2(GELU(Lin1(LayerNorm(s_w))))`, 48→256→256, **78 432 p** (LayerNorm 96 + 12 544 +
  65 792). Initialisation : Lin1 Xavier, biais 0 ; Lin2 petite (0,5×). Pas de stop-gradient.
- Pour la tâche mot isolé (catégorie grammaticale), `s_w` est la moyenne des tokens du mot seul
  (fenêtre de contexte de 1 mot).

### 2.3 « Action » = transformation logique sur les mots

16 actions discrètes (id one-hot 16) :

| id | action | exemple | type |
|---|---|---|---|
| 0 | `genre` | chat → chatte | mot |
| 1 | `nombre` | chat → chats, cheval → chevaux | mot |
| 2 | `antonymie` | grand → petit | mot |
| 3 | `synonymie` | beau → joli | mot |
| 4 | `categorie_semantique` | chat → animal | mot → classe |
| 5 | `temps_present_futur` | il chante → il chantera | phrase |
| 6 | `temps_present_imparfait` | il chante → il chantait | phrase |
| 7 | `negation` | il mange → il ne mange pas | phrase |
| 8 | `ordre_altere_osv` | le chat mange → le pain mange le chat | phrase |
| 9 | `ordre_altere_vso` | le chat mange → mange le chat le pain | phrase |
| 10 | `ajout_mot` | le chat → le petit chat | phrase |
| 11 | `suppression_mot` | le petit chat → le chat | phrase |
| 12 | `categorie_grammaticale` | chat → nom | mot → classe |
| 13–15 | réservés (inverse explicite, identité, composition) | `T^{-1}`, `id`, `T2∘T1` | méta |

- Action encodée par **id one-hot 16** + **gravité** = 4 champs catégoriels one-hot : type de
  relation (8 : genre, nombre, antonymie, synonymie, categorie, temps, negation, ordre), famille
  de mots (8 : animaux, humains, metiers, objets, nature, lieux, temps, autres), registre
  (4 : courant, familier, soutenu, technique — étiqueté par famille), schéma de phrase
  (4 : mot_isole, svo, negation, temporel). Soit `d_cond = 16 + 8 + 8 + 4 + 4 = 40`.
- `q_ψ` : `Conv1d(40→128, k=3)` puis `SiLU` puis `Linear(128→256)` → `c_t ∈ R^256` (48 512 p),
  calqué sur le « temporal convolution + SiLU MLP » du papier. La gravité peut recevoir un
  champ continu z-scoré plus tard (ex. score de régularité) sans changer l'interface.

### 2.4 « Gravité » = variable de condition que l'on fait varier

- La gravité est un **vecteur catégoriel appris** (voir 2.3) transmis au prédicteur avec
  l'action à chaque pas. On l'utilise pour tester la généralisation à des conditions jamais
  vues :
  - **G1 — relation inédite** : entraîner avec genre, nombre, négation, temps_futur,
    temps_imparfait ; tester sur antonymie, synonymie, categorie (jamais vues comme gravité
    d'entraînement).
  - **G2 — famille de mots inédite** : entraîner sans la famille `nature` (ni dans les paires,
    ni dans les phrases) ; tester sur `nature`.
  - **G3 — schéma de phrase inédit** : entraîner sans `ordre_altere_vso` ; tester dessus.
- Le banc logique (§3) étiquette chaque ligne avec sa gravité : la split G1/G2/G3 est une
  **liste d'identifiants** à figer dans `assets/splits_gravite.json` par l'agent d'exécution
  (règle : aucune ligne de test dans l'entraînement, vérifiée par script).

### 2.5 Prédicteur temporel, fenêtre adaptée aux mots, rollout récursif

- Fenêtre d'historique **H = 16 latents de mots** (papier : 20 images ; une phrase française
  du corpus fait ~10–20 mots, le bench 4–15 mots ; H=16 couvre une phrase + marge ; ablation
  H=8/H=16/H=20 possible). Rollout d'entraînement **K = 4 pas** (papier K=5 ; phrases plus
  courtes), facteur de remise **γ = 0,9** (poids 1 ; 0,9 ; 0,81 ; 0,729 ; plus fort sur les pas
  proches, comme le papier γ=0,95). Ces valeurs sont un point de départ justifié, pas une
  vérité : l'agent d'exécution mesure H∈{8,16}, K∈{2,4}, γ∈{0,9,0,95} sur 1 graine si le
  budget le permet, sinon garde H=16/K=4/γ=0,9 et le dit.
- **Trois prédicteurs** (même interface d'entrée/sortie, largeur 128, profondeur 2) :
  - **GRU (référence)** : 2 couches résiduelles ; par couche `prep = Linear(512→128)` sur
    `[z ; c_t]` + SiLU, `GRU(128→128)`, résidu `h + sortie` ; entrée 256→128, sortie 128→256
    (**395 392 p**).
  - **SSM** : même profondeur/largeur ; bloc sélectif diagonal style S6 (projection `dt`,
    `B`,`C` dimension 16, `A` négatif, `D`, porte), mêmes entrée/sortie (**272 064 p**).
  - **Transformer** : 2 couches, 128 dim, 4 têtes, MLP 256, `c_t` concaténé à l'entrée du MLP
    (conditionnement par concaténation plutôt qu'AdaLN, pour rester léger) (**460 416 p**).
- **Rollout récursif** : à partir des H latents encodés vrais (sans gradient coupé), on prédit
  `z_hat_{w+1}`, on l'insère dans la fenêtre glissante avec l'action et la gravité du pas
  suivant, on recommence K fois. La cible `z_{w+k}` vient du même encodeur `E_word` (pas de
  stop-gradient, SIGReg régule). Perte :
  `L_rollout = Σ_{k=1..K} γ^{k-1} · || z_hat_{w+k} − z_{w+k} ||² / K`.
- **Où vivent les paires (z_w, action, z_{w+1}) ?** Deux sources, mélangées par lot :
  1. **corpus** : phrases de `train.txt` tokenisées BPE ; on découpe en mots, on forme les
     fenêtres `h_pre` par le socle (déjà calculées dans le forward) ; les actions sont des
     transformations synthétiques appliquées aux mots de la phrase (ex. genre/nombre sur un
     nom, négation sur une phrase) quand la cible existe dans le banc ou le dictionnaire ;
     sinon action = `identité` (id 14) et cible = mot suivant réel (prédiction de l'évolution
     de la phrase en latents, pas du token suivant).
  2. **banc logique** : les paires (texte, cible, action, gravité) du banc fournissent les
     transitions supervisées déterministes, y compris les compositions et inverses.
- **Boucle d'entraînement par pas** : le lot est un lot de fenêtres BPE (comme le socle) ; pour
  chaque mot de la fenêtre, on calcule `z_w` ; les paires valides (mot → mot transformé)
  fournissent `L_rollout` et `L_comp` ; les autres positions ne contribuent pas (masque).

### 2.6 Semigroup : composition, inverse, ordre

Ajout propre à ce projet (absent du papier) :

- **Composition** : pour deux actions `T1`, `T2` applicables successivement (table explicite
  dans `src/actions.py` à écrire par l'exécution) :
  `L_comp = || f(z, c(T2∘T1)) − f(f(z, c(T1)), c(T2)) ||²` où `f` est un pas du prédicteur.
  Exemples : `nombre∘genre` et `genre∘nombre` sur les noms (chat → chatte → chattes) ;
  `negation∘negation = identité` (involution) ; `negation∘temps_futur` vs `temps_futur∘negation`
  (bien former « il ne chantera pas »).
- **Inverse** : pour `T` bijective (`genre` sur paires genrées, `nombre` singulier/pluriel,
  `negation`), `L_inv = || f(z, c(T^{-1})) − z ||²` et `|| f(f(z, c(T)), c(T^{-1})) − z ||²`.
- **Non-commutativité** : pour un couple qui ne commute pas, on exige `f(z, c(T2∘T1)) ≠
  f(z, c(T1∘T2))` au-delà d'une marge (perte à charnière `max(0, m − ||diff||²)`), ou au
  minimum on mesure l'écart sans le forcer dans la première version.
- Poids : `L = L_CE_LM + λ_jepa · L_rollout + λ_comp · L_comp + λ_sig · SIGReg(Z)`.
  Départ : `λ_jepa = 1,0`, `λ_comp = 0,5`, `λ_sig = 0,18` (valeur 3D du papier ; balayage
  {0,09, 0,18, 0,72} sur 1 graine si budget). `Z` = tous les latents encodés du lot
  (`B × W × 256`), SIGReg par projections aléatoires à chaque pas (256 projections, 17 nœuds,
  Epps–Pulley trapézoïdal). Normalisation : si le gradient de `L_rollout` noie `L_CE_LM`
  (antécédent module-jepa : bpc 3,2477 sans équilibrage), détacher le gradient de la perte
  JEPA vers l'encodeur de mots au-delà d'un ratio mesuré, ou réduire `λ_jepa` ; l'ablation
  « sans SIGReg » existe déjà dans le protocole.

### 2.7 Lien avec le socle et entraînement conjoint

- **Phase A (conjointe, 600 pas)** : socle + couche ; lots 3601..4200 (`token_batch`, lot 8,
  seq 128, graine identique) ; lr socle 1,5e-3, lr couche 3e-3, AdamW wd 0,01, clip 1,0
  (recette v7, mêmes lots).
- **Phase B (couche seule, 800 pas)** : socle gelé (`requires_grad=False`), lots 2801..3600,
  lr couche 3e-3 (prolongation possible à 3 200/4 000 pas comme v7, hors budget de base).
- **Contrôle** : socle seul, 600 pas, mêmes lots 3601..4200, lr 1,5e-3 (exactement v7 `ctrl`).
- **Référence** : `d_mlp384` (pont MLP dense 384, porte 0,1, 642 978 p), mêmes phases
  A+B que la couche.
- **Budget égal** : les 600 pas du socle (phase A) sont identiques pour tous les bras ; les
  800 pas de phase B ne touchent pas le socle et ne s'appliquent qu'aux bras avec composant
  ajouté. Toute comparaison de bpc se fait à nombre de pas socle égal, avec les mêmes lots et
  les mêmes graines.

---

## 3. Banc « logique des mots » (créé pour l'occasion)

### 3.1 Disponibilité des données sur le dépôt / le PC

- **Corpus** : présent sur ce PC, non commité (règle : pas de corpus brut dans la branche) :
  `fresh/agents/assemblage-v6/work/train.txt` (13 301 712 o, sha256 `1372c826…`,
  4 603 786 jetons BPE), `val.txt` (1 480 667 o, sha256 `84903d80…`, 527 089 jetons),
  `e10_tok.pt` (82 Mo, `train_ids`, `val_ids`, `train_lens`, `val_lens`).
- **Tokeniseur** : `assets/e10_bpe1024.json` et `assets/e10_bpe1024_oov.json` copiés depuis
  `assemblage-v7` (même BPE 1024 que le socle) ; code `pulse/tokenizer.py` et `pulse/corpus.py`
  copiés dans `vendor/socle_e1/pulse/` (sous-ensemble minimal).
- **Dictionnaire** : `socle/agents/socle-e1/data/corpus/dictionnaire.txt` (43 995 mots, ASCII
  sans accents). Tous les mots du banc y sont vérifiés.
- **Banc propre de référence** : chiffres de `freebuff/verif-v2` (`c14a11a`) repris tels quels
  pour le protocole (`ctrl` 1,869615±0,003001 / 2,022815±0,008991 ; `d_mlp` 1,858707±0,002896
  / 2,013027±0,007739 ; 3 graines, large / externe). Les CSV propres (`test_large_v3_clean.csv`
  116 ph. / 4 207 jetons ; `test_ext_v6_clean.csv` 232 ph. / 10 818 jetons) sont dans
  `fresh/agents/assemblage-v6/work/clean/` et se reconstruisent par `build_clean_bench.py`.
- **Ce qui manque** : les CSV propres ne sont pas dans cette branche (règle : pas de texte de
  corpus commité). L'agent d'exécution les copie ou les reconstruit depuis ce même PC avec
  `verif-v2/src/build_clean_bench.py` (mêmes sha256 à vérifier : `db247058…` / `c56cb312…`).

### 3.2 Construction et étanchéité

Script : `src/build_bench.py` (exécuté, sortie `mesures/banc_logique_stats.json`).

- **Candidats** : 526 lignes générées par gabarits + listes de mots (français replié sans
  accents, alphabet du corpus). **Exclus** : 1 (`train_8gram` : une ligne de transformation),
  1 doublon (`noir`, présent en couleur et en adjectif), 0 mot hors dictionnaire, 0
  `val_sub256_8gram`, 0 sous-chaîne exacte de train → **524 lignes gardées**.
- **Règle d'étanchéité** (identique au banc propre verif-v2) : 8-grammes de **tokens BPE**
  (`tok.encode_with_lengths`, `e10_bpe1024_oov`) comparés à `train_ids` (4 603 786 jetons)
  et aux 256 fenêtres `val_sub256` (129 jetons chacune, `starts = int(i*nw/256)*129`, sans
  n-gramme à cheval). Chaque ligne de phrase (texte et cible) est exclue si un 8-gramme
  recoupe. Contrôles finaux : `zero_8gram_train = true`, `zero_8gram_val_sub256 = true`,
  `unique_lignes = true`. Les 63 mots isolés (`tache = categorie`) sont hors règle de phrase
  (un mot du dictionnaire est forcément dans le corpus) ; ils ne servent qu'à la sonde de
  catégorie grammaticale.
- **Diagnostic 4-grammes** (non bloquant, pour être honnête) : 358/461 phrases partagent au
  moins un 4-gramme de tokens avec `train.txt` (séquences très communes : « est a … ce que »,
  « le mot … se transforme en le mot … », « il ne … pas ») ; 0 avec `val_sub256`. C'est
  attendu pour des phrases courtes en français courant ; la règle retenue est n=8 comme pour
  le banc propre, et la comparaison se fait entre bras sur les **mêmes lignes** (appariée).
- **Taille** : 461 phrases (456 font ≥ 8 jetons ; 5 en font 4–7) + 63 mots isolés ; 8 778 jetons
  BPE ; 23 020 caractères ; longueur 4–35 jetons par ligne.

| tâche | lignes | jetons BPE | ce que mesure le banc |
|---|---:|---:|---|
| `analogie` | 178 | 3 269 | « a est a b ce que c est a ? » → cible d ; retrieval exact ou sonde |
| `transformation` | 182 | 3 572 | « le mot a se transforme en le mot b. » ; paire (a,b) + gravité |
| `temps` | 40 | 871 | présent → futur (20) / imparfait (20), phrase complète |
| `negation` | 16 | 290 | affirmative → négative avec « ne … pas » |
| `ordre` | 45 | 420 | SVO correct vs altéré OSV/VSO (15 phrases × 3) ; étiquette `correct`/`altere` |
| `categorie` | 63 | 356 | mot isolé → catégorie grammaticale (12 classes : animal, jour, mois, meuble, batiment, couleur, fleur, arbre, verbe, adverbe, preposition, adjectif) |

| gravité | lignes | | gravité | lignes |
|---|---:|---|---|---:|
| `genre` | 61 | | `temps_futur` | 20 |
| `nombre` | 61 | | `temps_imparfait` | 20 |
| `antonymie` | 64 | | `negation` | 16 |
| `synonymie` | 64 | | `ordre_svo` | 45 |
| `categorie` | 110 | | `categorie_grammaticale` | 63 |

- **Fichiers** : `assets/banc_logique_mots.csv` (colonnes `id,tache,gravite,famille,texte,cible,
etiquette`), `mesures/banc_logique_stats.json` (compteurs, contrôles, détail des exclus).
- **sha256** :
  - CSV : `61e0f5e7eb67bc958043e0ccf561f0a37a92318cb761ef005d32a1e48547581a`
  - textes (1/ligne) : `4a02f741f5bba234f6d2e0f4735995ed62ea5aa94f301aad9c2aa5f7587d779f`
  - cibles (1/ligne) : `2243bf73dc1ead40957d29367513c929f3c9c55df309ac766ec94da2b849d6fc`
- **Limites** : listes majoritairement construites par gabarits (peu de variété syntaxique) ;
  4-grammes fréquents avec le corpus ; le split de gravité G1/G2/G3 (§2.4) reste à figer
  dans `assets/splits_gravite.json` par l'agent d'exécution (règle : aucune ligne de test
  dans l'entraînement, contrôle scripté).

---

## 4. Chiffrage réaliste CPU

Source : `src/chiffrage.py`, sortie `mesures/chiffrage.json` et `chiffrage.csv` (formules
paramètres exécutées ; temps mesurés cités avec leur JSON d'origine).

### 4.1 Paramètres par composant

| composant | détail | paramètres |
|---|---|---:|
| Encodeur de mot `E_word` | LayerNorm48 + 48→256 + 256→256 | **78 432** |
| Pont d'injection (porte 0) | 256→48 + porte 48 | **12 384** |
| Encodeur action+gravité `q_ψ` | Conv1d(40→128, k=3) + 128→256 | **48 512** |
| Prédicteur GRU (référence) | 2 couches résiduelles largeur 128, prep 512→128, GRU 128 | **395 392** |
| **Total couche SG-JEPA GRU** | | **534 720** |
| Socle P.U.L.S.E. seul | mesuré (v7) | 605 538 |
| **Socle + couche GRU** | | **1 140 258** |
| Variante SSM (même profondeur/largeur) | | 272 064 (couche 411 392) |
| Variante Transformer (2 couches, d=128, 4 têtes) | | 460 416 (couche 599 744) |
| Référence `d_mlp384` (v7) | pont 37 440 + socle | 642 978 |

La couche GRU ajoute +88 % de paramètres au socle (0,53 M). C'est le choix volontairement
lean par rapport au papier (14,57 M pour le GRU image) pour rester à un surcoût CPU faible.

### 4.2 RAM prévue vs garde 5,80 Gio

| mesure | pic RSS | source |
|---|---:|---|
| Socle direct, 2 800 pas, lot 8×128, 1 thread | 0,642–0,645 Gio | `base_s{0,1,2}_metrics.json` |
| `d_mlp384` complet (pont 384, phase A+B, éval) | 1,07–1,20 Gio (max 1,200) | `assemblage-v7/RAPPORT.md` |
| Run palier 2 en cours (lot effectif 64, 8×8, 1 thread) | 0,42–0,62 Gio | `trace.jsonl` lu sans le modifier |
| **Couche SG-JEPA attendue** | **≈ 1,0–1,3 Gio** (poids +0,53 M ≈ 2,1 Mo ; latents 8×128×256 ≈ 1 Mo ; SIGReg quelques Mo) | estimation par comparaison à `d_mlp384` |

Marge : garde 5,80 Gio par processus, OOM noyau observé à 6,04 Gio, machine 7,75 Gio.
**Règle** : au plus **2 processus d'entraînement en parallèle** tant que le palier 2 tourne
(palier 2 ~0,5 Gio + 2×1,3 Gio + système ≈ 3,5 Gio < 6,04 Gio) ; jamais 4 processus lourds
(4×1,2 + 0,6 = 5,4 Gio, trop proche du plafond). Chaque processus : 1 thread, garde 5,80 Gio
(`MemoryGuard`, code v7), reprise sur disque toutes les 50–100 pas.

### 4.3 Temps par pas et par graine (mesuré puis estimé)

**Mesures réelles du dépôt** (1 thread, PC partagé) :

| mesure | s/pas | source |
|---|---:|---|
| Socle direct, 2 800 pas (graines 0–2) | 0,889–0,893 s (2 499,2 / 2 488,3 / 2 488,3 s) | `base_s*_metrics.json` |
| Socle contrôle v7, phase jointe 600 pas | 0,833 s (moyenne 499,8 s) | `arm_ctrl_s{0,1,2}.json` |
| `d_mlp384` v7, phase jointe 600 pas | 0,827 s (moyenne 496,4 s) | `arm_d_mlp384_s{0,1,2}.json` |
| `d_mlp384` v7, phase gelée 800 pas | 0,407 s (moyenne 325,9 s) | idem `stages.frozen` |
| Accélérateur bit-exact, ABBA 40 pas | **0,538 s mural** / 0,516 s CPU (médiane) ; réf 0,665 s mural | `accelerateur-exec/mesures/synthese.json` |
| Accélérateur, 50 pas réels | 0,510 s médian acc ; réf 0,632 s | `accelerateur-exec/RAPPORT.md` §4 |
| Palier 2 réel, lot effectif 64 + rejeu + KD | 5,76 s/pas gelé, 6,67 s/pas joint | `work10/.../trace.jsonl` (lecture seule) |

Écart avec le brief : le brief annonçait « ~0,75 s/pas » et « ~525 ms/pas avec l'accélérateur » ;
les JSON donnent 0,89 s/pas en direct sur 2 800 pas et 0,538 s/pas mural (0,516 s CPU) en ABBA
sur 40 pas, 0,510 s sur 50 pas. On retient les valeurs mesurées.

**Estimations dérivées** (à remplacer par une mesure après 50 pas réels, script laissé à
l'agent d'exécution) : surcoût de la couche = +15 à +30 % d'un pas socle accéléré, soit
**0,62–0,70 s/pas joint** (0,538 × 1,15–1,30). Phase gelée de la couche (socle en avant seulement
+ entraînement de la couche) : hypothèse 0,30 s/pas (entre 0,20 et 0,41 s).

| bras | graines | pas joint | pas gelé | min/graine | total | source du temps |
|---|---:|---:|---:|---:|---:|---|
| `ctrl` (socle seul) | 3 | 600 | 0 | 10,2 | 30,6 min | mesuré v7 + éval ~115 s |
| `d_mlp384` (référence) | 3 | 600 | 800 | 15,6 | 46,8 min | mesuré v7 + éval |
| **SG-JEPA GRU** (SIGReg + composition) | 3 | 600 | 800 | 12,9 | 38,7 min | **estimé** (+30 %, 0,30 s/pas gelé) |
| SG-JEPA sans SIGReg (ablation) | 3 | 600 | 800 | 12,9 | 38,7 min | estimé |
| SG-JEPA sans composition (ablation) | 3 | 600 | 800 | 12,9 | 38,7 min | estimé |
| SG-JEPA SSM ou Transformer | 3 | 600 | 800 | 12,9 | 38,7 min | estimé |

- **Cœur (3 bras × 3 graines)** : ≈ **1,9 h machine séquentielles** (1 thread).
- **Tout (avec 2 ablations + 1 variante de prédicteur)** : ≈ **3,9 h**.
- À 2 workers en parallèle (RAM admissible), temps mural ≈ moitié, sous réserve de la charge
du palier 2 et de la machine partagée. Prévu pour 2 tours de 2 h avec reprise sur disque.
- **Ce qui dépasse la puissance disponible** : rien pour ce plan (RAM OK, disque : chaque run
  ~7 Mo de checkpoint + logs, éval < 100 Mo). Dépasseraient : fenêtre BPE 512 (déjà > 60 s/pas
  sur le socle selon socle-e1), lot effectif 64 par accumulation avec SG-JEPA (palier 2 est à
  6,7 s/pas), variantes multi-graines > 10 graines (×3,3 le budget), balayage complet
  γ/λ_sig/H/K sur 3 graines. Si le budget manque : garder le cœur (3 bras × 3 graines),
  l'ablation SIGReg, puis laisser composition et variante pour un tour suivant.

---

## 5. Protocole d'expérience

### 5.1 Bras et budget égal

Socles de départ : `base_s0..9.pt` (2 800 pas, 605 538 p, code `base_train.py`), copies exactes
utilisées par v7/verif-v2 (s0 bit-identique, s1/s2 à 1e-12). Tous les bras repartent du même
socle par graine.

| bras | description | phase A (conjointe) | phase B (socle gelé) | params totaux |
|---|---|---|---|---:|
| `ctrl` | socle seul | 600 pas, lots 3601..4200, lr socle 1,5e-3, CE_LM | — | 605 538 |
| `d_mlp384` | référence v7 : pont MLP 48→384→48, porte 0,1 | 600 pas, mêmes lots/lr + pont 3e-3 | 800 pas, lots 2801..3600, pont 3e-3 | 642 978 |
| `sgjepa_gru` | couche SG-JEPA GRU complète (L_rollout + L_comp + SIGReg) | 600 pas, mêmes lots/lr + couche 3e-3 | 800 pas, lots 2801..3600, couche 3e-3 | 1 140 258 |
| `sgjepa_nosig` | ablation sans SIGReg (λ_sig = 0) | idem | idem | 1 140 258 |
| `sgjepa_nocomp` | ablation sans composition/inverse (λ_comp = 0) | idem | idem | 1 140 258 |
| `sgjepa_ssm` ou `sgjepa_tf` | 1 variante de prédicteur (SSM en priorité, moins de params) | idem | idem | 1 016 930 (SSM) / 1 205 282 (TF) |

- Budget égal : **mêmes 600 pas de socle**, mêmes lots, même lr, mêmes graines (0, 1, 2)
  pour tous les bras. AdamW wd 0,01, clip 1,0, 1 thread, lot 8, seq 128. La phase B ne touche
  pas le socle et est rapportée séparément ; elle est identique pour `d_mlp384` et SG-JEPA.
- 3 graines minimum pour tous les bras. Si un bras montre un delta proche de 2 SE, passer à
  5 graines (0–4) uniquement pour ce bras.
- Accélérateur bit-exact : utilisable (drapeau activé explicitement, chemins prouvés égaux) ;
  pour la première mesure de temps, tourner une fois sans puis avec ; l'identité bit à bit
  doit être vérifiée sur 10 pas avant de l'activer pour un run long.
- Aucun réglage sur le banc de test : H=16, K=4, γ=0,9, λ_sig=0,18, λ_comp=0,5, λ_jepa=1,0
  sont fixés avant le premier run. Tout balayage éventuel se fait sur `val_full` ou sur un
  split de validation du banc, jamais sur les bancs propres.

### 5.2 Banc de données d'entraînement de la couche

- Mélange par lot : (a) phrases de `train.txt` (fenêtres BPE du socle, actions = identité ou
  transformations synthétiques dont la cible est valide) ; (b) lignes du banc logique
  d'entraînement (split G1/G2/G3 : les lignes dont la gravité est tenue à l'écart sont
  exclues de l'entraînement). Les lignes `categorie` (mots isolés) sont utilisées comme
  exemples mot→classe. Poids : `L_CE_LM` reste la perte du socle sur les lots BPE ; la perte
  SG-JEPA s'ajoute sur les positions/paires valides du lot.
- **Contrôle anti-fuite** : script de vérification qui isole les identifiants de test G1/G2/G3
  (`mesures/splits_gravite.json`) et vérifie qu'aucun n'apparaît dans les lots d'entraînement.

### 5.3 Métriques

1. **bpc langage** sur banc propre uniquement (jamais les anciens bancs fuités) :
   `test_large_v3_clean` (116 ph. / 4 207 jetons, sha `db247058…`), `test_ext_v6_clean`
   (232 ph. / 10 818 jetons, sha `c56cb312…`), et `val_full` (val.txt entier, jamais vu à
   l'entraînement). Références v2 (3 graines, large / externe) : ctrl 1,869615±0,003001 /
   2,022815±0,008991 ; d_mlp 1,858707±0,002896 / 2,013027±0,007739.
2. **Exactitude des tâches logiques** sur le banc (lignes de test G1/G2/G3 + val) :
   - analogie / transformation : accuracy exacte du **retrieval** (z_hat le plus proche de la
     cible parmi les latents de cibles candidates) et accuracy d'une sonde linéaire formée
     sur le split d'entraînement du banc (jamais sur les lignes de test) ;
   - négation, temps, ordre : accuracy de classification / génération par sonde sur z_hat
     (étiquette `correct`/`altere`, catégorie, temps) ;
   - catégorie grammaticale : accuracy de sonde linéaire sur z_w ; 63 mots, **12 classes**
     (animal 8, jour 7, mois 7, meuble 6, batiment 6, couleur 6, fleur 4, arbre 4, verbe 4,
     adverbe 4, preposition 4, adjectif 3) → hasard classe majoritaire 8/63 = 12,70 %,
     hasard uniforme 1/12 = 8,33 % ; l'agent d'exécution calcule aussi le hasard aléatoire
     par tirage (moyenne sur 10 000 tirages) dans son JSON.
3. **Composition** : accuracy exacte et distance latente sur les paires `T2∘T1`, l'inverse
   `T∘T^{-1}`, et l'écart de non-commutativité (moyenne ± SE).
4. **Généralisation à une gravité jamais vue** : accuracy sur G1 (relations inédites), G2
   (famille `nature` inédite), G3 (schéma `ordre_altere_vso` inédit) ; comparer au bras
   entraîné avec la même gravité (référence de capacité).
5. **Coût** : paramètres, pic RSS (GiB), temps par pas et par run (s), temps mural total.

### 5.4 Statistiques et verdict

- Delta = X − Y apparié par graine (n=3 par défaut ; n=5 si extension). SE = écart-type
  apparié (ddof=1)/√n ; t = moyenne/SE ; p bilatéral Student df = n−1 ; graines gagnantes =
  delta favorable (<0 pour bpc, >0 pour accuracy). Les chiffres sont produits par un script
  d'agrégation qui lit les JSON commités, jamais saisis à la main.
- Seuil de réussite principal (comme v6/v7) : delta ≥ 2 SE appariés sur le banc propre
  (bpc large) **et** pas de dégradation > 1 SE sur le banc externe ; pour les tâches logiques :
  accuracy > hasard + 2 SE et > contrôle (socle seul + sonde) de ≥ 2 SE.
- **Verdict honnête** : `réussi` (delta bpc propre ≥ 2 SE négatif **et** au moins une tâche
  logique ou composition au-dessus de hasard+2 SE et ≥ contrôle+2 SE), `partiel` (tâches
  logiques au-dessus du hasard mais bpc non significatif ou dégradé de ≤ 1 SE), `échoue`
  (bpc dégradé > 1 SE ou tâches au niveau du hasard). Un échec est un résultat publié.
- **Aucun chiffre sans commande exécutée** : chaque tableau du rapport final cite le JSON /
  CSV et la commande qui l'a produit ; les estimations restent étiquetées « estimé ».

---

## 6. Découpage en 3 agents suivants

Chaque agent travaille dans sa branche `freebuff/sg-jepa-*`, dans `agents/sg-jepa-*/`,
sans toucher au run palier 2 (`work10/agents/etape10-palier2/work/run_palier2`).
Règle commune : aucun poids, corpus brut, `__pycache__` ; aucun chiffre sans commande exécutée ;
commit/push HTTPS (GIT_TERMINAL_PROMPT=0) ; reprise sur disque ; garde 5,80 Gio ; 1 thread
par processus ; 2 processus lourds maximum tant que le palier 2 tourne.

### Agent 1 — `sg-jepa-exec-code` (implémentation + mesures courtes)

**Mission** : implémenter la couche, l'entraîneur, les évaluations et les tests, puis mesurer
le coût réel sur 50 pas. Ne lance **aucun** run complet (600+800 pas × graines) : c'est
l'agent 2.

**Consignes autonomes** :
1. Créer le worktree/branche `freebuff/sg-jepa-exec-code` depuis `freebuff/sg-jepa-conception`,
   copier/vendor le socle réel (`vendor/socle_e1/pulse/` complet depuis `assemblage-v7`),
   `assets/` BPE + `src/common.py`/`base_train.py`/`v7_model.py` de v7 comme base.
2. Écrire `src/sgjepa_model.py` : `WordEncoder` (78 432 p), `ActionGravityEncoder` (48 512 p),
   `Injector` (12 384 p, porte 48 init 0 exactement, `W_out` 256→48), prédicteurs `GRUPredictor`
   (395 392 p), `SSMPredictor` (272 064 p), `TransformerPredictor` (460 416 p) selon §2 ;
   `PulseSGJEPA(base, variant, ...)` avec point d'injection après `emb + memory`.
3. Écrire `src/sgjepa_data.py` : découpage des fenêtres BPE en mots (offsets de tokens),
   pooling `s_w`, paires (mot, action, cible) depuis `train.txt` et depuis
   `assets/banc_logique_mots.csv`, table d'actions et de compositions/inverses, splits
   G1/G2/G3 dans `assets/splits_gravite.json` (vérifier par script zéro ligne de test dans
   l'entraînement).
4. Écrire `src/sgjepa_loss.py` : `L_rollout` (K=4, γ=0,9, récursif, cibles sans stop-grad),
   `L_comp` (composition, inverse, non-commutativité), `SIGReg` (projections 256, 17 nœuds,
   Epps–Pulley trapézoïdal, `λ_sig=0,18`).
5. Écrire `src/train_sgjepa.py` (phases A 600 pas / B 800 pas, lots 3601..4200 et 2801..3600,
   lr socle 1,5e-3 / couche 3e-3, AdamW wd 0,01, clip 1,0, graine, reprise, garde, JSON par run
   dans `mesures/`) et `src/eval_sgjepa.py` (bpc banc propre + `val_full` + tâches logiques +
   composition + gravités inédites G1/G2/G3 ; évaluations identiques à `common.py` pour bpc).
6. Tests obligatoires (`src/test_sgjepa.py`, exécutés) : (a) porte init 0 ⇒ logits du modèle
   SG-JEPA exactement égaux à ceux du socle au pas 0 (écart max 0,0) ; (b) tous les bras
   reproduisent les paramètres de `mesures/chiffrage.json` ; (c) un pas d'entraînement
   diminue la perte sur un lot jouet ; (d) SIGReg > 0 et gradient non nul ; (e) composition
   `T2∘T1` et inverse calculés sur un exemple ; (f) déterminisme : même graine + même pas ⇒
   même perte ; (g) `eval_sgjepa.py` redonne les chiffres bpc v7 sur un checkpoint socle
   connu (contrôle de non-régression, au moins `val_full` s0 à 1e-6 près) ; (h) reprise après
   arrêt au pas 50 = run continu (pertes égales).
7. Mesurer sur 50 pas réels (socle s0, lot 8×128, 1 thread) : temps/pas sans et avec
   accélérateur, RSS pic, pour `ctrl`, `d_mlp384`, `sgjepa_gru` ; écrire
   `mesures/bench_50pas.json`. Vérifier l'identité bit à bit de l'accélérateur sur 10 pas
   avant de l'utiliser.
8. Écrire `RAPPORT.md` (tests, mesures 50 pas, ce qui reste) et commit/push.

**Contrat de livrable** : `agents/sg-jepa-exec-code/` avec `src/` (code exécutable),
`assets/splits_gravite.json`, `mesures/bench_50pas.json`, `mesures/tests.json`, `RAPPORT.md`
(verdict : prêt pour runs / corrections nécessaires), aucun checkpoint ni corpus. Le rapport
doit contenir la commande exacte de chaque test et le JSON de sortie.

### Agent 2 — `sg-jepa-exec-runs` (runs complets, 3 graines)

**Mission** : exécuter le protocole §5 à partir du code de l'agent 1 (branche
`freebuff/sg-jepa-exec-runs` créée depuis `sg-jepa-exec-code`). Aucun changement de
conception ; tout écart est consigné dans `RAPPORT.md` avec sa raison.

**Consignes autonomes** :
1. Préparer les données non commitées sur le PC : copier `train.txt`, `val.txt`, `e10_tok.pt`
   et les CSV propres verif-v2 (`test_large_v3_clean.csv`, `test_ext_v6_clean.csv`), vérifier
   leurs sha256 (`db247058…`, `c56cb312…`, `1372c826…`, `84903d80…`) ; si absents, les
   reconstruire avec `verif-v2/src/build_clean_bench.py`. Vérifier `assets/banc_logique_mots.csv`
   sha `61e0f5e7…` et contrôler l'étanchéité (`src/build_bench.py --out-json ...`) avant de
   commencer.
2. Ordre des runs (chaque run = processus séparé, 1 thread, reprise, JSON dans `mesures/`) :
   - vague 1 (cœur) : `ctrl`, `d_mlp384`, `sgjepa_gru` × graines 0, 1, 2 (9 runs, ≈ 1,9 h
     séquentiel) ;
   - vague 2 (si le temps reste) : `sgjepa_nosig` × 3 graines, `sgjepa_nocomp` × 3 graines,
     puis `sgjepa_ssm` × 3 graines.
   Au plus 2 workers en parallèle, surveiller la RAM libre (et laisser le palier 2 tranquille).
3. Après chaque run : évaluation complète par `eval_sgjepa.py` (bpc propre large/externe,
   `val_full`, `val_sub256`, tâches logiques, composition, G1/G2/G3), sauvegarde du JSON
   (pas du checkpoint dans git). Checkpoints dans `work/` ignoré.
4. Écrire `src/aggregate_sgjepa.py` qui lit tous les JSON de `mesures/runs/` et produit
   `mesures/resume_sgjepa.json` + `mesures/resultats.md` : moyennes ± écart-type, deltas
   appariés contre `ctrl` et contre `d_mlp384`, SE, graines gagnantes, t, p bilatéral Student,
   tableau par bras et par métrique, verdict honnête selon §5.4.
5. Si un run dépasse le tour de 2 h : dire où il en est (pas courant, temps restant, JSON de
   progression), ne pas relancer de zéro, reprendre au tour suivant.

**Contrat de livrable** : `agents/sg-jepa-exec-runs/` avec `mesures/runs/*.json` (un par bras ×
 graine, incluant les ablations réalisées), `mesures/resume_sgjepa.json`,
`mesures/resultats.md` (généré par script), `RAPPORT.md` (commande de chaque run, temps,
RSS, écarts au protocole, verdict provisoire). Tous les chiffres cités doivent être dans les
JSON commités.

### Agent 3 — `sg-jepa-verif` (vérification à l'aveugle)

**Mission** : vérifier sans faire confiance aux rapports ; ne modifie pas le code des autres.
Branche `freebuff/sg-jepa-verif` créée depuis `freebuff/sg-jepa-conception` + lectures des
branches `exec-code` et `exec-runs` (via `git show`/`git fetch`), dans
`agents/sg-jepa-verif/`.

**Consignes autonomes** :
1. Reconstruire depuis zéro (`verif-v2/src/build_clean_bench.py`) les CSV propres et vérifier
   les sha256 ; vérifier le sha256 du banc logique et refaire **indépendamment** le contrôle
   d'étanchéité (8-grammes tokens BPE contre train et val_sub256) avec un code propre.
2. Vérifier le banc logique : tous les mots dans le dictionnaire, alphabet, compteurs par
   tâche/gravité, hasard exact des classes (majoritaire et aléatoire), split G1/G2/G3 sans
   fuite dans l'entraînement.
3. Vérifier le code d'entraînement : porte initialisée à 0 exactement (logits identiques au
   socle avant le premier pas, écart max 0,0), paramètres par composant = chiffrage, budget
   égal des bras (mêmes lots, mêmes lr, mêmes pas), absence de modification du socle dans
   la phase B, reprise identique.
4. Ré-exécuter indépendamment 5–10 pas sur un lot fixe et comparer pertes/hashs au JSON de
   l'agent 2 ; ré-évaluer un checkpoint (si disponible hors git) ou reconstruire les métriques
   bpc depuis les sorties ; recalculer depuis les JSON bruts toutes les moyennes, SE, t, p,
   graines gagnantes et le verdict (comparer à `resume_sgjepa.json`/`resultats.md`).
5. Vérifier que les bancs fuités n'ont pas été utilisés et que tous les chiffres cités dans
   `RAPPORT.md` sont traçables à une commande/JSON.
6. Écrire `agents/sg-jepa-verif/RAPPORT.md` : verdict de vérification (confirmé / écart /
   non vérifiable), liste des écarts chiffrés, ce qui n'a pas pu être vérifié (ex. absence
   de checkpoint), et recommandation (publier, corriger, refaire un run).

**Contrat de livrable** : `agents/sg-jepa-verif/` avec `src/verif_*.py` (scripts indépendants
ré-exécutables), `mesures/verif.json`, `RAPPORT.md`. Aucun poids, corpus brut, `__pycache__`.

---

## 7. Fichiers de ce dossier et prochaines étapes

- `PLAN.md` — ce document.
- `schemas/architecture.md` — schéma texte de la couche et du flux de données.
- `assets/banc_logique_mots.csv` — banc « logique des mots » (524 lignes).
- `assets/e10_bpe1024.json`, `assets/e10_bpe1024_oov.json` — tokeniseur BPE du socle.
- `src/build_bench.py` — générateur + contrôle d'étanchéité du banc (exécuté).
- `src/chiffrage.py`, `chiffrage.csv`, `mesures/chiffrage.json` — paramètres et temps (exécuté).
- `mesures/banc_logique_stats.json` — compteurs, sha256, contrôles du banc (exécuté).
- `vendor/socle_e1/pulse/{__init__,corpus,tokenizer}.py` — minimal pour reconstruire le banc.

**Ce qui reste** : l'implémentation réelle (agent 1), les runs 3 graines (agent 2), la
vérification à l'aveugle (agent 3). Rien de ce plan n'a été entraîné : aucun chiffre de gain
n'est annoncé ici, seulement des références mesurées du dépôt et des estimations étiquetées.

