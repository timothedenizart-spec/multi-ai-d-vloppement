# Système d'entraînement en deux phases — conception

- Projet : pulse-essaim, projet local « ia expérimentale mixture », PC DESKTOP-K9A2S55.
- Auteur : Buffy, pour Timothée Denizart.
- Date : 20 décembre 2026.
- Branche : `freebuff/systeme-deux-phases`, dossier `agents/systeme-deux-phases/`.
- Statut de ce tour : **conception seule**. Aucun entraînement lourd, aucune allocation massive, aucun téléchargement de corpus, aucun poids sauvegardé.
- Ce document ne contient aucun chiffre de mesure inventé. Les chiffres marqués **mesuré** viennent d'une commande exécutée dans ce tour ou d'un JSON/RAPPORT déjà présent dans le dépôt. Les chiffres marqués **projection** sont des calculs explicites à partir de mesures ; ce ne sont pas des mesures.

---

## 0. Résumé honnête

Le système demandé est réalisable sur ce PC **à condition de distinguer deux choses** :

1. **Le système complet et réel** : toutes les couches du modèle sont entraînées sur du texte (Phase 1), puis une boucle réelle génère, note, corrige, entraîne la compréhension latente (JEPA), entraîne le correcteur LSTM, entraîne la couche de notation et pousse la génération vers le meilleur score (Phase 2). Chaque composant est un module PyTorch avec des paramètres, une perte, un optimiseur, des mesures et un test de non-régression. Aucune maquette, aucune simulation.
2. **« Toute Wikipédia » en un run sur ce PC** : ce n'est pas faisable en temps raisonnable. Le dump français compressé fait **7,10 Go** (mesuré par `curl -sIL`), Wikipédia fr déclare **2 795 229 articles** et **1 947 916 404 mots** dans les articles (mesuré via l'API), et le débit d'entraînement mesuré à 1 thread est de **2 255,7 jetons/s**. La projection donne **3,71 milliards de jetons**, **19,1 jours pour une seule époque** et **22,28 Go de shards** (projection, pas mesure). Le disque libre mesuré est de **65,10 Go**. On peut donc télécharger et traiter Wikipédia par tranches, mais pas tout entraîner d'un coup sans accepter plusieurs semaines.

Autre point à dire franchement : le socle de référence décrit comme « 12 couches » **n'est pas un empilement de 12 couches dans le code actuel**. Le modèle `PULSE` construit par `pulse.langue.build_model` a `n_ticks=1`, `n_steps=1`, aucune branche latérale, et **46 tenseurs de paramètres pour 605 538 paramètres** (mesuré). **77,57 %** de ces paramètres sont dans un seul adaptateur MLP 48→4842→48 (469 722 paramètres, mesuré). La conception ci-dessous traite donc « toutes les couches » comme **tous les tenseurs réellement présents** dans le socle, plus les nouveaux modules. Si Timothée veut 12 couches physiques, c'est une décision de taille de modèle, posée en §6.

Verdict de conception : **réalisable par étapes**, avec un pilote court sur corpus2, puis une tranche de 100 millions de jetons, puis le système complet. Le verdict final d'entraînement n'est pas connu et ne doit pas être annoncé avant les runs.

---

## 1. Mesures qui fondent la conception

### 1.1 Machine et garde mémoire

Commande exécutée : `python agents/systeme-deux-phases/src/mesurer_conception.py` (script livré dans ce dossier, mesures écrites dans `mesures/mesures_conception.json`).

| mesure | valeur mesurée | source |
|---|---:|---|
| RAM totale | 17 119 600 640 octets (17,12 Go) | script |
| RAM disponible au moment du script | 8 868 691 968 octets (8,87 Go) | script |
| Garde dynamique calculée au moment du script | 7 368 691 968 octets (7,37 Go) | script |
| Disque libre au moment du script | 65 097 580 544 octets (65,10 Go) | script |
| CPU | 4 cœurs physiques, 8 processeurs logiques | rapport moteur-ram / PowerShell |
| PyTorch | 2.15.0+cpu, 1 thread forcé | script |
| Autre processus Python actif pendant la mesure | PID 12004, environ 563 Mo de RSS au contrôle suivant | PowerShell |

Pendant un autre contrôle, la garde est descendue à **4,53 Go** (RAM disponible 6,03 Go) avec le même autre run actif. Elle est dynamique : `min(RAM totale − 3,0 Go, RAM disponible − 1,5 Go, 12,0 Go)`. Il ne faut pas lancer un deuxième entraînement lourd.

### 1.2 Socle et paramètres

| mesure | valeur mesurée |
|---|---:|
| Paramètres du socle `PULSE` | **605 538** |
| Tenseurs de paramètres | **46** |
| Paramètres du pont dense v6 (`PulseRefV6`) | **642 978** (605 538 + 37 440) |
| `n_ticks` / `n_steps` dans la config de référence | 1 / 1 |
| Branches latérales existantes | 0 |

Répartition exacte des 605 538 paramètres, mesurée par `named_parameters()` :

| groupe | paramètres | part |
|---|---:|---:|
| `emb.weight` (1024 × 48) | 49 152 | 8,12 % |
| `memory` (DeltaNet + NGramMemory) | 18 772 | 3,10 % |
| `ctm` hors readout lié (NLM, synchronisation, projections, norme) | 7 393 | 1,22 % |
| tête de sortie et `ctm.readout` liés | 50 176 | 8,29 % |
| `refine` (ResidualRefiner) | 10 226 | 1,69 % |
| `norm` | 96 | 0,02 % |
| `adapter` (48 → 4842 → 48) | **469 722** | **77,57 %** |
| `aux_scale` | 1 | 0,00 % |
| **total** | **605 538** | **100 %** |

Conséquence de conception : « injecter dans toutes les couches » signifie entraîner ces 46 tenseurs, pas seulement l'adaptateur. Mais il faut savoir que l'adaptateur porte à lui seul plus des trois quarts de la capacité. Un modèle plus profond ou plus large est une décision séparée (§6).

### 1.3 Corpus déjà disponible

Le corpus de référence `socle-e1/data/corpus2` contient 33 livres du domaine public (Projet Gutenberg), mesuré dans `meta.json` et par comptage des tenseurs tokenisés :

| mesure | valeur mesurée |
|---|---:|
| Livres | 33 |
| Caractères totaux | 14 725 694 |
| Mots totaux | 2 683 049 |
| Caractères d'entraînement | 13 251 160 |
| Jetons BPE d'entraînement | **4 603 786** |
| Jetons BPE de validation | **527 089** |
| Jetons par caractère (train) | 0,347425 |
| Jetons par mot (train) | 1,906363 |
| Taille du fichier `e10_tok.pt` existant | 82 096 349 octets |
| Taille théorique en shards `uint32` + `uint16` (6 octets/jeton) | 27 622 716 octets |

Débit de tokenisation mesuré sur les 200 000 premiers caractères de `train.txt` avec le BPE 1024 et le repli OOV existants (`BPETokenizer` + `BPECharFallback`) :

| mesure | valeur mesurée |
|---|---:|
| Caractères testés | 200 000 |
| Jetons produits | 73 630 |
| Durée | 0,335 s |
| Débit | **597 523,9 caractères/s**, **219 978,4 jetons/s** |

### 1.4 Débit d'entraînement mesuré

3 pas chronométrés après 2 pas d'échauffement, lot 8 × 128 = 1024 jetons, AdamW, 1 thread, sur le vrai socle 605 538 paramètres :

| mesure | valeur mesurée |
|---|---:|
| Secondes par pas | 0,4671 / 0,4404 / 0,4544 |
| Moyenne | **0,4540 s/pas** |
| Débit | **2 255,7 jetons/s** |
| Pic RSS du processus | 501,5 Mo |
| Pertes des 3 pas | 6,7472 / 6,6895 / 6,4999 |

Cette mesure a été faite lors de la relance, avec un autre run Python actif et 8,87 Go de RAM disponible. Elle reste une mesure réelle de cette machine à ce moment ; le débit varie avec la charge.

### 1.5 Sources externes vérifiées sans téléchargement

| vérification | résultat mesuré | commande |
|---|---|---|
| Taille du dump frwiki `pages-articles.xml.bz2` | **7 097 071 679 octets** (7,10 Go), modifié le 2026-12-02 18:47:40 GMT | `curl -sIL https://dumps.wikimedia.org/frwiki/latest/frwiki-latest-pages-articles.xml.bz2` |
| Taille du dump multistream | 7 358 421 837 octets (7,36 Go) | liste du répertoire `dumps.wikimedia.org/frwiki/latest/` |
| Statistiques Wikipédia fr | 14 270 269 pages, **2 795 229 articles**, **1 947 916 404 mots** d'articles | API `fr.wikipedia.org/w/api.php?action=query&meta=siteinfo&siprop=statistics` |
| Licence des dumps | GFDL + CC BY-SA 4.0 ; attribution et partage à l'identique | `https://dumps.wikimedia.org/legal.html` |
| Conditions Projet Gutenberg | domaine public aux États-Unis ; hors États-Unis, vérifier la loi locale | `https://www.gutenberg.org/policy/terms_of_use.html` |

### 1.6 Bancs et mesures existants réutilisés

- Banc logique SG-JEPA `assets/banc_logique_mots.csv` : **524 lignes** (mesuré) : analogie 178, transformation 182, catégorie 63, ordre 45, temps 40, négation 16.
- Wikipedia : `questions.csv` **24 questions** (25 lignes avec l'en-tête) et `sait_pas_sait.csv` **48 lignes** (50 lignes avec l'en-tête), 24 `sait` / 24 `ne_sait_pas` (mesuré, `labels_summary.json`).
- Référence `ref_v6_s0` graine 0 : `val_bpc_full` 1,9095, `test40` 2,1563, `test_large` 1,9269, `test_ext` 1,8955 (rapport wiki-couches, run q001 avant boucle).
- Boucle Wikipedia q001 : 438 s, pic RSS 0,736 Go, rollback bit à bit OK, `val_bpc_full` 1,9095 → 1,8954, `test_ext` 1,8955 → 1,8827 ; réponse générée fausse : `"\nc'est ce que je ne sais pas de la ville, et la veille, et la veille, et la veille"`. Verdict partiel.
- AXONE : le pont épars `axone` a en moyenne 15 660 403 paramètres et perd contre `ref_v6` (pont MLP dense 37 440 paramètres) sur les 4 bpc (par exemple +0,003414 bpc test élargi, 0/3 graines). La boucle like/dislike/correction fonctionne sur les vrais poids : like 0,009664 → 0,017492, dislike 0,009664 → 0,004979, correction contrastive : bonne réponse 0,00966 → 0,01539, mauvaise 0,14983 → 0,08972 (graine 0, 16/16). Le raffinage autonome du v6 échoue.
- SG-JEPA : couche de 534 720 paramètres, ensemble 1 140 258 ; pooling causal et test de causalité bloquant OK ; verdict **échoue** sur le gain logique et bpc avec 3 graines (le gain apparent venait d'une fuite intra-mot).
- Moteur RAM : formule de garde validée par Timothée, test d'identité au bit près : le même calcul donne le même sha avec une garde différente ; **4 threads changent le sha** (`148b6063…` contre `2690482e…`).

---

## 2. Architecture — Phase 1 : injection massive de texte dans toutes les couches

### 2.1 Ce que « toutes les couches » veut dire concrètement

Le texte n'est pas injecté littéralement dans chaque tenseur. Les jetons entrent par `emb.weight`, puis traversent le modèle. « Toutes les couches » veut dire que **la perte principale et les pertes auxiliaires rétropropagent dans tous les tenseurs entraînables**, et qu'aucun groupe n'est gelé sans raison mesurée.

Liste exhaustive des tenseurs du socle qui reçoivent un gradient en Phase 1 :

| module | tenseurs concernés | rôle dans la Phase 1 |
|---|---|---|
| Embedding | `emb.weight` | reçoit les jetons BPE normalisés |
| Mémoire DeltaNet | `memory.delta.q_proj`, `k_proj`, `v_proj`, `alpha_gate`, `beta_gate`, `out_proj` | apprend les associations locales / induction |
| Mémoire n-gramme causale | `memory.ngram.proj`, `memory.ngram.gate` | apprend les motifs locaux |
| CTM | `ctm.nlm.in_proj`, `ctm.nlm.history_weight`, `ctm.nlm.bias`, `ctm.sync.raw_decay`, `ctm.sync_proj`, `ctm.post_gate`, `ctm.norm` | apprend l'état de synchronisation et la dynamique |
| Tête de sortie | `ctm.readout` (tête liée, `tie_output=True`) | prédit le jeton suivant |
| Raffineur résiduel | `refine.inp`, `refine.state_proj`, `refine.aux_proj`, `refine.out`, `refine.norm`, `refine.step_scale`, `refine.aux_gain`, `refine.step_bias` | apprend une passe de raffinement |
| Normalisation finale | `norm.weight`, `norm.bias` | stabilise les échelles |
| Adaptateur | `adapter.inp`, `adapter.out` | porte 77,57 % des paramètres ; entraîné comme le reste |
| Échelle auxiliaire CTM | `aux_scale` | apprend le poids des logits CTM |

Modules ajoutés au système complet, avec leurs règles d'entrée :

| module ajouté | paramètres / forme | entraîné en Phase 1 ? | raison |
|---|---|---|---|
| Pont v6 dense | `DenseBridgeMLP` 48→384→48, 37 440 p | oui, si l'on part de `ref_v6` | référence actuelle, déjà mesurée |
| Reconnaissance `KeyBridge` | 260 clés apprises + tête de tâche 10 classes | oui, si activée, sur les déciles de fréquence du jeton cible | couche de reconnaissance réelle, avec cible mesurable ; **absente de `ref_v6` aujourd'hui**, donc à ajouter avec porte à zéro |
| SG-JEPA logique | `WordEncoder`, `ActionGravityEncoder`, `GRUPredictor`, `Injector` (534 720 p dans la version existante) | oui, avec cible symbolique réelle (§3.4) | prédiction latente de l'état logique derrière le texte |
| Correcteur LSTM | encodeur BiLSTM + décodeur LSTM à attention + copie + têtes d'édition | pré-entraînement séparé en Phase 1 sur corruptions synthétiques du corpus, puis Phase 2 sur vraies erreurs | le correcteur n'a pas besoin des scores Phase 2 pour apprendre à supprimer / réordonner / corriger / ajouter |
| Couche de notation | encodeur léger sur états détachés + tête scalaire | **non entraînée en Phase 1** | aucune cible de score réelle n'existe en Phase 1 ; l'entraîner sur des scores fabriqués serait une simulation |
| Porte « je ne sais pas » apprise | tête sur état caché / confiance | oui, sur les 48 lignes étiquetées puis sur un jeu enrichi mesuré | remplace le seuil sur la perte 1,5, qui n'est pas appris |

**Portes à zéro.** Tout module ajouté est branché par une porte vectorielle initialisée exactement à 0. À l'initialisation, les logits du modèle étendu sont identiques au bit près à ceux du modèle de référence. C'est la règle déjà vérifiée par AXONE et SG-JEPA (`delta logits = 0,0`). Un module ajouté ne peut donc pas dégrader le socle avant d'avoir appris quelque chose.

### 2.2 Flux des données et des gradients en Phase 1

```
Source (Wikipedia, livres, encyclopédies)
   │  extraction texte brut + métadonnées (URL, licence, sha256)
   ▼
normaliser_texte()  (minuscules, accents ôtés, chiffres en mots, alphabet socle)
   ▼
BPE 1024 existant + repli caractère OOV  ──►  shards uint32 jetons + uint16 longueurs
   │                                              (lecture memmap, jamais tout en RAM)
   ▼
échantillonneur déterministe (seed, step) ──► lot x, y (fenêtres 128)
   │
   ├──► PULSE + pont v6 (tous les tenseurs) ──► L_LM = CE(logits, jeton suivant)
   │           │
   │           ├─ états cachés ──► SG-JEPA ──► L_JEPA (cible symbolique, §3.4)
   │           ├─ états cachés ──► KeyBridge ─► L_rec = CE(tâche / décile)
   │           └─ texte propre ──► corruption ──► Correcteur LSTM ──► L_corr
   │
   └──► rétropropagation : chaque tenseur actif doit avoir un gradient non nul
              mesuré et journalisé (norme par groupe, nombre d'éléments non nuls)

L_total_phase1 = L_LM + λ_JEPA · L_JEPA + λ_rec · L_rec
                 (+ L_corr dans l'optimiseur séparé du correcteur)
```

Les pertes `L_JEPA` et `L_rec` ne passent dans le tronc qu'à travers les portes d'injection ; leurs propres modules ont un optimiseur distinct. Le correcteur est entraîné sur un optimiseur séparé et ne modifie pas le tronc en Phase 1.

### 2.3 Sources, licences et acquisition

Une source n'entre dans le corpus que si sa licence est vérifiable et si l'on conserve URL, titre, auteur, date, licence et sha256 dans le manifeste. Le corpus brut et les dumps ne vont **jamais** dans le dépôt.

| source | ce qu'elle apporte | licence vérifiée | comment l'obtenir | remarques |
|---|---|---|---|---|
| Wikipédia fr — dump officiel | encyclopédie généraliste, 2 795 229 articles (API, mesuré) | GFDL + CC BY-SA 4.0 ; attribution, lien vers l'article, indication des modifications, partage à l'identique des adaptations du texte | `https://dumps.wikimedia.org/frwiki/latest/frwiki-latest-pages-articles.xml.bz2` (7,10 Go mesuré) ou `…-multistream.xml.bz2` (7,36 Go mesuré) | ne pas committer le dump ; parser le XML, garder namespace 0, retirer les modèles/tables/références ; exclure les pages d'évaluation |
| Projet Gutenberg — livres du domaine public | littérature, essais, textes longs | domaine public aux États-Unis ; hors États-Unis, vérifier la loi locale ; la marque Project Gutenberg ne doit pas être utilisée comme marque du projet | `https://www.gutenberg.org/ebooks/bookshelf/20` et catalogue ; le dépôt a déjà `sources.csv` et `pulse.corpus --rebuild` pour 33 livres | conserver les 33 livres existants comme référence ; ajouter des livres avec manifeste et sha256 |
| Wikisource français | textes du domaine public et textes sous licence libre | mixte : vérifier chaque page (domaine public ou CC BY-SA) | export/dump Wikisource, ou API par page | ne garder que les pages dont la licence est explicite ; OCR/qualité à contrôler |
| Encyclopédies historiques du domaine public | Diderot et d'Alembert, *Encyclopédie* ; *Grand dictionnaire universel du XIXe siècle* (Larousse) ; *Encyclopædia Britannica* 11e édition | domaine public (vérifier l'édition et la source OCR) | Wikisource, Gallica (BnF), Internet Archive, exemplaires numérisés | l'OCR est bruité ; filtrer la qualité et conserver la provenance ; ne pas confondre avec des encyclopédies contemporaines sous copyright |
| Encyclopédies contemporaines (Larousse, Universalis, etc.) | non utilisées | sous copyright | — | exclues tant qu'il n'y a pas de licence écrite |

La Wikipédia française a une obligation de partage à l'identique sur le texte adapté. La question de savoir si les poids d'un modèle entraîné sont une adaptation soumise à la même licence n'est pas tranchée ici ; c'est un point à faire valider avant diffusion large. Pour le projet local, on garde l'attribution et on ne rediffuse pas le corpus brut.

### 2.4 Tokenisation et découpage avec le tokenizer existant

On ne change pas le tokenizer : les poids `ref_v6` sont alignés sur le BPE 1024. Changer le vocabulaire invaliderait les poids et créerait un autre modèle.

Pipeline exact :

1. Lire le document source (XML Wikipédia, fichier Gutenberg, OCR d'encyclopédie).
2. Extraire le texte brut. Pour Wikipédia : namespace principal, retirer les balises, modèles, tables, références et liens ; conserver `page_id`, `revision_id`, titre et URL pour l'attribution.
3. Appliquer `normaliser_texte` (la fonction existante de `agents/wiki-couches/src/common.py` : NFKD, minuscules, accents retirés, ligatures œ/æ/ß, chiffres 0–9 en mots, apostrophes typographiques ramenées à `'`, caractères hors alphabet remplacés par une espace). Elle sera déplacée dans un module partagé sans changer son comportement, et un test de non-régression comparera les sorties.
4. Encoder avec `BPETokenizer.load(assets/e10_bpe1024.json)` et `BPECharFallback.load(assets/e10_bpe1024_oov.json, bpe)`. Aucun jeton spécial nouveau : le retour à la ligne `\n` est déjà dans l'alphabet. Ne pas ajouter de `<bos>`/`<eos>` sans nouvelle référence.
5. Concaténer les documents avec `\n`, comme le corpus actuel, mais conserver pour chaque jeton ou chaque fenêtre le `doc_id` et la source (pour l'attribution, les splits et l'exclusion des pages d'évaluation).
6. Découper en fenêtres d'entraînement de 128 jetons + 1 jeton cible, avec la même règle que `token_batch` (décalage aléatoire déterministe par `(seed, step)`). Pour un corpus massif, les fenêtres peuvent traverser une frontière de document exactement comme dans le corpus actuel ; si l'on veut l'éviter, ce choix doit être mesuré comme une variante, pas changé en silence.
7. Écrire des shards :

```
shard_000001/
  meta.json     source, licence, url, sha256, tokenizer_sha256, n_tokens, n_chars, doc_ids
  tokens.u32    uint32 little-endian, longueur n_tokens
  lens.u16      uint16 little-endian, longueur n_tokens (longueur en caractères du jeton)
```

Coût disque : 6 octets par jeton (4 + 2), soit 27,6 Mo pour les 4 603 786 jetons d'entraînement de corpus2, contre 82,1 Mo pour le `.pt` existant (mesuré/calculé). Les shards sont lus en `memmap` ; on ne charge jamais 3,7 milliards de jetons en RAM.

Splits :

- `val_full`, `test40`, `test_large`, `test_ext` existants restent des bancs de garde, jamais utilisés pour l'entraînement.
- Pour les nouvelles sources, séparer par **document ou page**, pas par jeton aléatoire. Un article Wikipédia entier va soit dans train, soit dans validation/test.
- Les pages Wikipédia utilisées par `questions.csv` (et les pages liées utilisées pour vérifier les réponses) sont **exclues du corpus d'entraînement** si l'on veut mesurer la connaissance sans contamination. Sans cette exclusion, « toute Wikipédia » signifie que le modèle a déjà vu la réponse à la question d'évaluation.
- Les questions de logique sont séparées par **famille de règles et modèle de phrase** (template) pour mesurer la généralisation, pas la mémorisation.

### 2.5 Disque et CPU : ce que la machine permet réellement

Taille de Wikipédia fr mesurée : dump compressé 7,10 Go (ou 7,36 Go en multistream), 2 795 229 articles, 1 947 916 404 mots d'articles. En utilisant le ratio mesuré du corpus2 (1,906363 jeton par mot) comme hypothèse de travail :

| grandeur | valeur | statut |
|---|---:|---|
| Jetons Wikipédia fr projetés | **3 713 435 760** | **projection** (1 947 916 404 × 1,906363) |
| Shards 6 octets/jeton | **22,28 Go** | projection |
| Durée de tokenisation au débit mesuré | **4,69 h** | projection (219 978,4 jetons/s) |
| Durée d'une époque d'entraînement au débit mesuré | **19,1 jours** | projection (2 255,7 jetons/s) |
| Dump compressé + shards | 7,10 + 22,28 = **29,38 Go** | mesure + projection |
| Disque libre mesuré | **65,10 Go** | mesure |

Conclusion : le disque permet de stocker le dump compressé et les shards si l'on **streame** le XML sans extraire tout le texte intermédiaire. Il ne faut pas décompresser les ~7 Go en un XML de plusieurs dizaines de Go à côté. Le CPU, lui, ne permet pas une époque complète en moins de plusieurs semaines à 1 thread.

Options de corpus, avec le même débit mesuré de 2 255,7 jetons/s (projections) :

| option | jetons | 1 époque | shards 6 octets | ce que c'est |
|---|---:|---:|---:|---|
| A — corpus2 | 4 603 786 | **34,0 min** | 27,6 Mo | les 33 livres déjà là ; sert de test de non-régression, pas de « massif » |
| B — tranche 100 M | 100 000 000 | **12,31 h** | 0,60 Go | premier vrai palier massif, à construire depuis Wikipédia + livres |
| C — Wikipédia fr complète | 3 713 435 760 (projection) | **19,1 jours** | 22,28 Go (projection) | nécessite plusieurs semaines par époque et un stockage serré |

**Recommandation** : commencer par B (100 M de jetons), pas par C. Une tranche de 100 M permet de mesurer si le socle apprend encore, de régler les pertes auxiliaires, de vérifier la non-régression et de faire tourner la Phase 2. C n'a de sens qu'après un verdict positif de la Phase 2 et l'accord de Timothée pour un run de plusieurs semaines.

### 2.6 Ce qui doit changer dans le socle pour que ce soit massif

Le modèle lui-même reste identique pour la référence (`PULSE` + pont v6). Les changements sont dans la **donnée et l'entraîneur** :

1. **Remplacer le corpus en RAM par des shards en memmap.** Aujourd'hui `TokenizedCorpus.load` charge `train_ids` et `train_lens` en entiers 64 bits (82 Mo pour 4,6 M jetons). Pour 3,7 milliards de jetons, cela ferait des dizaines de Go en RAM. Nouvelle classe `ShardedCorpus` : lecture `memmap` de `tokens.u32` et `lens.u16`, échantillonnage déterministe `(seed, step) -> (shard, offset)`, prélecture par un thread I/O séparé. Le thread de prélecture ne change aucun calcul.
2. **Échantillonneur multi-sources.** Un mélange pondéré documenté (par exemple Wikipédia, livres, encyclopédies), avec tirage déterministe par pas, journalisation de la source de chaque lot, et possibilité de rejouer le même pas. Ne pas remplacer le tirage par un shuffle global qui ne tient pas en RAM.
3. **Optimiseur persistant et reprise exacte.** `train_on_passages` recrée un AdamW à chaque page ; c'est un comportement mesuré, pas une bonne base pour un entraînement long. Phase 1 utilise un seul AdamW persistant, sauvegarde son état, le pas, la RNG, la position d'échantillonnage et le hash des poids à chaque point de contrôle. Reprise = même trajectoire.
4. **Journalisation par couche.** À chaque point de contrôle : norme de gradient et nombre d'éléments non nuls par groupe (emb, mémoire, CTM, tête, raffineur, adaptateur, JEPA, reconnaissance, correcteur), perte de chaque terme, débit, pic RSS, garde dynamique, tokens vus par source. Un groupe actif avec gradient nul est une erreur de run, pas un détail.
5. **Manifeste et intégrité.** Chaque shard a un manifeste avec licence, URL, sha256, tokenizer sha256 et nombre de jetons. Un test vérifie que 10 000 jetons décodés sont identiques au texte normalisé de départ (aller-retour) et que les comptes de corpus2 sont exacts.
6. **Bancs de garde inchangés.** `val_full`, `test40`, `test_large`, `test_ext` restent évalués avec le même code et les mêmes phrases. On ajoute des bancs tenus à l'écart pour les nouvelles sources, séparés par page.
7. **Exécution bit-exacte.** La seule accélération autorisée sans changer les bits est l'ordonnancement : cache disque, prélecture, shards, tokenisation hors ligne, reprise. Changer le nombre de threads ou faire une réduction parallèle change l'ordre des additions et donc les bits (mesuré par moteur-ram : sha différents à 4 threads). Pour un run de référence, on reste à **1 thread** ; les tests d'identité comparent les sha256 avant/après l'ajout d'un système d'exécution.
8. **Pas de changement d'architecture caché.** `n_ticks`, `n_steps`, la taille de l'adaptateur, le vocabulaire et `seq_len` ne changent pas dans la référence. Toute variante est un bras séparé avec sa propre mesure.

Ce que le socle actuel ne permet pas sans ces changements : entraîner sur un corpus plus grand que la RAM, reprendre proprement un run long, savoir quelle source a produit chaque lot, exclure les pages d'évaluation, et vérifier que chaque couche apprend. C'est précisément ce qui transformerait un échantillon en entraînement massif.

---

## 3. Architecture — Phase 2 : génération, notation, correction en parallèle

### 3.1 Vue d'ensemble de la boucle

```
                    ┌─────────────────────────────────────────────┐
                    │  Générateur : PULSE + pont v6 + têtes       │
                    │  (couche de génération de texte)            │
                    └───────────────────┬─────────────────────────┘
                                        │ K réponses candidates (K = 4 au départ)
                                        ▼
        ┌──────────────────────────────────────────────────────────────┐
        │  Scoreur externe R(q, a) : logique / texte / Wikipedia       │
        │  + réponse de référence a* (« ce qu'il aurait dû dire »)     │
        └───────────────┬──────────────────────────────┬───────────────┘
                        │ R = 1 (correct)              │ R < 1 (incorrect)
                        ▼                              ▼
        ┌──────────────────────────────┐   ┌──────────────────────────────────┐
        │  Buffer de génération        │   │  1. Couche de notation S(q,a)    │
        │  (q, a correct) → SFT /      │   │     apprend à prédire R          │
        │  préférence positive         │   │  2. Correcteur LSTM              │
        │                              │   │     (q, a, a*) → a_corrigé       │
        │                              │   │  3. JEPA logique                 │
        │                              │   │     état logique derrière (q,a*) │
        │                              │   │  4. Préférence générateur :      │
        │                              │   │     a* > a, / politique R        │
        └──────────────┬───────────────┘   └───────────────┬──────────────────┘
                       │                                   │
                       │      a_corrigé noté à nouveau      │
                       │◄────────── si R(a_corrigé)=1 ─────┘
                       ▼
        ┌──────────────────────────────────────────────────────────────┐
        │  Mise à jour par blocs, avec rejeu Phase 1, ancres, garde    │
        │  et rollback bit à bit si une mesure de garde se dégrade     │
        └──────────────────────────────────────────────────────────────┘
```

Chaque flèche est un vrai calcul sur les vrais poids. Aucune étape n'est un texte écrit à la main simulant une réponse du modèle.

### 3.2 D'où viennent les problèmes de logique et de texte

Deux sources, toutes deux réelles et mesurables :

1. **Le banc existant** `assets/banc_logique_mots.csv` : 524 lignes mesurées (analogie 178, transformation 182, catégorie 63, ordre 45, temps 40, négation 16). Il sert de banc de départ et de comparaison avec SG-JEPA. Il est trop petit pour entraîner seul : il est presque entièrement à garder pour l'évaluation ou à répartir par template.
2. **Un générateur de problèmes à solveur symbolique** (`generer_problemes.py`), qui produit des paires `(question, réponse attendue, preuve, famille, template)` :
   - syllogismes et modus ponens / modus tollens ;
   - transitivité et ordre temporel (« avant », « après », « entre ») ;
   - négation simple et double négation ;
   - quantificateurs (« tous », « certains », « aucun ») et implication ;
   - petites histoires avec référence anaphorique (« il », « elle », « celui-ci ») ;
   - texte à corriger : suppression d'un mot en trop, réorganisation de mots, correction d'accord ou de temps, ajout d'un mot manquant, à partir de phrases propres du corpus domaine public avec un script d'édition connu.

Chaque exemple porte : `question`, `expected_answer`, `proof_steps` (suite d'états symboliques), `rule_family`, `template_id`, `source`, `licence`, `split`. Les templates de test sont disjoints des templates d'entraînement. Le solveur vérifie la réponse et la preuve ; un exemple dont la preuve n'est pas vérifiée est rejeté.

Pour le texte et Wikipédia, on réutilise :

- les phrases du corpus domaine public pour les exercices de correction et de complétion ;
- les 24 questions `questions.csv` et les 48 lignes `sait_pas_sait.csv` (24 `sait`, 24 `ne_sait_pas`) pour la partie « je sais / je ne sais pas / je cherche sur Wikipédia » ;
- le cache et l'API MediaWiki existants pour fournir des pages réelles quand la porte d'ignorance déclenche une recherche.

Les pages Wikipédia servant aux questions d'évaluation sont exclues de la Phase 1 (§2.4). Les benchmarks publics externes ne sont pas nécessaires au premier pilote ; s'ils sont ajoutés plus tard, leur licence et leur traduction/normalisation doivent être vérifiées avant usage.

### 3.3 Notation d'une réponse et « ce qu'il aurait dû dire »

Le score `R(q, a)` est **déterministe et extérieur au modèle**. Il ne dépend pas de la couche de notation, sinon la mesure serait circulaire.

| type de problème | score `R` | « ce qu'il aurait dû dire » `a*` |
|---|---|---|
| logique fermée | 1 si la réponse normalisée est exacte **et** que la preuve est valide ; 0,5 si la conclusion est juste sans preuve valide ; 0 sinon | réponse attendue normalisée + preuve symbolique minimale |
| texte à corriger | 1 si la phrase corrigée normalisée est identique à la référence ; sinon `max(0, 1 − distance_édition(a, a*) / max(longueur(a), longueur(a*)))` | phrase propre de référence + script d'édition (supprimer / déplacer / remplacer / insérer) |
| question Wikipédia avec réponse connue | 1 si la réponse normalisée est exacte (ou contient la réponse attendue de façon vérifiée), 0 sinon ; score partiel par recouvrement de jetons en diagnostic | réponse attendue + page et extrait source |
| question dont la réponse n'est pas dans le corpus / page | 1 si le modèle dit « je ne sais pas » et déclenche la recherche, 0 s'il invente une réponse | « je ne sais pas » + requête de recherche attendue |

Le score est dans [0, 1]. On conserve aussi les diagnostics bruts (distance d'édition, recouvrement, validité de preuve) pour l'analyse. Aucun juge LLM n'est utilisé dans cette conception : il ne serait ni déterministe ni vérifiable ici.

Pour chaque mauvaise réponse, on stocke un triplet réel `(q, a_faux, a*, R, script_édition)` : c'est exactement « ce qu'il aurait dû dire ». Ce triplet alimente la couche de notation (score), le correcteur LSTM (cible) et la génération (préférence / SFT sur `a*`).

### 3.4 Couche JEPA : compréhension logique derrière le texte

**Pourquoi elle a échoué avant.** Le verdict de `freebuff/sg-jepa-causal` est négatif : avec le pooling causal et 3 graines, aucune tâche logique n'est au-dessus du hasard + 2 SE et de `ctrl` + 2 SE, et le bpc n'est pas meilleur que `ctrl` ; le gain précédent venait d'une fuite intra-mot. La cible était un agrégat des états cachés du même petit modèle sur un banc étroit, et la couche n'avait pas de cible logique indépendante.

**Ce qui change dans cette conception.**

- **Cible symbolique indépendante.** Le solveur fournit une suite d'états logiques `s_t` (entités présentes, relations, négations, ordre, valeur de vérité). Un projecteur fixe (matrice orthonormée, sans paramètres) transforme `s_t` en cible `z*_t` de dimension 256. La cible est donc stable, non apprise, sans effondrement de représentation et sans fuite du modèle dans sa propre cible.
- **Entrées.** `s_w` = moyenne causale des états cachés du mot `w` (comme avant) ; `z_w = WordEncoder(s_w)` ; l'action et la gravité viennent de `actions.py` (16 actions + 24 gravités = 40 entrées, déjà codées) via `ActionGravityEncoder` ; le prédicteur GRU 2 couches prend `z_w` et l'action encodée et prédit `z*_{t+1}`.
- **Sorties.** `z_hat_{t+1}` (latent prédit) et, pour la lecture, une tête linéaire `readout(z)` qui prédit la réponse ou les composantes de l'état logique. La lecture force le latent à être utile, pas seulement à minimiser une MSE cosmétique.
- **Pertes.**
  - `L_rollout = moyenne pondérée γ^(k−1) · MSE(z_hat, z*)` (γ = 0,9, code existant `rollout_loss`) ;
  - `L_comp` : composition, inverse, non-commutativité (code existant `composition_loss`, ex. négation puis temps ≠ temps puis négation) ;
  - `L_readout` : CE / BCE sur la réponse logique ou les composantes de l'état ;
  - `L_SIGReg` : régularisation isotrope existante, poids faible, pour éviter l'effondrement des latents.
- **Injection dans le générateur.** On garde l'injection à la frontière de mot, après le dernier jeton du mot, jamais dans ses propres jetons (code existant corrigé et test de causalité bloquant). La porte 48 dimensions part à 0.
- **Mise à jour.** D'abord `JEPA seule` : tronc gelé, tête de lecture et prédicteur entraînés sur les paires symboliques, porte à 0. Ensuite `conjointe` : porte ouverte, petit lr sur le tronc, rejeu Phase 1, cible détachée. Le tronc ne reçoit le gradient JEPA qu'à travers la porte.
- **Critère de réussite (avant de continuer).** 3 graines, même budget, même données pour `ctrl` et `jepa`, test de causalité bloquant `pytest` : au moins une tâche logique tenue à l'écart doit être `> hasard + 2 SE` **et** `≥ ctrl + 2 SE` ; le bpc ne doit pas être dégradé de plus de 1 SE vs `ctrl`. Sinon le verdict reste **échoue** et on ne continue pas comme si la couche marchait.

Compter les paramètres exacts de la couche au moment de l'implémentation ; la version existante mesure 534 720 paramètres pour la couche et 1 140 258 pour l'ensemble avec le socle.

### 3.5 Couche de correction LSTM

**Rôle.** À partir de la question `q` et de la réponse fausse `a`, produire une réponse corrigée `a_corr` en apprenant explicitement les quatre opérations demandées par Timothée : retirer les mots en trop, réorganiser, corriger, ajouter les mots manquants.

**Entrées / sorties.**

- Entrée : jetons BPE de `a` (et de `q` pour le contexte), plus éventuellement l'état caché 48-D du générateur **détaché** (`detach()`), pour ne pas mélanger les gradients.
- Sortie : suite de jetons corrigés de longueur variable + script d'édition (par position : garder, supprimer, remplacer, insérer, déplacer).

**Architecture réelle, réutilisant l'existant.**

- Encodeur : LSTM bidirectionnel à 2 couches, en réutilisant les cellules LSTM et les normalisations de `pulse/e21_layers.py` (`ImprovedLSTM` est déjà dans le socle), adaptées en BiLSTM.
- Décodeur : LSTM avec attention sur l'entrée, mécanisme de copie/pointeur (Pointer-Generator) vers les positions d'entrée ou le vocabulaire BPE, et têtes d'édition.
- Les quatre opérations :
  - **supprimer** : tête binaire par jeton d'entrée (garder / supprimer), perte BCE supervisée par l'alignement ;
  - **réorganiser** : le décodeur pointe vers les positions d'entrée dans l'ordre de sortie ; une tête de déplacement prévoit (début, fin, destination) pour les segments déplacés, perte CE sur les alignements qui contiennent un déplacement ;
  - **corriger** : remplacement d'un jeton par un autre via le vocabulaire (perte CE) ;
  - **ajouter** : émission d'un jeton d'insertion à un emplacement (perte CE avec un symbole `NE_PAS_INSERER` dans l'alphabet du correcteur, pas dans celui du modèle de langue).

L'alphabet du modèle de langue reste 1024. Les symboles d'édition appartiennent au correcteur, pas au tokenizer BPE.

**Pertes.**

```
L_corr = CE(jetons corrigés)
       + λ_del · BCE(supprimer / garder)
       + λ_ins · CE(insérer / ne pas insérer)
       + λ_rem · CE(remplacer)
       + λ_ord · CE(pointeur d'ordre) + λ_move · CE(déplacement)
       + λ_score · (1 − R(a_corr))     (quand R est disponible)
```

**Entraînement en deux temps.**

1. **Phase 1 (auto-supervisé)** : on corrompt des phrases propres du corpus (suppression aléatoire, insertion, substitution, échange de segments) avec un script d'édition connu ; le correcteur apprend à revenir à la phrase propre. C'est un vrai apprentissage, pas une simulation de la Phase 2.
2. **Phase 2 (vraies erreurs)** : sur les réponses fausses du générateur (`R < 1`), la cible est `a*` fournie par le scoreur. On mélange des corruptions synthétiques (rejeu) pour ne pas oublier les quatre opérations.

**Mise à jour sans écraser.** Le correcteur a son propre optimiseur. En Phase 1, le tronc ne reçoit aucun gradient du correcteur. En Phase 2, on peut ajouter un vecteur de retour du correcteur vers le générateur par une porte à zéro, seulement après que le correcteur a atteint son critère sur jeu tenu à l'écart. Sinon, le correcteur reste un module séparé qui fournit des paires corrigées au générateur.

### 3.6 Couche de notation : apprendre quelle réponse vaut quel score

**Entrées.** Question `q` et réponse candidate `a` ; on peut utiliser les états cachés du générateur (moyennés sur la réponse) **détachés**, ou un petit encodeur propre au scoreur. La couche ne voit jamais `a*` à l'inférence.

**Sortie.** Un score prédit `S_phi(q, a) ∈ [0, 1]` (sigmoïde) et éventuellement une incertitude.

**Cibles réelles.** Les scores `R(q, a)` produits par le scoreur externe sur les candidats réellement générés. Pour une question, on a K candidats de scores différents : c'est un classement réel, pas des étiquettes inventées.

**Pertes.**

```
L_score = MSE(S_phi(q,a), R(q,a))
        + λ_pair · moyenne[-log σ((S(q,a_meilleur) − S(q,a_moins_bon)) / τ)]
```

La seconde perte est une perte de classement par paires (Bradley-Terry) : elle apprend surtout l'ordre des réponses. On mesure aussi la calibration (MAE, biais par tranche de score) et la corrélation de rang (Spearman) sur un jeu tenu à l'écart.

**Mise à jour.** Optimiseur séparé ; les états du générateur sont détachés pour que l'apprentissage du scoreur ne modifie pas le générateur. Le scoreur est entraîné **après** qu'on a collecté de vrais candidats et leurs scores `R` (pas en Phase 1). Ensuite, il sert de récompense dense pour la politique, mais il n'est jamais la mesure d'évaluation finale : seule `R` sur jeu tenu à l'écart décide du verdict.

**Critère de réussite.** Sur paires tenues à l'écart : MAE ≤ 0,10, exactitude de classement par paires ≥ 0,75, Spearman ≥ 0,80. Échec si MAE > 0,15 ou classement ≤ 0,55 (proche du hasard) ou si le score est constant. Ces seuils sont des critères de décision, pas des mesures.

### 3.7 Le mécanisme qui pousse le modèle à viser toujours le meilleur score

Il faut être précis : on ne peut pas garantir « toujours le meilleur score ». On peut optimiser l'espérance du score, chercher le meilleur parmi K candidats, et refuser les mises à jour qui dégradent le score externe.

**Les trois leviers, tous réels :**

1. **Supervision sur les bonnes réponses (`R = 1`).** Chaque réponse correcte est envoyée au buffer de génération et donne une perte CE sur `(q, a*)` (SFT), avec rejeu des données Phase 1 pour ne pas oublier le langage.
2. **Apprentissage par préférence / politique.** Pour chaque question, on échantillonne K réponses avec le générateur courant (K = 4 au départ ; top-k ou température), on les note avec `R` (entraînement) et `S` (dense). On calcule un avantage relatif au groupe :
   ```
   A_i = (R(q, a_i) − moyenne_j R(q, a_j)) / (écart-type_j R(q, a_j) + ε)
   L_politique = − moyenne_i [ A_i · log π_θ(a_i | q) ] + β · KL(π_θ || π_ref)
   ```
   C'est une vraie mise à jour de gradient (REINFORCE avec baseline de groupe, proche de GRPO), pas une récompense symbolique. On ajoute une perte de préférence sur les paires `(a*, a_faux)` et `(a_corrigé, a_faux)`.
3. **Porte de sortie et correction.** Si `R(q,a)=1` : la réponse est acceptée et envoyée à la couche de génération (SFT + exemple positif). Si `R(q,a)<1` : elle reçoit un score, entre dans la couche de notation, le correcteur produit `a_corr`, et `a_corr` est noté à nouveau. Si `R(q,a_corr)=1`, `a_corr` est aussi envoyé à la génération. Si non, la paire reste un exemple négatif et est rejouée plus tard.

**Curriculum.** On commence par les problèmes courts et faciles (une seule règle, phrase courte), puis on augmente la longueur et le nombre de règles quand le taux de réponses exactes du niveau courant dépasse un seuil fixé à l'avance (par exemple 0,50). On ne monte pas de niveau si le taux est sous 0,20 : on corrige d'abord les données ou le modèle. Les seuils sont des choix de curriculum, pas des mesures.

**À l'inférence.** `R` n'est pas disponible. On utilise :

- la porte « je ne sais pas » apprise pour décider de répondre ou de chercher sur Wikipédia ;
- le scoreur `S` pour un **best-of-K** (K candidats générés, on garde le mieux noté par `S`) ;
- le correcteur LSTM pour corriger une réponse sous le seuil ;
- une vérification de cohérence (longueur, répétition, présence des mots de la question) comme diagnostics, pas comme score caché.

**Protection contre la triche au score.** La politique pourrait apprendre à tromper `S`. On l'empêche ainsi : (a) `R` externe reste la seule mesure de verdict, sur un jeu tenu à l'écart ; (b) le scoreur est calibré et surveillé (MAE, rang) ; (c) la politique a un KL vers le modèle de référence et un plafond de lr ; (d) toute mise à jour est annulée si `R` externe ou les gardes Phase 1 se dégradent ; (e) `S` n'est pas entraîné sur les réponses de la même étape que celles qui servent à évaluer.

### 3.8 Comment chaque couche est mise à jour sans écraser les autres

| composant | paramètres possédés | pertes qui le mettent à jour | gradients venant d'ailleurs | règles anti-écrasement |
|---|---|---|---|---|
| Générateur (PULSE + pont v6 + tête) | tous les tenseurs du socle et du pont | `L_LM` (Phase 1 + rejeu), `L_politique`, `L_pref`, `L_SFT` | `L_JEPA` via porte, `L_rec` via porte | ancre L2-SP vers le dernier checkpoint accepté, rejeu Phase 1, lr Phase 2 plus faible, KL vers `π_ref`, garde + rollback |
| SG-JEPA | `WordEncoder`, `ActionGravityEncoder`, `GRUPredictor`, `Injector` | `L_rollout`, `L_comp`, `L_readout`, `L_SIGReg` | aucun des autres composants | porte à 0, cibles symboliques fixes, tronc gelé en pré-entraînement, puis gradient seulement via la porte |
| Reconnaissance `KeyBridge` | clés, requête, sortie, porte, tête de tâche | `L_rec` | aucun | porte à 0, optimiseur propre, poids faible en Phase 1 ou gel en Phase 2 |
| Correcteur LSTM | encodeur, décodeur, têtes d'édition | `L_corr` (+ score si disponible) | aucun (états du tronc détachés) | optimiseur séparé, rejeu synthétique, porte de retour à 0 si activée |
| Notation | encodeur propre ou états détachés, tête scalaire | `L_score` | aucun (états détachés) | optimiseur séparé, évaluation de calibration, sortie détachée dans la politique |
| Porte « je ne sais pas » | tête de décision | CE sur `sait_pas_sait` et jeu enrichi mesuré | aucun | seuil calibré sur jeu tenu à l'écart ; ne remplace pas une mesure de réponse |
| AXONE (optionnel) | pont épars + adaptateur de latents + injecteur de retour | `L_LM` + like/dislike/correction | comme le tronc | pont non retenu par défaut (il perd contre `ref_v6`), boucle de retour réutilisée via `VersionStore` |

Règles générales :

1. **Un propriétaire par paramètre.** Aucun module ne modifie les poids d'un autre module en dehors de la rétropropagation explicite de sa perte. Les cibles et les entrées d'un autre module sont détachées (`detach()`).
2. **Portes à zéro.** Un module ajouté ne peut pas changer le modèle initial. Le test de porte à zéro est bloquant avant chaque entraînement.
3. **Phase isolée, puis conjointe.** On entraîne d'abord un composant seul (tronc gelé), on vérifie son critère sur jeu tenu à l'écart, puis on l'ouvre en conjoint avec un petit poids. On ne mélange pas tout dès le premier pas.
4. **Rejeu de Phase 1.** Chaque pas de Phase 2 mélange des lots de texte Phase 1 (par exemple 25 à 50 % des lots, poids à fixer avant le run) pour limiter l'oubli.
5. **Ancres.** L2-SP vers le dernier checkpoint accepté et, si nécessaire, EWC diagonal (code `Sentinel` existant) sur les poids importants du texte.
6. **Garde et rollback.** Après chaque bloc de pas, on mesure les gardes : `val_full`, `test40`, `test_large`, `test_ext`, logique tenue à l'écart, correction tenue à l'écart, calibration du score. Si une garde dépasse la tolérance, on restaure le dernier checkpoint accepté et on vérifie le sha256 au bit près. Le magasin de versions `VersionStore` d'AXONE et `save_state/restore_state` de wiki-couches sont réutilisés.
7. **Un seul entraînement lourd, 1 thread, garde dynamique.** Toute étape lourde vérifie qu'aucun autre processus lourd n'est actif (la garde `heavy_active()` existante est réutilisée). La garde mémoire de `moteur-ram` est appliquée et journalisée.

### 3.9 Flux des gradients en Phase 2

```
                 ┌────────────────────────────────────────────┐
                 │  L_LM (rejeu texte Phase 1)                 │──► tronc + pont + tête
                 │  L_politique + L_pref + L_SFT               │──► tronc + pont + tête
                 └────────────────────────────────────────────┘
                 ┌────────────────────────────────────────────┐
                 │  L_JEPA ──► porte JEPA ──► tronc            │──► JEPA + (tronc via porte)
                 │  L_rec  ──► porte reco ──► tronc            │──► KeyBridge + (tronc via porte)
                 └────────────────────────────────────────────┘
                 ┌────────────────────────────────────────────┐
                 │  L_score : entrées détachées               │──► notation seulement
                 │  L_corr  : entrées détachées               │──► correcteur seulement
                 └────────────────────────────────────────────┘
```

Les composants qui ne doivent pas écraser les autres sont des feuilles : on coupe le graphe avant eux. Les seuls chemins vers le tronc sont les portes à zéro, donc contrôlables et mesurables.

---

## 4. Articulation avec l'existant

| brique existante | ce qui est repris | ce qui est modifié | ce qui n'est pas retenu par défaut |
|---|---|---|---|
| Socle PULSE (`socle-e1`, 605 538 p) | architecture, BPE 1024, `normaliser_texte`, assets, `ref_v6_s0` | ajout des modules et des shards ; aucune modification du forward de référence | — |
| Pont dense v6 (`PulseRefV6`, 642 978 p) | référence de départ ; le pont est entraîné avec le reste | ajout de la journalisation par couche | — |
| AXONE couche (`freebuff/axone-couche`) | idée de porte à zéro, encodeur sémantique, tests de non-régression, table de routage | la boucle like/dislike/correction et `VersionStore` sont réutilisées pour la Phase 2 | pont épars de 15,66 M comme chemin par défaut : il perd contre `ref_v6` sur les 4 bpc ; il reste un bras optionnel |
| AXONE boucle (`freebuff/axone-boucle-mesures`) | `apply_feedback` (like / dislike / correction contrastive), `VersionStore`, vérification, rollback | la correction contrastive est intégrée à la Phase 2 ; le raffinage autonome n'est pas utilisé (échec mesuré) | prompt de raffinage autonome qui dégrade ou ne fait rien |
| SG-JEPA (`freebuff/sg-jepa-causal`) | `WordEncoder`, `ActionGravityEncoder`, `GRUPredictor`, `Injector`, pooling causal, test de causalité bloquant, `actions.py`, `banc_logique_mots.csv` | cible symbolique indépendante, tête de lecture, entraînement sur paires générées, 3 graines ; la porte reste à 0 au départ | l'ancienne cible = états cachés du même modèle, qui n'a pas donné de gain logique |
| Couche Wikipedia (`freebuff/wiki-couches`) | `normaliser_texte`, cache API, `train_page`, `save_state/restore_state`, rollback, rétention, `questions.csv`, `sait_pas_sait.csv` | la Phase 1 utilise le dump comme corpus (hors pages d'évaluation) ; la Phase 2 remplace le seuil 1,5 par une porte « je ne sais pas » apprise | l'entraînement page par page avec remise à l'état de référence n'est pas la Phase 1 massive ; il reste le mécanisme de recherche ciblée après la porte |
| Couche de reconnaissance (`KeyBridge`, `v3_model.py`) | 260 clés apprises, tête de tâche 10 classes, porte à zéro | activée en Phase 1 comme cible auxiliaire réelle (déciles de fréquence) ; absente de `ref_v6`, donc ajoutée | — |
| Moteur de calcul (`moteur-ram`) | formule de garde `min(RAM−3,0 Go, dispo−1,5 Go, 12,0 Go)`, journalisation, test d'identité bit à bit | appliquée à chaque étape ; aucun changement de formule | les moteurs parallèles multi-threads pour les runs de référence (les bits changent) |
| Moteur d'exécution / accélérateur | idée de prélecture et de shards | ajout d'un chargeur `memmap` et d'un thread I/O uniquement | tout ce qui change l'ordre des réductions numériques sans preuve de bit-exactitude |

---

## 5. Découpage en étapes réalisables

Chaque étape est bloquante : on ne passe à la suivante que si le critère de réussite est atteint. Les commandes ci-dessous sont les commandes **à écrire et lancer dans les étapes suivantes** ; dans ce tour de conception, seule la commande de mesure §1.1 a été exécutée. Les durées sont des projections au débit mesuré de 0,454 s/pas (2 255,7 jetons/s), sauf quand une durée réelle du dépôt est citée.

### Étape 0 — Cadre, mesures, garde (fait dans ce tour)

- Commande exécutée : `python agents/systeme-deux-phases/src/mesurer_conception.py`.
- Mesures attendues : `parametres = 605538`, `tenseurs_de_parametres = 46`, `train_jetons_bpe = 4603786`, `val_jetons_bpe = 527089`, débit ~2 256 jetons/s, garde dynamique calculée.
- Réussite : le JSON est écrit, les comptes et paramètres correspondent au dépôt, aucune erreur.
- Échec : écart de paramètres ou de comptes, ou script en erreur.

### Étape 1 — Harnais de non-régression bit-exacte et portes à zéro

- Commande : `python agents/systeme-deux-phases/src/test_zero_gate.py --seed 0 --batch 3601`.
- Mesures attendues : écart maximal des logits `ref_v6` contre modèle étendu avec toutes les portes à 0 = **0,0** (`torch.equal = True`) ; rollback après sauvegarde/restauration : sha256 identique ; les paramètres des nouveaux modules existent et leurs portes sont exactement nulles.
- Réussite : écart 0,0 et rollback identique au bit.
- Échec : tout écart non nul, une porte non nulle, ou un rollback qui change le sha.

### Étape 2 — Shards, manifeste et tokenisation streaming

- Commandes : `python agents/systeme-deux-phases/src/preparer_corpus.py --source corpus2 --out work/shards/corpus2 --shard-tokens 1000000` puis `python agents/systeme-deux-phases/src/verifier_corpus.py --shards work/shards/corpus2`.
- Mesures attendues : `train_jetons = 4 603 786`, `val_jetons = 527 089` (identiques au `.pt` existant) ; aller-retour de décodage identique sur 10 000 jetons ; shard d'environ 6 Mo pour 1 M de jetons ; manifeste avec sha256 et licence.
- Réussite : comptes exacts, aller-retour 100 % identique, lecture sans charger tout le corpus en RAM.
- Échec : un compte diffère, un jeton décodé diffère, ou le script charge tout le tableau en RAM.

### Étape 3 — Phase 1 courte : toutes les couches sur 100 pas

- Commande : `python agents/systeme-deux-phases/src/phase1_train.py --steps 100 --threads 1 --seed 0 --out work/phase1_smoke`.
- Mesures attendues : durée d'environ **45 s** (100 × 0,454 s, projection au débit mesuré), perte finie, norme de gradient > 0 et nombre d'éléments non nuls > 0 pour chaque groupe actif (socle, pont, JEPA, reconnaissance, correcteur si activé) ; pic RSS sous la garde.
- Réussite : tous les groupes actifs ont un gradient non nul, perte finie, aucun échec de garde.
- Échec : un groupe actif a un gradient nul, une perte NaN/infinie, ou la garde tue le processus.

### Étape 4 — Phase 1 de référence sur corpus2 : 2 800 pas

- Commande : `python agents/systeme-deux-phases/src/phase1_train.py --steps 2800 --threads 1 --seed 0 --out work/phase1_ref_s0`.
- Mesures attendues : durée projetée **21,2 min** au débit mesuré (2 800 × 0,454 s) ; la référence historique du socle seul mesure 2 483 à 2 488 s par graine dans le rapport AXONE (temps réel plus lent). `val_bpc_full` et `test40` à comparer à `ref_v6` graine 0 : 1,9095 et 2,1563.
- Réussite : `val_bpc_full ≤ 1,9095 + 0,005 = 1,9145` et `test40 ≤ 2,1563 + 0,010 = 2,1663`, reprise exacte, rollback OK, toutes les couches actives.
- Échec : dégradation au-delà de ces tolérances, ou une couche active n'apprend pas.

### Étape 5 — Première tranche massive : 100 M de jetons

- Commande : `python agents/systeme-deux-phases/src/phase1_train.py --corpus work/shards/frwiki_livres_100m --steps 97656 --threads 1 --seed 0 --out work/phase1_100m` (97 656 pas × 1024 jetons ≈ 100 M de jetons).
- Mesures attendues : durée projetée **12,31 h** au débit mesuré ; shards ~0,60 Go ; reprise toutes les N minutes ; perte sur 1 M de jetons tenus à l'écart en baisse par rapport à l'état initial ; gardes v6 mesurées avant/après.
- Réussite : la perte de validation tenue à l'écart baisse d'au moins **0,10 nat/jeton** par rapport à l'état initial, et aucune garde v6 ne se dégrade de plus de **0,02 bpc** ; aucun dépassement de garde.
- Échec : baisse < 0,03 nat/jeton, garde dégradée > 0,02 bpc, NaN, ou garde mémoire déclenchée.

### Étape 6 — Problèmes et scoreur externe `R` (sans entraînement lourd)

- Commandes : `python agents/systeme-deux-phases/src/generer_problemes.py --seed 0 --n-train 20000 --n-test 2000 --out work/phase2` puis `python agents/systeme-deux-phases/src/verifier_problemes.py --data work/phase2`.
- Mesures attendues : 100 % des exemples générés ont une preuve vérifiée par le solveur ; 0 template partagé entre train et test ; 0 page Wikipédia d'évaluation dans la Phase 1 ; le banc existant de 524 lignes est retrouvé.
- Réussite : 100 % des exemples échantillonnés vérifiés, 0 fuite de template, 0 page d'évaluation dans le corpus.
- Échec : un exemple non vérifié, un template commun, ou une page d'évaluation présente dans les shards.

### Étape 7 — Collecte de candidats et couche de notation

- Commandes : `python agents/systeme-deux-phases/src/collecter_candidats.py --model work/phase1_ref_s0 --seed 0 --k 4 --out work/candidats_p2` puis `python agents/systeme-deux-phases/src/train_notation.py --candidats work/candidats_p2 --steps 2000 --threads 1 --out work/notation_s0`.
- Mesures attendues : K=4 candidats réels par question, scores `R` variés (pas tous 0 ou tous 1) ; sur paires tenues à l'écart, MAE, exactitude de classement, Spearman.
- Réussite : MAE ≤ 0,10, classement par paires ≥ 0,75, Spearman ≥ 0,80.
- Échec : MAE > 0,15, classement ≤ 0,55, score constant, ou pas assez de paires de scores différents.

### Étape 8 — Correcteur LSTM

- Commandes : `python agents/systeme-deux-phases/src/entrainer_correcteur.py --mode synthetique --seed 0 --threads 1 --out work/correcteur_s0` puis `python agents/systeme-deux-phases/src/eval_correcteur.py --model work/correcteur_s0 --split test`.
- Mesures attendues : sur phrases tenues à l'écart, taux de récupération exacte et exactitude de chaque opération (supprimer, réordonner, remplacer, insérer) mesurés séparément ; puis sur vraies réponses fausses : gain de `R` après correction.
- Réussite : récupération exacte ≥ 0,80 et chaque opération ≥ 0,70 ; sur vraies erreurs, +10 points d'exactitude ou +0,20 de score `R` moyen.
- Échec : récupération exacte < 0,50, une opération < 0,50, ou aucune amélioration sur les vraies erreurs.

### Étape 9 — JEPA logique corrigée

- Commande : `python agents/systeme-deux-phases/src/entrainer_jepa.py --arms ctrl,jepa --seeds 0,1,2 --steps 600 --threads 1`.
- Mesures attendues : 3 graines, même budget, test de causalité bloquant OK, porte apprise non nulle ; `ctrl` = 605 538 paramètres, `jepa` = environ 1 140 258 paramètres (534 720 de plus).
- Réussite : au moins une tâche logique tenue à l'écart > hasard + 2 SE **et** ≥ `ctrl` + 2 SE ; bpc non dégradé de plus de 1 SE vs `ctrl`.
- Échec : aucune tâche logique ne dépasse les deux seuils, ou bpc dégradé de plus de 1 SE. Verdict à écrire sans maquillage.

### Étape 10 — Boucle complète Phase 2 et système complet

- Commande : `python agents/systeme-deux-phases/src/phase2_boucle.py --model work/phase1_100m --seed 0 --k 4 --threads 1 --out work/phase2_complet`.
- Mesures attendues : journal par question (candidats, `R`, `S`, correction, décision de porte, mise à jour, garde, rollback) ; comparaison avant/après sur jeu tenu à l'écart ; gardes Phase 1 et Phase 2 ; pic RSS et garde mémoire.
- Réussite : score `R` moyen tenu à l'écart en hausse d'au moins **+0,10** et exactitude en hausse d'au moins **+5 points** par rapport à l'état initial, aucune garde dégradée au-delà des tolérances, 100 % des rollbacks testés identiques au bit, aucune page d'évaluation dans l'entraînement.
- Échec : aucune amélioration mesurable, dégradation d'une garde, rollback non exact, ou sortie de la garde mémoire.

---

## 6. Décisions qui reviennent à Timothée

### Décision 1 — Taille du modèle

Options :

- **A. Garder le socle actuel** (605 538 p, `ref_v6` 642 978 p) pour le pilote Phase 1 + Phase 2. Coût mémoire et temps connus : 0,454 s/pas mesuré, 501,5 Mo de RSS. 77,57 % des paramètres sont dans l'adaptateur.
- **B. Agrandir le modèle** (par exemple adapter plus large, ou ajouter des blocs) avant le run massif. Aucun gain mesuré pour l'instant ; il faudrait une nouvelle référence et un nouveau budget de temps.
- **C. Construire une pile physique de 12 couches**, si « 12 couches » veut dire cela. Le code actuel ne la contient pas ; le coût CPU augmenterait fortement et le run massif deviendrait encore plus long.

**Mon avis motivé : A d'abord.** Le socle n'a pas encore été testé sur une tranche massive ni sur la boucle complète. Changer la taille maintenant mélange deux questions (« est-ce que le système marche ? » et « est-ce que le modèle est assez grand ? »). On décide B ou C après le verdict de l'étape 10, avec des chiffres.

### Décision 2 — Taille du corpus traité d'abord

Options, avec les projections au débit mesuré :

- **A. Corpus2 seul** : 4,6 M jetons, 34,0 min par époque, 27,6 Mo de shards. Ce n'est pas « massif » ; c'est le test de non-régression.
- **B. Tranche de 100 M de jetons** (Wikipédia + livres) : 12,31 h par époque, 0,60 Go de shards. C'est un vrai palier massif, encore compatible avec un run de nuit ou de week-end.
- **C. Wikipédia fr complète** : 3,71 milliards de jetons en projection, 19,1 jours par époque, 22,28 Go de shards, 4,69 h de tokenisation. Le dump compressé fait 7,10 Go. Il faut plusieurs semaines et un stockage serré.

**Mon avis motivé : B d'abord, C seulement après un verdict positif de la Phase 2 et un accord explicite pour plusieurs semaines.** Une tranche de 100 M permet de mesurer réellement si le modèle continue d'apprendre et de faire tourner la boucle complète sans immobiliser le PC pendant un mois. Si Timothée veut un jour « toute Wikipédia », il faut aussi décider de la politique de sélection de la tranche : par exemple un tirage déterministe d'articles par page_id, documenté et reproductible, avec les pages d'évaluation exclues.

### Décision 3 — Temps acceptable par étape

Options :

- **A. Runs courts** (≤ 15 min) uniquement : on reste sur corpus2 et des sous-ensembles ; pas de vraie Phase 1 massive.
- **B. Runs jusqu'à ~15 h** : une tranche de 100 M tient en une nuit ou un week-end, avec reprise automatique. Pas besoin de Timothée pendant le run.
- **C. Runs de plusieurs jours / semaines** : seulement pour Wikipédia complète, avec checkpoints réguliers et reprise.

**Mon avis motivé : B.** Les étapes 0 à 4 tiennent en moins d'une heure ; l'étape 5 (100 M) tient en ~12,31 h projetées. Pour les jours où Timothée n'est pas disponible (lundi, mercredi, vendredi), aucun run ne doit demander sa présence : les lancements et les lectures de verdict se font les autres jours, ou par reprise automatique sans intervention. Un run de 22 jours n'est pas raisonnable sans une décision explicite et un plan de reprise.

### Décision secondaire — Licence et provenance de Wikipédia

Accepter d'utiliser Wikipédia fr sous CC BY-SA 4.0 / GFDL impose de garder l'attribution et de ne pas rediffuser le corpus brut. La question de la licence des poids entraînés sur ce texte n'est pas tranchée ici. Mon avis : commencer par le corpus Gutenberg déjà présent (domaine public) pour le pilote, ajouter Wikipédia ensuite avec manifeste et attribution, et demander un avis juridique avant toute diffusion publique des poids ou d'un modèle dérivé.

---

## 7. Ce qui risque de casser ou de ne pas tenir sur ce PC

1. **Temps de la Wikipédia complète.** 19,1 jours par époque en projection, pour un seul thread. Ce n'est pas un run interactif. Toute promesse de « toute Wikipédia entraînée » sur ce PC sans accepter plusieurs semaines serait fausse.
2. **Disque.** 65,10 Go libres mesurés ; dump compressé 7,10 Go + shards projetés 22,28 Go = 29,38 Go, avant checkpoints et fichiers temporaires. Si l'on extrait tout le XML au lieu de streamer, le disque peut se remplir. Les shards et le dump ne doivent pas être dans le dépôt.
3. **RAM et garde dynamiques.** La garde est passée de 7,37 Go à 4,53 Go pendant nos mesures parce que l'autre run Python prenait de la RAM. Un deuxième entraînement lourd est interdit. La garde peut tuer un run proprement ; il faut une reprise.
4. **Capacité du modèle.** 605 538 paramètres et 77,57 % dans un adaptateur, avec une génération déjà mesurée fausse sur Wikipédia q001 et un raffinage autonome qui échoue. Plus de données peut faire baisser la perte sans produire des réponses justes. La Phase 2 peut échouer même si la Phase 1 réussit.
5. **JEPA encore négative.** La correction de cible et la tête de lecture sont une hypothèse de conception, pas un résultat. Si le critère §3.4 échoue, le verdict doit rester « échoue ».
6. **Correcteur LSTM.** Il peut apprendre parfaitement les corruptions synthétiques et mal généraliser aux vraies erreurs du modèle. C'est pourquoi les critères sont mesurés sur deux jeux séparés.
7. **Triche au score et dérive de politique.** La couche de notation peut être trompée ou se décalibrer. Les garde-fous (R externe, KL, plafond de lr, rollback, calibration) réduisent le risque, ne l'éliminent pas.
8. **Bit-exactitude.** Le streaming et la prélecture peuvent être bit-exacts si l'ordre des calculs ne change pas. Changer le nombre de threads change les bits (mesuré par moteur-ram). Il ne faut pas présenter un entraînement multi-threads comme « identique au bit ».
9. **Compatibilité Windows.** Le module `common.py` de `assemblage-v6` importe `resource`, absent de Python Windows ; un shim existe dans `shims/resource.py`. Le script de mesure de ce tour a construit le modèle directement pour éviter cette dépendance. Utiliser `fork` en multiprocessing peut aussi échouer sur Windows ; les runs de référence restent séquentiels, 1 thread.
10. **Tokenisation et normalisation.** `normaliser_texte` retire les accents et fusionne par exemple « a » et « à », « ou » et « où » ; les chiffres ne sont représentés que par les mots zéro à neuf. Cela peut créer des ambiguïtés en logique et en texte. C'est le tokenizer existant, on ne le change pas sans nouvelle référence ; il faut le documenter dans les résultats.
11. **Contamination des évaluations.** Wikipédia complète contient les pages des questions d'évaluation. Sans exclusion par page, les scores seraient gonflés. Les pages d'évaluation doivent être retirées des shards et l'exclusion vérifiée par sha.
12. **Licences.** Wikipédia est sous CC BY-SA 4.0 / GFDL ; Gutenberg est domaine public aux États-Unis mais pas nécessairement partout ; Wikisource et les encyclopédies historiques sont mixtes. Le manifeste doit porter la licence par source, et le corpus brut ne doit pas être rediffusé.
13. **Petits jeux et 3 graines.** Les seuils à 2 SE sur 3 graines restent fragiles (le rapport SG-JEPA le rappelle). Pour la Phase 2, il faudra au moins 3 graines et idéalement 5 avant de conclure sur un petit écart.
14. **Temps de tokenisation de Wikipédia.** 4,69 h en projection pour 3,71 milliards de jetons ; ce n'est pas gratuit mais c'est faisable hors ligne. Le débit mesuré de 597 523,9 caractères/s a été mesuré sur 200 000 caractères seulement ; il faudra le confirmer sur plusieurs Go.

---

## 8. Livrables de ce tour

- `agents/systeme-deux-phases/CONCEPTION.md` : ce document.
- `agents/systeme-deux-phases/src/mesurer_conception.py` : script de mesure légère réexécutable.
- `agents/systeme-deux-phases/mesures/mesures_conception.json` : mesures machine, modèle, corpus, tokenisation, débit, banc logique.
- `agents/systeme-deux-phases/mesures/mesurer_conception.log` : sortie brute du script.

Aucun entraînement lourd, aucun poids, aucun corpus brut, aucune modification des autres dossiers ou branches n'a été fait dans ce tour. Les seules commandes réseau ont été des requêtes `curl` de taille et de statistiques, sans téléchargement de dump.

### Chiffres réellement mesurés dans ce tour

- Machine : RAM 17,12 Go, disponible 8,87 Go au script, garde dynamique 7,37 Go, disque libre 65,10 Go.
- Socle : 605 538 paramètres, 46 tenseurs, adaptateur 469 722 paramètres (77,57 %), `n_ticks=1`, `n_steps=1`.
- Corpus2 : 33 livres, 14 725 694 caractères, 2 683 049 mots, 4 603 786 jetons d'entraînement, 527 089 jetons de validation.
- Tokenisation : 200 000 caractères → 73 630 jetons en 0,335 s, soit 597 523,9 caractères/s et 219 978,4 jetons/s.
- Entraînement : 0,4540 s/pas en moyenne (0,4671 / 0,4404 / 0,4544), 2 255,7 jetons/s, lot 8 × 128, 1 thread, pic RSS 501,5 Mo.
- Banc logique existant : 524 lignes (analogie 178, transformation 182, catégorie 63, ordre 45, temps 40, négation 16).
- Wikipédia : dump `pages-articles.xml.bz2` 7 097 071 679 octets (7,10 Go), multistream 7 358 421 837 octets ; API : 2 795 229 articles, 1 947 916 404 mots.
- Projet Gutenberg : conditions de domaine public aux États-Unis lues ; 33 livres du corpus2 déjà présents.

### Projections calculées, pas mesurées

- Wikipédia fr : 3 713 435 760 jetons (mot × ratio corpus2), 22,28 Go de shards, 4,69 h de tokenisation, 19,1 jours par époque.
- Tranche 100 M : 12,31 h par époque, 0,60 Go de shards.
- Corpus2 : 34,0 min par époque au débit mesuré.
- 100 pas : 45,4 s ; 2 800 pas : 21,2 min au débit mesuré.

### Décisions à trancher par Timothée

1. **Taille du modèle** : garder 605 538 / 642 978 p pour le pilote (avis : oui), ou agrandir, ou créer une pile physique de 12 couches.
2. **Corpus d'abord** : corpus2, tranche de 100 M de jetons (avis : oui), ou Wikipédia complète (plusieurs semaines).
3. **Temps par étape** : runs ≤ 15 min, jusqu'à ~15 h (avis : oui), ou plusieurs jours/semaines ; et confirmer qu'aucun lancement ni verdict ne demande sa présence lundi, mercredi ou vendredi.
4. **Licence Wikipédia** : accepter CC BY-SA 4.0 / GFDL avec attribution et partage à l'identique, ou commencer uniquement par le domaine public.
