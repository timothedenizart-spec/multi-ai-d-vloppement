# Rapport d'exécution — système d'entraînement en deux phases

## Décisions de Timothée (20 décembre 2026, 16h27)

Les quatre décisions de la section 6 de `CONCEPTION.md` sont tranchées. Timothée répond « oui » aux recommandations :

1. **Taille du modèle** : on garde le socle actuel — `PULSE` 605 538 paramètres, référence `ref_v6` 642 978 paramètres — tel quel pour le pilote.
2. **Corpus d'abord** : la tranche de 100 000 000 de jetons, pas Wikipédia complète.
3. **Temps acceptable par étape** : des étapes de quelques heures au maximum. Aucune étape ne demande sa présence un lundi, un mercredi ou un vendredi. Prochaine disponibilité : mardi 22 décembre 2026 (le lundi 21 décembre n'est pas disponible).
4. **Licence Wikipédia** : acceptation de CC BY-SA 4.0 / GFDL, avec attribution et partage à l'identique.

Discipline d'exécution rappelée par Timothée :
- un seul entraînement lourd à la fois, 1 thread, garde dynamique `min(RAM totale − 3,0 Go, RAM libre − 1,5 Go, 12,0 Go)` journalisée ;
- reprise obligatoire à partir d'un checkpoint ou d'un état sur disque, sauvegardes fréquentes, résistance aux coupures brutales ;
- aucun chiffre sans commande exécutée ; verdict honnête ; résultat identique au bit près pour tout accélérateur.

## Journal des étapes

| étape | statut | preuve |
|---|---|---|
| 0 — Cadre et mesures | réussi | `mesures/mesures_conception.json` |
| 1 — Harnais bit-exact et portes à zéro | réussi | `mesures/etape1_zero_gate.json` |
| 2 — Shards, manifeste et tokenisation streaming | réussi | `mesures/etape2_corpus2.json` |
| 3 — Phase 1 courte : 100 pas sur toutes les couches | réussi | `mesures/etape3_smoke.json` |
| 4 — Phase 1 de référence 2 800 pas | réussi | `mesures/etape4_2800pas.json` |
| 5 — Première tranche massive : 100 M de jetons | en cours : tranche 1/5 (20 000 pas) lancée le 20/12 à 18h49 | corpus 100 M vérifié ; identité bit à bit réussie ; lanceur automatique actif |

### Étape 1 — résultat mesuré (20 décembre 2026, 16h33)

Commande exécutée depuis la racine de la branche :
`python agents/systeme-deux-phases/src/test_zero_gate.py --seed 0 --batch 3601`

- Garde mémoire au moment du test : RAM disponible 10,392 Go, garde dynamique **8,892 Go** (1 thread forcé).
- Poids de référence : `ref_v6_s0.pt`, sha256 `e60e59ef0271ee7491a6f7200155675aa86f454a5cb5e3eae20eb0979f765e04`.
- Logits référence contre modèle étendu, toutes portes à 0 : `torch.equal = True`, écart maximal **0,0**, **0** élément différent, sha256 identique `a873eb7cdffa8842ed5d84336b4703aa409ef2e480283499bf9ae2be04d4e4be`.
- Portes : `key.gate = 0.0` (1 paramètre), `jepa_injector.gate` maximal 0,0 (48 paramètres), `unknown.gate = 0.0` (1 paramètre). Toutes exactement nulles.
- Rollback : sha initial `9dabfe2cdf52ba623d33a7d213c12f74bd898df1e1b900b4992cbe9a06d1fd35`, perturbé `8cc357c837d8aeaf364f0c86a0f6d3b19f389c181f27fd20622fae5c72278cb6`, restauré identique au sha initial ; logits encore égaux à la référence après rollback.
- Paramètres : référence 642 978 p ; ajouts 551 956 p (reconnaissance 17 186, JEPA 534 720, porte « je ne sais pas » 50) ; total **1 194 934 p**.
- Durée 0,942 s, pic RSS 390,0 Mo.
- Verdict : **réussi**.

### Étape 3 — résultat mesuré (20 décembre 2026, 16h52)

Commande exécutée depuis la racine de la branche :
`python agents/systeme-deux-phases/src/phase1_train.py --steps 100 --threads 1 --seed 0 --out work/phase1_smoke`

- 100 pas exécutés en 83,323 s, soit **0,7922 s/pas** et **1 292,5 jetons/s** (1 thread, lot 8 × 128). La projection de 45 s était calculée sur le socle seul ; l'ajout de JEPA, de la reconnaissance et de la tokenisation des mots explique l'écart, plus la concurrence de l'autre run Wikipédia actif (processus Python 8764, environ 410 Mo).
- Garde mémoire 8,646 Go au début, 8,507 Go à la fin ; pic RSS 508,1 Mo. Aucune coupure de garde.
- Pertes finales : `L_LM = 3,5950`, `L_rec = 2,1397`, `L_JEPA = 0,006947`, total 3,8097. Toutes finies.
- Groupes actifs, gradient non nul à chaque pas :
  - socle : norme min 0,4638, max 0,5723 ; 570 736 à 573 856 éléments non nuls ;
  - pont v6 : norme min 0,0255, max 0,0609 ; 37 440 éléments non nuls ;
  - JEPA : norme min 0,00226, max 0,0956 ; 507 408 à 519 744 éléments non nuls ;
  - reconnaissance : norme min 0,00478, max 0,00921 ; 14 834 à 17 186 éléments non nuls.
- Portes après 100 pas : `key.gate = 0,02070`, `jepa_injector.gate` maximal 0,04982 (moyenne 0,01882) ; elles se sont ouvertes par le gradient de `L_LM`. `unknown.gate` reste 0,0 (porte non active à cette étape).
- Correcteur LSTM non activé à cette étape (étape 8) ; porte « je ne sais pas » non active (étape 10 / dernières lignes Wikipédia).
- **Avertissement explicite sur la cible JEPA** : la cible utilisée au smoke de l'étape 3 est un **code fixe non appris du mot suivant**, sur le texte. C'est une **cible provisoire de smoke uniquement**. Elle ne mesure pas la compréhension logique et **ne doit jamais être présentée comme la JEPA finale dans un bilan**. Elle est remplacée par la cible issue du solveur logique à l'étape 9. Timothée a accepté ce provisoire le 20 décembre 2026, avec cette réserve écrite.
- Reprise testée à part : run 4 pas puis reprise jusqu'à 8 pas, `reprise = True`, 8 pas exécutés, verdict réussi ; checkpoint atomique écrit tous les 25 pas pour le run de 100 pas.
- Verdict : **réussi** selon les critères de l'étape 3 (groupes actifs non nuls, pertes finies, garde respectée).
- Étape 4 non lancée le 20/12 à 16h54 : le processus Wikipédia `boucle_modele.py` (PID 8764, environ 594 Mo, 347 s de CPU à 16h54) tournait encore. Le lanceur `lancer_quand_libre.py` a attendu la disparition de `boucle_modele.py` et de `lancer_boucle_5.py` (deux contrôles libres à 16:56:31 et 16:56:36), puis a lancé l'étape 4.

### Étape 4 — résultat mesuré (20 décembre 2026, 17h38)

Commande exécutée depuis la racine de la branche après machine libre :
`python agents/systeme-deux-phases/src/phase1_train.py --steps 2800 --threads 1 --seed 0 --out work/phase1_ref_s0`

- Machine libre confirmée : plus aucun processus Python lourd ; garde 8,77 Go au début, 6,61 Go à la fin ; pic RSS 550,4 Mo.
- 2 800 pas exécutés en 2 405,738 s, soit **0,8356 s/pas** et **1 225,4 jetons/s** (1 thread, lot 8 × 128). Durée totale 40,10 min, évaluation comprise.
- Critères de l'étape 4 :
  - `val_bpc_full = 1,898116` ≤ 1,9145 (référence `ref_v6` 1,9095) ; validation sur 4 085 fenêtres, 522 880 jetons, 1 462 816 caractères ;
  - `test40 = 2,143001` bpc ≤ 2,1663 (référence `ref_v6` 2,1563), 40 phrases ;
  - critères OK, **verdict réussi**.
- Pertes finales : `L_LM = 3,3678`, `L_rec = 1,9833`, `L_JEPA = 0,006422`, total 3,5668. Toutes finies.
- Groupes actifs non nuls à chaque pas : socle (norme min 0,4060, 570 160 non nuls min), pont v6 (0,01680, 37 440), JEPA (0,002264, 507 408), reconnaissance (0,004780, 14 834).
- Portes après 2 800 pas : `key.gate = 0,01473`, `jepa_injector.gate` maximal 0,09407 (moyenne 0,04557) ; `unknown.gate = 0,0` (porte toujours inactive à cette étape).
- Avertissement maintenu : la cible JEPA de ces runs est la cible **provisoire de smoke** (code fixe du mot suivant), pas la JEPA logique finale de l'étape 9.
- Verdict : **réussi**.

### Étape 5 — arrêt avant lancement, décision de Timothée

La tranche de 100 000 000 de jetons demande 97 656 pas. Au débit réel mesuré à l'étape 4 (0,8356 s/pas), cela fait **81 601,4 s = 22,67 h** (projection à partir de la mesure), pas 12,31 h. C'est plus que « quelques heures » : l'étape 5 n'est pas lancée sans décision de Timothée. Le corpus de 100 M de jetons n'est pas encore construit (téléchargement du dump Wikipédia 7,10 Go, extraction, tokenisation et shards non lancés). Options à discuter : tranche plus petite (20 000 pas ≈ 4,64 h, 50 000 pas ≈ 11,61 h), accepter un run de 22,67 h qui tourne sans présence, ou découper la tranche en plusieurs runs avec reprise.

### Étape 2 — résultat mesuré (20 décembre 2026, 16h39)

Commandes exécutées depuis la racine de la branche :
`python agents/systeme-deux-phases/src/preparer_corpus.py --source corpus2 --out work/shards/corpus2 --shard-tokens 1000000`
puis `python agents/systeme-deux-phases/src/verifier_corpus.py --shards work/shards/corpus2`.

- Tokenisation streaming par blocs de lignes, 18,531 s, pic RSS 220,4 Mo ; garde 9,120 Go au début, 9,037 Go à la fin.
- Comptes exacts : train **4 603 786** jetons (13 251 160 caractères), val **527 089** jetons (1 474 533 caractères).
- 6 shards : train shards 0 à 4 (1 007 303 / 1 021 741 / 1 016 412 / 1 001 422 / 556 908 jetons), val shard 0 (527 089 jetons). Les shards d'environ 1 M de jetons pèsent 6,0 à 6,13 Mo ; le shard val 3,16 Mo.
- Égalité jeton par jeton et longueur par longueur avec `e10_tok.pt` : **vraie** sur les 5 130 875 jetons.
- Aller-retour sur 10 000 jetons (26 939 caractères) : texte identique au préfixe de `train.txt`, ré-encodage identique. **OK**.
- Lecture en `numpy.memmap` vérifiée ; vérification complète en 0,469 s, pic RSS 289,5 Mo, garde 9,151 Go.
- Reprise testée : une seconde exécution de `preparer_corpus.py` retourne `deja_complet` sans retokeniser.
- Verdict : **réussi**.

### Étape 5 — décision de Timothée et corpus 100 M construit (20 décembre 2026, 18h31)

Décision de Timothée : tranches de **20 000 pas** (~4,64 h au débit mesuré), enchaînées automatiquement avec reprise par checkpoint jusqu'à **97 656 pas** ; même protocole, mêmes données, même graine ; résultat identique au bit près à un run continu (test dédié).

Téléchargement du dump Wikipédia fr :
- URL : `https://dumps.wikimedia.org/frwiki/latest/frwiki-latest-pages-articles.xml.bz2` ; taille exacte **7 097 071 679 octets** (attendue identique), du 20/12 17:43:12 à 18:21:07, **2 274,8 s**, débit moyen **3 119 800,8 octets/s (3,12 Mo/s)**, code de sortie 0.
- sha256 du dump : `91605ff1adeaf965bccc4db74809a40486f255da1a2fb76b0ead32ecbafb6e1a`.
- Disque libre mesuré : **56,937 Go** au début de la construction (après téléchargement), **56,316 Go** après ; shards 606 000 000 octets.

Construction (`python agents/systeme-deux-phases/src/construire_corpus_frwiki.py --out work/shards/frwiki_livres_100m`) :
- **594,592 s** (dont sha256 du dump 39,0 s) ; tokenisation 425,244 s ; écriture shards/index 59,403 s ; ingestion corpus2 1,721 s ; pic RSS 249,4 Mo ; garde 6,664 → 6,582 Go.
- Train : **100 000 000 jetons** exactement, **207 347 808 caractères** = corpus2 livres domaine public 4 603 786 jetons + Wikipédia 95 396 214 jetons.
- Validation tenue à l'écart : **1 000 000 jetons**, 2 012 380 caractères, 122 pages Wikipédia (`page_id % 50 == 0`), disjointes du train.
- **92 shards**, **606 000 000 octets** (6 octets/jeton), manifeste et index d'articles sur disque.
- Pages parcourues : 12 927 ; redirections 1 546 ; hors namespace 250 ; stubs 63 ; **13 pages d'évaluation rencontrées et exclues** (les 24 titres de `questions.csv` sont dans la liste d'exclusion du manifeste, aucune n'est présente dans l'index) ; 97 pages de validation sautées après saturation.
- Articles retenus : 10 836 train + 122 val.
- Licences conservées : Wikipédia GFDL + CC BY-SA 4.0, attribution et partage à l'identique, URL par page dans `articles_index.jsonl` (sha256 `6a886def9ada87bd6826d958f83815c65ff66c6b9994dc99c11706596f06afa7`), modifications décrites ; corpus2 domaine public Gutenberg. Manifeste copié dans `mesures/etape5_corpus_frwiki_livres_100m_manifest.json`.
- Vérification `verifier_corpus_100m.py` : **réussi**, aucune erreur (comptes exacts, sha256/tailles des 92 shards, jetons dans [0,1023], lens > 0, sommes, licences, pages d'évaluation absentes, train/val disjoints, aller-retour de décodage sur 10 000 jetons identique).
- Test d'identité demandé sur le corpus 100 M (200 pas continus contre 2 × 100 pas avec reprise checkpoint) : **réussi** ; même sha `a38a52b45c8967807dddd9986b7173c2a7947413528bcb9e1701777702ebaf04` pour les deux, tenseurs et états d'optimiseurs identiques, journaux 200 pas identiques, écart absolu maximal des pertes **0,0** ; durée totale du test 355,121 s (preuve `mesures/etape5_identite_bits.json`). Test court complémentaire sur corpus2 (20 pas contre 2 × 10) : même sha `a793e5204c167752190bc2c55ce5776c9d3112cb9cdeb9cf027d27e587ed4019`, écart 0,0.
- Optimisation de vitesse sans changement de données : `ShardedCorpus._gather` cherche le shard par dichotomie au lieu de parcourir les 91 shards à chaque fenêtre ; lots vérifiés identiques au bit près sur les pas 0, 1, 10, 100 et 199 avant/après (`mesures/etape5_identite_bits.json`).

Tranches : 20 000, 40 000, 60 000, 80 000, 97 656 pas ; lanceur `lancer_tranches.py` (attend la machine libre, reprend le checkpoint, mesure chaque tranche, met à jour ce rapport, commit/push). Tranche 1 lancée le 20/12 à 18h49 après machine libre et garde 6,977 Go ; évaluation initiale mesurée avant le premier pas : `val_loss = 5,531541` nat/jeton, `val_bpc_full = 3,965770`, `test40 = 2,156309`, `test_large = 1,926911`, `test_ext = 1,895477`.

<!-- ETAPE5_AUTO_DEBUT -->

## Étape 5 — tranches de 20 000 pas (section automatique)

Note : la cible JEPA utilisée ici est la cible provisoire de smoke (code projeté fixe du mot suivant), pas la JEPA finale ; elle sera remplacée par la cible solveur logique à l'étape 9.

| tranche | pas cumulés | durée (s) | s/pas | jetons/s | pic RSS (Mo) | garde min (Go) | val_bpc_full | test40 | test_large | test_ext | écart val_loss | verdict |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 20000 | 20000 | 15768.9 | 0.7656 | 1337.5 | 1089.5 | 2.88 | 1.836426 | 2.161799 | 2.053225 | 2.032691 | -2.970054 | reussi |

<!-- ETAPE5_AUTO_FIN -->

## Accélérateur #2 — levier `paquets` (branche `freebuff/accelerateur-paquets`, 21 décembre 2026)

### Ce qui est fait

- Nouveau levier bit-exact `paquets` (`src/paquets.py`) : les deux boucles
  récurrentes fusionnées (DeltaNet `DeltaLoop`, `GRUPredictorFusion`) sont
  exécutées **par paquet de pas** d'un seul tenant : vues par pas découpées
  une seule fois par `torch.unbind` au lieu d'une tranche ATen par pas et par
  tenseur, sorties et tampons préalloués écrits via leurs vues, accumulateurs
  de gradient locaux au lieu d'un dictionnaire à clés formatées. Mêmes
  opérateurs ATen, mêmes opérandes, même ordre d'accumulation.
- `src/optimisations.py` : `LEVIERS = (delta-ctm, gru-fusion, stats, paquets)`
  à ce tour ; **mis à jour le 21/12** : `tout` = seuls les leviers prouvés
  (`delta-ctm, gru-fusion, stats`), `paquets` et `eval-paquets` s'ajoutent
  explicitement tant que le gain de `paquets` n'est pas prouvé par ABBA.
  `paquets` inclut automatiquement `delta-ctm` et `gru-fusion` (il remplace
  leurs deux nœuds de boucle sans toucher au reste : projections DeltaNet,
  CTM sans copie morte, capture GRUPredictor, stats). `--optimisations
  delta-ctm,gru-fusion,stats` restaure exactement l'ancien chemin ;
  `--optimisations aucune` le chemin d'origine.
- `tests/test_optimisations_paquets.py` : test automatique (banc 3 pas,
  run CLI complet de 3 pas, reprise réelle sur checkpoint 2 pas).
- Mesures brutes : `mesures/accelerateur_paquets/` (`mesures_ab.json`, 5
  paires appariées `ab/`, `test_paquets.json`, `profil_avant.json`,
  `profil_apres.json`).

### Pourquoi ce design (mesuré, pas supposé)

Profil réel (lot 8 × 128, 1 thread, outil `tools/profil_etape.py --profiler`,
2 pas) avant `paquets` : le temps CPU « self » des deux nœuds de boucle
Python était de **125,3 ms/pas** (DeltaLoop 44,2 + 90,3 ms, GRUPredictorFusion
33,3 + 82,8 ms, sur 2 pas), soit ~16–17 % du pas, devant les GEMM qui restent
incompressibles au bit près (adaptateur 48→4842→48, MLP, têtes). Les mesures
« par paquets de lots » proposées en exemple ont été chiffrées : lecture des
lots 0,6 ms/pas, cache RAM des shards déjà testé (+0,03 %), préparation
`word_index` 4,3 ms/pas et cible JEPA 3,3 ms/pas (précalculer un paquet de
lots ne supprime pas ce calcul sur un seul thread). Le poste réellement
récupérable est donc la boucle Python des paquets de pas. Après `paquets`,
le même profil donne **73,0 ms/pas** de self CPU (DeltaLoopPaquet 24,3 +
37,0 ms, GRUPredictorPaquet 25,2 + 59,5 ms : **−42 %**).

Pistes testées et rejetées : `AdamW foreach=True` (mêmes poids et pertes
après 2 pas mais empreinte d'état d'optimiseur différente → refusée, la règle
exige les optimiseurs identiques au bit près) ; parallélisme threads déjà
mesuré comme non bit-exact.

### Identité au bit près (relevée, exécutée)

Test automatique `python agents/systeme-deux-phases/tests/test_optimisations_paquets.py` :
**PASS**, verdict consigné dans `mesures/accelerateur_paquets/test_paquets.json`.

- **Banc 3 pas** (départ pas 1234) avant `delta-ctm,gru-fusion,stats` contre
  `tout` : `model_sha256` `8d3fa66e67a557189b72222cbd474ba690abf43ed3cb416ac368f5139ca124dc`
  identique ; `optimizers_sha256`
  `01474f076c1cb35f582112bf3f7a7be7db04f2d619fb47f54cda6125e0d154d5` identique ;
  `pertes_sha256` `6f8ab204c3db6cd5c8790ff1bccd17e0853c3d8f2d323a33ec2193b57d5e89ba`
  identique ; records complets égaux ; écart max des pertes **0,0**. Les 5
  paires A/B de `mesures_ab.json` ont aussi des SHA modèle/optimiseurs/pertes
  et des records identiques.
- **Run CLI complet `phase1_train.py` de 3 pas** (--fresh, corpus 100 M, seed 0) :
  checkpoint identique (`checkpoint_sha256`
  `907d066fcd2b0089a73587572933bc5ddc41b1be1a0562ad99d67ed8bf76d15c`), états
  d'optimiseurs identiques, journal identique, pertes finales identiques,
  `optimisations = [delta-ctm, gru-fusion, stats, paquets]`, verdict `reussi`.
- **Reprise sur checkpoint réel** (snapshot de `work/phase1_100m/checkpoint.pt`
  au pas 27 600, 2 pas) : modèle identique, optimiseurs identiques, journal
  identique, écart max des pertes **0,0**, `checkpoint_sha256`
  `40ef844db074e88c1d05a77ec030d347ed2b5528fce45604330d93680a402714` identique,
  reprise effective (`pas_faits_dans_processus = 2`), verdict `reussi`.

### Mesure avant/après (même protocole apparié)

Protocole : banc réel `tools/bench_systeme.py`, lot 8 × 128, 1 thread, 3 pas
chronométrés après 2 pas d'échauffement, médiane par run, **5 paires
alternées avant/après** (`--leveaux delta-ctm,gru-fusion,stats` contre `tout`),
machine partagée avec la tranche 2/5 en cours (aucun run lourd lancé, processus
`lancer_tranches.py` et `phase1_train.py` laissés intacts).

| grandeur | avant (`delta-ctm,gru-fusion,stats`) | après (`tout`, avec `paquets`) |
|---|---:|---:|
| temps par pas (médiane des 5 paires) | **0,5828 s/pas** | **0,5552 s/pas** |
| gain médian apparié | — | **0,0247 s/pas** (moyenne 0,0259), ratio médian **1,0445** |
| débit | 1 757,0 jetons/s | 1 844,4 jetons/s |
| pic RSS (max des runs) | 464,6 Mo | 463,4 Mo |

Projections explicites (projection, pas mesure ; le gain est n × le gain médian
apparié 0,0247 s/pas, il diffère donc de la simple différence des médianes,
552 s et 2 695 s) :

| tranche | avant (médiane × n) | après (médiane × n) | gain n × gain apparié |
|---|---:|---:|---:|
| 20 000 pas | 11 656 s | 11 104 s | **494 s ≈ 0,14 h** |
| 97 656 pas | 56 914 s | 54 219 s | **2 412 s ≈ 0,67 h** |

Lecture honnête : **cette estimation de +4,5 % est RETIRÉE** (voir mise à jour
21/12) : sur 5 paires de 3 pas sur machine partagée, 2 paires sur 5 sont plus
lentes après (ratios 0,9787 et 0,9597) et la médiane avant varie de 0,5674 à
0,6313, soit plus que le gain annoncé. Le gain de `paquets` est **non prouvé**
à ce stade ; seul le bit-exact est prouvé.

### Compatibilité

- Les 3 optimisations existantes restent actives par défaut (`tout` =
  `delta-ctm, gru-fusion, stats`) ; `paquets` s'active explicitement et
  s'insère après elles en remplaçant seulement les deux classes de nœuds
  `DeltaLoop` et `GRUPredictorFusion`, restaurées à la fermeture. `paquets`
  seul active automatiquement `delta-ctm` et `gru-fusion`.
- `paquets` seul active automatiquement `delta-ctm` et `gru-fusion`. Test :
  SHA identiques sur 3 pas et 5 paires.
- La tranche 2/5 en cours et les suivantes ne sont pas modifiées : le code
  livré est sur la branche `freebuff/accelerateur-paquets` ; pour que les
  prochaines tranches en profitent, il faudra le fusionner dans
  `freebuff/systeme-deux-phases` (décision de Timothée), puis le défaut `tout`
  s'applique sans changer la commande.

### Ce qui reste à faire / commande de confirmation lourde

Vérifier d'abord qu'aucun `lancer_tranches.py` / `phase1_train.py` ne tourne
(`powershell.exe -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { $_.Name -like '*python*' } | Select-Object ProcessId,CommandLine"`).
Quand la machine est libre, pour confirmer sur 10 pas avec 2 paires :

```bash
cd systeme-deux-phases
python agents/systeme-deux-phases/tools/bench_systeme.py --leveaux "delta-ctm,gru-fusion,stats" --steps 10 --warmup 2 --out mesures/bench_avant.json
python agents/systeme-deux-phases/tools/bench_systeme.py --leveaux "tout" --steps 10 --warmup 2 --out mesures/bench_apres.json
```

Un run complet de tranche de 20 000 pas avec `tout` reste à faire en conditions
réelles quand Timothée décidera de la fusion et d'un redémarrage de tranche.

## Suite du chantier — 21 décembre 2026 : banc ABBA, coût hors entraînement, levier `eval-paquets`

### 1. Verdict sur le levier `paquets` : NON PROUVÉ à ce stade

Le gain de +4,5 % annoncé au tour précédent est **retiré**. Le protocole
(3 pas chronométrés, 5 paires, machine partagée avec la tranche 2/5) est trop
bruité : 2 paires sur 5 sont plus lentes après (ratios 0,9787 et 0,9597) et la
médiane avant varie de 0,5674 à 0,6313. Seule l'identité au bit près est
prouvée (tests PASS, inchangés).

La machine est restée occupée tout ce tour (`lancer_tranches.py` PID 13556 et
`phase1_train.py` PID 6908 encore actifs à chaque contrôle) : **aucune mesure
de temps n'a été lancée**, conformément à la consigne. Par prudence, `tout`
dans `optimisations.py` ne désigne plus que les leviers déjà prouvés
(`delta-ctm, gru-fusion, stats`) ; `paquets` et `eval-paquets` s'ajoutent
explicitement.

Banc ABBA prêt et testé sur son garde-fou (il refuse de démarrer tant qu'un
`lancer_tranches.py` / `phase1_train.py` tourne ; vérifié : refus immédiat,
code 2, aucun run lancé) : `tools/bench_abba.py`. Quand la machine sera libre :

```bash
cd accelerateur-paquets
python agents/systeme-deux-phases/tools/bench_abba.py --blocs 10 --steps 20 --warmup 5 \
  --out-dir agents/systeme-deux-phases/mesures/accelerateur_paquets/abba
```

Protocole : 10 blocs ABBA (40 runs séparés), 20 pas chronométrés après 5 pas
d'échauffement, 1 thread, lot 8 × 128 ; comparaison
`delta-ctm,gru-fusion,stats` contre `delta-ctm,gru-fusion,stats,paquets`, même
pas de départ 1000 (SHA modèle/optimiseurs/pertes vérifiés identiques à chaque
bloc). Le script sort la médiane du gain par bloc, l'IC 95 % bootstrap, le
ratio médian et le nombre de blocs gagnants ; critère de preuve inscrit dans le
code : IC 95 % du gain entièrement > 0 **et** au moins 8 blocs gagnants sur 10.
Sinon le levier est rejeté (retiré du code par défaut). Durée estimée à la
médiane ~0,6 s/pas : 40 × 25 pas ≈ 600 s de calcul + 40 constructions de modèle
≈ 80–120 s, soit ~12 min.

### 2. Coût hors entraînement d'une tranche de 20 000 pas (relevé, sans nouveau run)

Source mesurée : `work/phase1_100m/resultat_20000.json` (tranche 1/5 du
20/12, unité s). Détail enregistré dans
`mesures/accelerateur_paquets/cout_hors_entrainement.json`.

| poste | durée | part de la tranche |
|---|---:|---:|
| pas d'entraînement (20 000) | 15 312,265 s (0,7656 s/pas) | 97,10 % |
| évaluation (avant 146,778 + après 150,900) | 297,678 s | 1,89 % |
| dont validation (2 × ~136 s) | 272,705 s | 1,73 % |
| dont phrases test40 + large + ext (2 × ~12,5 s) | 24,973 s | 0,16 % |
| hors pas hors éval (800 checkpoints toutes les 25 pas + fsync journal par pas + divers) | 158,958 s | 1,01 % |
| **total hors pas** | **456,636 s** | **2,90 %** |

Une tranche suivante réutilise l'évaluation déjà écrite à `slice_start` dans
`evaluations.json` : en régime établi il n'y a qu'**une** évaluation par
tranche (~150,9 s) + le résiduel checkpoints/journal (~159 s), soit ~310 s
(~2,0 % d'une tranche de ~15,5 k s). Les deux gros postes récupérables sont
donc faibles en absolu : l'évaluation (~1 %) et les écritures de checkpoint
(~1 %, non décomposées entre 800 sauvegardes et fsync du journal sans mesure
dédiée).

### 3. Nouveau levier `eval-paquets` : évaluation par paquets, bit-exacte

`src/paquets_eval.py` prépare les lots d'évaluation **par paquets** bornés par
la garde mémoire dynamique (enveloppe ≤ 1/8 de la garde et ≤ 256 Mo) et les
met en cache dans le processus pour les évaluations suivantes : fenêtres de
validation lues par `_gather` et rassemblées en lots de 16, phrases de test
encodées, triées et paddées une fois. L'exécution appelle ensuite **exactement
les mêmes lots, dans le même ordre, avec le même batch 16 et la même
accumulation** (`total_nll += float(nll)` par lot) que `phase1_train`.
Sélection : `--optimisations eval-paquets` (ou ajout dans une liste).

Preuve bit à bit exécutée (test léger, machine partagée) :
`python agents/systeme-deux-phases/tests/test_paquets_eval_bits.py` → **PASS**
(`mesures/accelerateur_paquets/test_eval_paquets.json`) :

- 64 fenêtres de validation : tous les champs identiques (`val_loss =
  5,452749252319336`, `val_bpc_full = 3,9040184207256945`) ;
- test40 complet (40 phrases, `bpc = 2,1563087673541186`) et tranche de 96
  phrases de test_large (`bpc = 1,9991694678453913`) : tous les champs
  identiques (`bpc`, `nll`, `chars`, `tokens`, `top1`) ;
- paquet forcé à 2 lots (plusieurs paquets traversés) et deuxième appel avec
  cache : identiques au bit près ; seuls `duree_s` diffèrent.

Limite honnête : le gain de temps de `eval-paquets` n'est **pas mesuré** et
sera faible, car la validation est dominée par le forward du modèle (4085
fenêtres, ~136 s) et non par la préparation des fenêtres ; le gain réel se
mesurera avec `test_paquets_eval_bits.py --full` + chronométrage quand la
machine sera libre. La preuve bit à bit sur la validation complète
(`--full`, ~2 × 138 s) reste à exécuter machine libre.

### 4. Audit des GEMM restants (dans l'esprit paquets)

- Toutes les projections sur la sequence sont deja un seul appel par tenseur
  (DeltaNet q/k/v/alpha/beta/out_proj sur `(B,L,48)`, CTM, adaptateur et tete
  sur `(B*L,48)`, `in_proj` du GRUPredictor sur `(B,W,256)`).
- Les projections a l'interieur des boucles recurrentes (DeltaNet et cellule
  GRU) dependent du pas precedent : on ne peut pas les regrouper sur le temps
  sans changer l'ordre des operations.
- Test execute sur la projection de sortie par pas du GRUPredictor (empiler
  les `cur` puis un seul `F.linear` au lieu de T appels) : **resultat different
  au bit pres** avec les poids reels et la forme `(8, 65, 128) -> 256`
  (ecart max 1,07e-6 ; identique pour une autre forme M=784, ce qui montre que
  le noyau MKL change selon la taille M). Ce paquet est donc **rejete** : le
  bit-exact impose un appel GEMM par pas.
- Doublon `KeyBridge` (appel complet sur `h` puis sur `h.detach()`) repere :
  le fusionner changerait l'ordre d'accumulation des gradients des parametres
  de `key` entre les deux branches ; gain estime ~3 ms, non fait sans preuve
  d'ordre exact.

### 5. Verification independante (21/12)

Le script `tests/verification_independante_paquets.py` (fourni dans le dossier)
rejoue N = 1, 5 et 20 pas depuis un instantane du checkpoint reel avec
`aucune`, `tout` (3 leviers prouves), `delta-ctm,gru-fusion,stats`, `paquets`
seul et `paquets` brut sans dependances, compare modele, optimiseurs, pertes et
gradients a chaque pas, teste l'activation/desactivation et la reprise CLI.
Premier passage : toutes les identites arithmetiques vraies, mais un controle
d'activation echouait car `Optimisations.leveaux_effectifs` etait un tuple au
lieu d'une liste. Corrige (`list(leveaux)`), relance :
`verdict_identite = PASS`, `activation ok = true`, `reprise_cli ok = true`,
`tout_identique = true` sur N = 1, 5, 20 et les trois variantes de l'option
(resultat dans `mesures/accelerateur_paquets/verification_independante.json`).

Rappel des pistes deja rejetees mesurees (a ne pas refaire) : cache RAM des
shards (+0,03 %), preparation des lots precalculee (cout marginal ~8 ms/pas
sur 1 thread), `AdamW foreach=True` (etat d'optimiseur non identique),
multithread (SHA differents), GEMM empiles ci-dessus (bits differents).

---

## Vérification indépendante (agent vérificateur, 21 décembre 2026)

Section séparée, ajoutée sans réécrire le travail de l'auteur. La branche a
bougé pendant le contrôle : départ sur `148f701`, puis `8063b70` (00:44),
puis `4b79ad3` (00:47). Le passage final a été exécuté sur `4b79ad3`, avec
empreintes SHA256 des six sources (`paquets.py`, `optimisations.py`,
`gru_fusion.py`, `accelerateur.py`, `phase1_train.py`, `paquets_eval.py`)
identiques avant et après le test (`sha256sum -c` OK). Script :
`tests/verification_independante_paquets.py` ; résultat brut :
`mesures/accelerateur_paquets/verification_independante.json`.

### Preuve exécutée — identité au bit près : OUI

Point de départ : instantané du vrai `work/phase1_100m/checkpoint.pt` au pas
29375 (le run lourd réécrit ce fichier toutes les 25 pas ; l'instantané est
stable et identique pour les deux chemins). Lot 8 × 128, 1 thread, même RNG
et mêmes optimiseurs chargés depuis l'instantané.

| cas | pas | modèle SHA | AdamW SHA | pertes SHA | gradients SHA | écart max |
|---|---:|---|---|---|---|---:|
| `aucune` contre `delta-ctm,gru-fusion,stats,paquets` | 1 | égaux | égaux | égaux | égaux | 0,0 |
| idem | 5 | égaux | égaux | égaux | égaux | 0,0 |
| idem | 20 | égaux | égaux | égaux | égaux | 0,0 |
| `aucune` contre `delta-ctm,gru-fusion,stats` | 5 | égaux | égaux | égaux | égaux | 0,0 |
| `aucune` contre `paquets` seul (option) | 5 | égaux | égaux | égaux | égaux | 0,0 |
| `aucune` contre `activer_paquets` brut sans dépendances | 5 | égaux | égaux | égaux | égaux | 0,0 |

- Modèle : tous les tenseurs et buffers du `state_dict` (152 tenseurs),
  SHA256 et écart max 0,0. Optimiseurs : `state_dict` complet des 3 AdamW
  (`trunk`, `jepa`, `reco`), y compris tenseurs d'état (`exp_avg`,
  `exp_avg_sq`, `step`) et `param_groups`, SHA256 et écart max 0,0. Pertes :
  `l_lm`, `l_rec`, `l_jepa`, `total` à chaque pas, SHA256 et écart max 0,0.
  Gradients : tous les paramètres après `backward` et avant clippage, à chaque
  pas, SHA256 et écart max 0,0.
- Reprise CLI réelle (`phase1_train.py`, 2 pas depuis le checkpoint au pas
  29375, checkpoint copié dans un dossier temporaire) : `aucune` contre
  `delta-ctm,gru-fusion,stats,paquets` → journal identique, `model_sha_égal`,
  `optimiseurs_sha_égal`, `checkpoint_sha256` identique, écart max pertes 0,0,
  verdict `reussi`, `optimisations = [delta-ctm, gru-fusion, stats, paquets]`.
- Activation/désactivation : `acc.DeltaLoop` et `gf.GRUPredictorFusion`
  remplacés puis restaurés exactement (mêmes objets de classe), tous les
  `forward` d'instances restaurés, `_orig_forward` absent après fermeture,
  `gp._fusion_active` à faux. `paquets` via l'option donne
  `leveaux_effectifs = ['gru-fusion', 'delta-ctm', 'paquets']` (pas `stats`).
- `--optimisations aucune` : `parser_leveaux` retourne `()`, aucun levier
  installé. `tout` vaut désormais `['delta-ctm','gru-fusion','stats']` et
  n'inclut plus `paquets` depuis `8063b70`.

### Revue de code — risques vérifiés, aucun écart observé

- `src/paquets.py` lignes 43–59 et 106–133 : vues par pas par `torch.unbind`.
  Mêmes vues que les tranches d'origine, même ordre dans les boucles ; validé
  bit à bit sur les 6 cas ci-dessus.
- `src/paquets.py` lignes 69–74 : sorties/états préalloués écrits par
  `copy_` au lieu d'assignations d'index. Mêmes valeurs ; validé.
- `src/paquets.py` lignes 141, 143, 145, 147 : `torch.sum(..., out=...)` dans
  des vues préallouées (`dalpha`, `dDelta`, `dk_outer`, `dbeta`). Aucun
  résidu d'un pas sur l'autre détecté ; validé.
- `src/paquets.py` lignes 321–324 contre `src/gru_fusion.py` ligne 155 :
  l'original recalcule `grad_h_new * z` dans `grad_n = grad_h_new - grad_h_new * z`,
  le paquet réutilise `grad_hz = grad_h_new * z` (et `grad_hp_cell = grad_hz`).
  Multiplication déterministe, donc mêmes bits ; validé sur GRU réel.
- `src/paquets.py` ligne 40 (`ctx.needs_input_grad[0]`) : les états ne sont
  sauvegardés que si `q` exige un gradient. Même limitation que le
  `DeltaLoop` d'origine (`src/accelerateur.py` ligne 60) ; dans ce modèle `q`
  dépend toujours de paramètres entraînés. Risque hérité, pas introduit.
- `src/paquets.py` lignes 385–399 : `activer_paquets` remplace des attributs
  de module globaux (`acc.DeltaLoop`, `gf.GRPredictorFusion`) lus au moment de
  l'appel. Restauration exacte testée. Non réentrant si deux contextes
  s'imbriquent (`activer_gru_predictor` renvoie un no-op si déjà actif).
- `src/optimisations.py` lignes 67–77 : `paquets` insère ses dépendances par
  `insert(0, ...)`, d'où l'ordre effectif `gru-fusion, delta-ctm, paquets`
  (cosmétique : les branches d'activation sont indépendantes). `paquets` seul
  sans delta-ctm/gru-fusion (appel brut) remplace les classes mais ne s'exécute
  jamais, car les forwards d'origine ne les appellent pas : résultat identique
  mais aucun effet.
- `src/optimisations.py` lignes 99–103 : `__enter__` renvoie `self` sans
  activer ; il faut appeler `.activer(model, groups)` avant (c'est ce que fait
  `phase1_train.py`). Piège d'API latent, pas de chemin de production cassé.
- `src/accelerateur.py` lignes 146–155 : `delta_forward_accel` ne délègue à
  `DeltaLoop` que pour les formes déclarées prouvées. Le modèle réel a
  `n_heads=2, d_head=24`, forme valide, donc `paquets` est bien exercé.
- `src/paquets.py` ligne 274 (comme `src/gru_fusion.py` ligne 124) : `grad_c`
  créé sans `device=` (CPU). Machine CPU uniquement, risque CUDA non testé.

### Chiffres des mesures — cohérents avec les JSON, avec une nuance

- Recalcul depuis `mesures/accelerateur_paquets/ab/pair*.json` : médianes
  avant 0,5828 s/pas et après 0,5552 s/pas ; gains appariés
  `[0,0622, -0,0127, 0,0790, -0,0238, 0,0247]` (3 positifs, 2 négatifs),
  gain médian 0,0247, moyenne 0,0259, ratio médian 1,0445 ; RSS max avant
  464,6 Mo / après 463,4 Mo ; tous les SHA modèle/optimiseurs/pertes et les
  records sont égaux dans chaque paire. Tout correspond à `mesures_ab.json`.
- Profil : self CPU 125,3 ms/pas avant (44,2+90,3+33,3+82,8 sur 2 pas) et
  73,0 ms/pas après (24,3+37,0+25,2+59,5 sur 2 pas), soit −41,7 % ; conforme
  aux JSON `profil_avant.json` / `profil_apres.json`.
- Nuance projections : `mesures_ab.json` donne `gain_s = 494,0` pour 20 000
  pas et `2 412,1` pour 97 656 pas, c'est-à-dire `n × gain médian apparié`
  (0,0247), pas `avant − après` (552,0 s et 2 695,3 s). La première version du
  rapport présentait ces gains sans l'expliquer ; `4b79ad3` l'explique
  désormais explicitement (ligne ~218). Les valeurs avant/après, elles,
  correspondent exactement à `médiane × n`.
- Aucune mesure de temps propre n'a été refaite : `phase1_train.py` PID 6908 et
  `lancer_tranches.py` PID 13556 étaient actifs pendant tout le contrôle.
  Le garde-fou `tools/bench_abba.py` a été exécuté : refus immédiat, code 2,
  aucun run lancé. Les durées de mon test (par ex. N=20 : 15,28 s contre
  11,02 s) sont bruitées : `paquets` brut sans accélération donne 3,94 s pour
  N=5 comme la référence 3,93 s, alors que `paquets` actif donne 2,77 s dans
  la même salve. Elles ne prouvent aucun gain.
- Verdict vitesse : **non établi / bruité**. Le rapport lui-même retire
  l'estimation de +4,5 % depuis `8063b70`. Commande à lancer quand la machine
  sera libre :

```bash
cd accelerateur-paquets
python agents/systeme-deux-phases/tools/bench_abba.py --blocs 10 --steps 20 --warmup 5 \
  --out-dir agents/systeme-deux-phases/mesures/accelerateur_paquets/abba
```

### Points qui cassent ou à corriger

1. Aucun écart de résultat trouvé pour `paquets` : identité au bit près
   confirmée sur modèle, état AdamW, pertes, gradients et reprise réelle.
2. `Optimisations.__enter__` n'active rien sans `.activer()` préalable.
3. `paquets` demandé seul active silencieusement `delta-ctm` et `gru-fusion`
   (ordre effectif `gru-fusion, delta-ctm, paquets`).
4. Le worktree de la branche de référence `systeme-deux-phases` est sale :
   fichiers accélérateur non suivis et `phase1_train.py` modifié avec
   `--optimisations` par défaut `tout` (3 leviers). Le processus d'entraînement
   PID 6908 lancé depuis ce worktree sans `--optimisations` tourne donc avec
   `delta-ctm,gru-fusion,stats`, pas avec le chemin nu. Ces 3 leviers sont
   eux-mêmes bit-exacts d'après mon test, mais le worktree n'est pas un état
   « avant optimisations » propre. Je n'y ai rien touché.

---

## Sprint du 21 décembre 2026 (15h50) — machine en fait occupée, preuves bit-exactes `--full`, scripts de mesure prêts

### État réel de la machine (vérifié, contraire à l'annonce « PC libre »)

Au début du sprint, `lancer_tranches.py` (PID 13556) et `phase1_train.py`
(PID 4264, tranche 3/5 : `--slice-start 40000 --slice-tag 60000`, pas 47 800
à 15h52, puis 48 550 à 16h01, (débit observé sur son journal, fin non mesurée) étaient
**actifs et écrivaient le journal chaque seconde**. La tranche a priorité et
ne doit pas être touchée : **aucune mesure de temps ni aucun ratio n'a été
lancé**. Les deux bancs ont été exécutés pour vérifier leur garde-fou et ont
refusé immédiatement (code 2, aucun run) :

- `tools/bench_abba.py --blocs 10 --debut 1 --fin 5 --steps 20 --warmup 5` → refus code 2 (PID 4264, 13556) ;
- `tools/bench_eval_ab.py --passes 3 --windows 512` → refus code 2 (mêmes PID).

### Verdict sur `paquets` : toujours NON PROUVÉ (mesure en attente, pas de rejet)

Le gain de `paquets` reste **non prouvé** faute de mesure propre : le banc
ABBA n'a pas pu tourner. Par conséquent `paquets` reste **hors de `tout`**
(`LEVIERS_PROUVES = delta-ctm, gru-fusion, stats`) et n'est activable
qu'explicitement. Il n'est **pas encore retiré de `LEVIERS`** uniquement pour
que le banc ABBA puisse le désigner ; dès que le banc donnera son verdict,
s'il n'est pas significatif (critère : IC 95 % > 0 **et** ≥ 8 blocs gagnants
sur 10), `paquets` sera retiré de `LEVIERS` et du code par défaut. Je ne
l'annonce ni prouvé ni rejeté avant cette mesure.

### Preuve bit à bit `eval-paquets` sur validation complète : PASS

Commande exécutée (1 thread, machine partagée, contrôle d'identité seulement) :
`python agents/systeme-deux-phases/tests/test_paquets_eval_bits.py --full --out agents/systeme-deux-phases/mesures/accelerateur_paquets/test_eval_paquets_full.json`
→ **PASS** (sortie dans `mesures/accelerateur_paquets/test_eval_paquets_full.json`).

- validation **complète 4 085 fenêtres** : tous les champs identiques
  (`val_loss = 5,5315408319092585`, `val_bpc_full = 3,965770128368323`),
  `champs_differents = []` ; deuxième appel avec cache : identique ;
- test40 complet : identique (`bpc = 2,1563087673541186`) ;
- 96 phrases de test_large : identiques (`bpc = 1,9991694678453913`) ;
- paquet forcé à 2 lots (plusieurs paquets) : identique ; seuls les temps
  diffèrent.

### Scripts prêts pour les mesures dès que la machine est libre

Banc ABBA découpé en deux moitiés de 5 blocs (≤ 10 min chacune) avec
assembleur (critère inchangé : IC 95 % du gain > 0 et ≥ 8 blocs gagnants sur
10 ; identité SHA modèle/optimiseurs/pertes vérifiée à chaque bloc) :

```bash
cd accelerateur-paquets
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python agents/systeme-deux-phases/tools/bench_abba.py --blocs 10 --debut 1 --fin 5 --steps 20 --warmup 5 --out-dir agents/systeme-deux-phases/mesures/accelerateur_paquets/abba
python agents/systeme-deux-phases/tools/bench_abba.py --blocs 10 --debut 6 --fin 10 --steps 20 --warmup 5 --out-dir agents/systeme-deux-phases/mesures/accelerateur_paquets/abba
python agents/systeme-deux-phases/tools/bench_abba.py --blocs 10 --assembler --out-dir agents/systeme-deux-phases/mesures/accelerateur_paquets/abba
```

L'assembleur relit les 40 runs sur disque, vérifie l'identité bits par bloc
et écrit `resume_abba.json` (`gain_median_s_pas`, `intervalle_ic95_gain_s_pas`,
`ratio_median`, `blocs_gagnants`, `verdict`). Testé sur un dossier temporaire
avec des valeurs synthétiques (gain 0,02 s/pas, 10/10 blocs → `PROUVE`) ; le
garde-fou processus a été testé (refus code 2).

Chronométrage `eval-paquets` (3 passages alternés A/B, mêmes données, 1 thread,
batch 16, même garde ; vérifie l'identité bit à bit de toutes les sorties à
chaque passage et s'arrête en erreur sinon) :

```bash
python agents/systeme-deux-phases/tools/bench_eval_ab.py --passes 3 --windows 512 --out agents/systeme-deux-phases/mesures/accelerateur_paquets/eval_ab/resume_eval_ab.json
```

Par défaut : 512 fenêtres de validation (sous-ensemble) + test40 + test_large
+ test_ext complets ; option `--full` pour la validation complète (4085
fenêtres), à découper ou réduire en passages pour rester sous 10 min par
commande. Aucune durée de ce banc n'a été mesurée ce tour. Le script calcule les
durées A et B, le gain médian apparié, le ratio médian A/B et son min–max, et
vérifie la garde mémoire (`--forcer` absent). Il refuse de démarrer tant que
`lancer_tranches.py` / `phase1_train.py` tourne (code 2, testé).

### Autre levier de vitesse supplémentaire

Non exploré ce sprint : sans machine libre, aucun gain ne peut être mesuré
avant/après ni comparé par SHA256 dans des conditions valables. Aucun levier
non mesuré n'a été ajouté. Les pistes déjà rejetées restent celles listées
plus haut (cache RAM shards, préparation précalculée, `AdamW foreach=True`,
multithread, GEMM empilés, doublon `KeyBridge`).

---

## Suite du sprint du 21 décembre 2026 (16h) — candidat `mots`, état réel du worktree `freebuff/systeme-deux-phases`, procédure de banc

### 1. Candidat de levier bit-exact `mots` (opt-in, aucun chiffre de vitesse)

Nouveau candidat `src/mots_fusion.py`, activable par `--optimisations mots`
(ajouté à `LEVIERS`, **hors** `LEVIERS_PROUVES` : `tout` reste
`delta-ctm, gru-fusion, stats`). Il remplace `sgjepa_data.word_index_batch`,
appelé à chaque pas dans `SystemeEtendu.forward` : le texte de chaque ligne et
les longueurs de jetons sont obtenus en un seul parcours de `tok.tokens` (même
chaîne, mêmes longueurs, même repli `encode_with_lengths` si
`sum(lens) != len(text)`), puis les bornes de jetons des mots `[a-z]+` sont
calculées par positions cumulées, sans tuples de spans intermédiaires. La
matrice `word_index` `(B,L)` et `max_w` doivent être identiques.

Preuve d'identité exécutée (1 thread, machine partagée, contrôle seulement) :
`python agents/systeme-deux-phases/tests/test_mots_bits.py`
→ **PASS** (`mesures/accelerateur_paquets/test_mots.json`).

- `word_index_batch` : `torch.equal` vrai et `max_w` égal sur N = 1, 5 et
  20 lots réels (pas 1000 à 1019) ; activation/restauration des références
  dans `sgjepa_data`, `phase1_train` et `systeme_model` vérifiées.
- Entraînement réel (même initialisation `build_extended(seed=0)`, même lot
  8 × 128, même graine, mêmes 3 optimiseurs AdamW), chemin `aucune` contre
  `mots` sur N = 1, 5 et 20 pas (un pas = un lot) : SHA256 des poids, des
  3 optimiseurs, des pertes et des gradients de tous les paramètres à chaque
  pas identiques, écart max des pertes 0,0.

| N pas | poids SHA256 (début) | 3 optimiseurs SHA256 | pertes SHA256 | gradients SHA256 | écart max |
|---|---|---|---|---|---|
| N=1 | `d93252bfcf161289…` | `39117ff0ebc4daa7…` | `7a7bf12c6d4f8855…` | `3a15a82f3595bc11…` | 0.0 |
| N=5 | `dec1c119ba1a18f0…` | `0c78cd815a699f98…` | `cf6a20a163c7c58c…` | `19811630796ff660…` | 0.0 |
| N=20 | `1ccb77fa236acffc…` | `41f0d7f83b536e89…` | `bd01ec1515983535…` | `93b4a455f538c5fe…` | 0.0 |

- Test léger existant relancé : `tests/test_optimisations_paquets.py` →
  **PASS** (`test_paquets.json`, reprise réelle sur snapshot du checkpoint au
  pas 49 325, écart max pertes 0,0, checkpoint SHA identique, `tout` = 3
  leviers prouvés). Seule l'identité est prouvée ; **aucune mesure de temps
  ni aucun ratio n'est annoncé** pour `mots`.

### 2. État réel du worktree `freebuff/systeme-deux-phases` (lu, non modifié)

Constat fait le 21/12 à 16h11, sans toucher au worktree ni au processus :

- Branche locale `freebuff/systeme-deux-phases` : HEAD
  `9bfb92c38824f2056a1791451bc10906a055fc82` (« Etape 5 : tranche 40000/97656
  pas (2/5 tranches) ; mesures et verdict=reussi »), **identique au distant**
  `refs/heads/freebuff/systeme-deux-phases` (`git ls-remote`). La branche locale
  est configurée pour suivre `origin/main` (`[origin/main: ahead 13]`) mais le
  contenu de HEAD est bien celui poussé sur la branche distante.
- Le commit `9bfb92c` ne contient que `RAPPORT.md`,
  `mesures/etape5_tranche_40000pas.json` et `mesures/etape5_tranches.json`.
  **Aucun fichier accélérateur n'est commité sur cette branche** : les sources
  suivies restent les 13 fichiers d'origine (`phase1_train.py`,
  `systeme_*.py`, lanceurs, corpus, tests de base, etc.).
- Le worktree est **sale** (index vide, aucune modification indexée) :
  - modifié non commité : `agents/systeme-deux-phases/src/phase1_train.py`
    (7 lignes ajoutées : import `Optimisations, parser_leveaux`, argument
    `--optimisations` de défaut `tout`, appel `.activer(model, groups)`,
    `.fermer()`, champ `optimisations` dans le résultat) ;
  - non suivis : `src/accelerateur.py`, `src/gru_fusion.py`,
    `src/optimisations.py`, `src/stats_fusion.py` ;
  - ignorés : `src/__pycache__/`, `work/` (checkpoint, journal, résultats de
    tranches — non listés comme non suivis).
- Le `optimisations.py` non suivi de ce worktree a `LEVIERS = (delta-ctm,
  gru-fusion, stats)` et `tout` = ces 3 leviers. Le processus
  `phase1_train.py` en cours (PID 4264, lancé sans `--optimisations`) utilise
  donc le défaut `tout` = **3 leviers**, via ces fichiers non commités, pas le
  chemin nu. Rien n'a été supprimé, déplacé ni commité dans ce worktree.

### 3. Procédure exacte pour lancer le banc dès que la machine est libre

À faire seulement quand **aucun** `lancer_tranches.py` ni `phase1_train.py`
ne tourne (vérifier, ne jamais utiliser `--forcer`) et avec une garde mémoire
suffisante (le banc utilise ~0,5 Go ; vérifier `garde_go > 1,5`) :

```bash
cd accelerateur-paquets
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
powershell.exe -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { $_.Name -like '*python*' } | Select-Object ProcessId,CommandLine"
python -c "import sys; sys.path.insert(0,'agents/systeme-deux-phases/src'); from systeme_common import garde_memoire; print(garde_memoire())"
```

1. **Banc ABBA** (10 blocs, 20 pas chronométrés après 5 d'échauffement, 1
   thread, lot 8 × 128 ; A = `delta-ctm,gru-fusion,stats`, B = les mêmes +
   `paquets` ; chaque moitié dure moins de 10 min ; relancer une moitié
   interrompue écrase ses propres fichiers) :

```bash
python agents/systeme-deux-phases/tools/bench_abba.py --blocs 10 --debut 1 --fin 5 --steps 20 --warmup 5 --out-dir agents/systeme-deux-phases/mesures/accelerateur_paquets/abba
python agents/systeme-deux-phases/tools/bench_abba.py --blocs 10 --debut 6 --fin 10 --steps 20 --warmup 5 --out-dir agents/systeme-deux-phases/mesures/accelerateur_paquets/abba
python agents/systeme-deux-phases/tools/bench_abba.py --blocs 10 --assembler --out-dir agents/systeme-deux-phases/mesures/accelerateur_paquets/abba
```

L'assembleur exige les 40 fichiers `blocNN_POS_A|B.json`, vérifie que
modèle, optimiseurs et pertes ont les mêmes SHA256 dans chaque bloc, puis
écrit `abba/resume_abba.json` avec `gain_median_s_pas`,
`intervalle_ic95_gain_s_pas`, `ratio_median`, `blocs_gagnants`, `verdict`.

2. **Critère de décision (déjà inscrit dans le code)** : `paquets` est
   **PROUVÉ** seulement si la borne basse de l'IC 95 % du gain par bloc est
   **strictement > 0** **et** au moins **8 blocs gagnants sur 10**. Alors
   annoncer le gain médian/ratio mesuré et ajouter `paquets` aux leviers
   prouvés (`LEVIERS_PROUVES`/`tout`). Sinon verdict **NON PROUVÉ / REJETÉ** :
   retirer `paquets` de `LEVIERS` (et de `tout`), le consigner dans ce rapport
   sans chiffre de vitesse inventé. Aucun run n'est à refaire avec `--forcer`.

3. **Chrono `eval-paquets`** (sans `paquets`, peut être lancé dans la même
   fenêtre libre ; 3 passages alternés A/B, 512 fenêtres de validation + tous
   les jeux de phrases, 1 thread, même garde ; vérifie l'identité bit à bit de
   toutes les sorties et s'arrête en erreur sinon) :

```bash
python agents/systeme-deux-phases/tools/bench_eval_ab.py --passes 3 --windows 512 --out agents/systeme-deux-phases/mesures/accelerateur_paquets/eval_ab/resume_eval_ab.json
```

Sortie : durées A et B, gain médian apparié, ratio médian A/B et min–max,
`val_et_phrases_identiques`, gardes mémoire et RSS max. `--full` existe pour
la validation complète (4085 fenêtres), à découper pour rester sous 10 min par
commande. Ne garder `eval-paquets` que si son gain est mesuré positif et que
l'identité bits reste vraie.

---

## Suite du sprint du 21 décembre 2026 (16h20) — sources de la tranche 3 figées, script unique de mesures, pas supplémentaire `mots`

### 1. Sources réellement utilisées par la tranche 3/5 figées (branche dédiée)

Branche dédiée `freebuff/accelerateur-dans-tranches` (poussée, commit
`9ec8cd3a9eb43c750fe6ee8ff6bcda8432b893d7`), dossier
`agents/systeme-deux-phases/sources_figees/tranche_60000/` :

- 5 fichiers copiés octet pour octet depuis le worktree
  `freebuff/systeme-deux-phases` (commit `9bfb92c`, branche locale et distante)
  sans aucune modification, renommage ni suppression dans ce worktree :
  `phase1_train.py`, `accelerateur.py`, `gru_fusion.py`, `optimisations.py`,
  `stats_fusion.py` ;
- `SHA256SUMS.txt` et `README.md` court indiquant le commit de tranche
  (`9bfb92c`), la tranche 3/5 (`--slice-start 40000 --slice-tag 60000`,
  PID 4264 lancé le 21/12 à 14h30:39 par PID 13556, sans `--optimisations`,
  défaut `tout` = `delta-ctm, gru-fusion, stats`) et les empreintes ;
- SHA256 source avant copie = SHA256 copie = SHA256 source après copie :
  `phase1_train.py` `cddc773c1b3ff651d7a66ba708fa64f69abd77a4afeb87c0deecc71b2b8e97b6`,
  `accelerateur.py` `a784d0b171bb240a1fdb68dae77cf96fb6329a9d97da8583039dada66b6f7281`,
  `gru_fusion.py` `eb9c3a4c57184db1861a447d587bcdcf78e70ae09492e7d50977db8919702b35`,
  `optimisations.py` `4655aa2211cbda01c5688a9f2b51a01e4a7c69700d13a21462789e668efc82e6`,
  `stats_fusion.py` `da777e6d53b90556d625a0d3f7dbc509135de6b0a4f443b93fda620b707a476f`
  (`sha256sum -c SHA256SUMS.txt` OK dans le dossier figé).
- Rappel : ces 5 fichiers n'étaient pas commités sur
  `freebuff/systeme-deux-phases` (`phase1_train.py` modifié non commité + 4
  fichiers non suivis au moment de la copie) ; ils le sont maintenant sur la
  branche dédiée, pas sur la branche d'entraînement.

### 2. Script unique pour lancer toutes les mesures machine libre

`tools/lancer_mesures_sprint.py` (1 thread `OMP_NUM_THREADS=1`,
`MKL_NUM_THREADS=1`) enchaîne :

1. contrôle des processus (`lancer_tranches.py` / `phase1_train.py`) et garde
   mémoire (refus code 2, aucun fichier écrit, si l'un tourne ou si la garde
   est < 1,5 Go) — testé pendant la tranche : refus code 2, aucun fichier de
   décision créé ;
2. banc ABBA en deux moitiés de 5 blocs (`--blocs 10 --debut 1 --fin 5` puis
   `--debut 6 --fin 10`, 20 pas + 5 d'échauffement) puis assembleur ;
3. chrono `bench_eval_ab.py --passes 3 --windows 512` ;
4. `mesures/accelerateur_paquets/sprint_mesures/decision.json` et
   `decision.txt` selon le critère fixe : **IC 95 % du gain par bloc
   strictement > 0 ET au moins 8 blocs gagnants sur 10**. Si prouvé :
   `verdict = PROUVE`, décision « ajouter `paquets` aux leviers prouvés
   (`LEVIERS_PROUVES`/`tout`) et annoncer le gain mesuré » ; sinon
   `verdict = REJETE_NON_PROUVE`, décision « retirer `paquets` de `LEVIERS`
   (et de `tout`), le garder hors des leviers prouvés ». La logique
   `decider_paquets` a été testée hors mesure sur trois cas synthétiques
   (IC>0 + 8/10 → PROUVE ; IC bas ≤ 0 → REJETE ; 7/10 → REJETE).

Commande exacte à lancer quand la machine est libre (fin de tranche 3) :

```bash
cd accelerateur-paquets
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python agents/systeme-deux-phases/tools/lancer_mesures_sprint.py
```

Sorties : `abba/resume_abba.json`, `eval_ab/resume_eval_ab.json`,
`sprint_mesures/decision.json` et `decision.txt`. Les commandes détaillées
moitié par moitié restent disponibles dans la section précédente.

### 3. Vérification `mots` sur un pas supplémentaire (pas 1020)

`tests/test_mots_bits.py` relancé avec le pas isolé 1020 (hors de la plage
1000..1019) : **PASS** (`mesures/accelerateur_paquets/test_mots.json`,
section `pas_supplementaire`). Poids, 3 optimiseurs, pertes et gradients
identiques au bit près, écart max des pertes 0,0 :
- poids `8d6e23f734046898f209e114885420a08fc8979a2ce61265f85b79d7047d3c2e`
- 3 optimiseurs `bdf5fae7f4aba7d67210ac3a3b513b8487a2c9c653b7f835b17b12223abb602e`
- pertes `67b6697aac8662765e37e1940bbca4e8d236e2634bf936ebebbd087af829099f`
- gradients `6000e1bf87b7806b90c39a6700f916c7926e26992c06c7521e9f3c7c638427da`

Aucun ratio de vitesse ni durée n'est mesuré ou annoncé ce tour ; `mots` et
`eval-paquets` restent hors de `tout`, `paquets` reste non prouvé en attente
du script ci-dessus.

---

## Suite du sprint du 21 décembre 2026 (16h30) — branche d'intégration, vérification propre, ordre après la tranche 3

### 1. Branche d'intégration `freebuff/accelerateur-integre`

- Créée depuis le commit de tranche `9bfb92c` (`freebuff/systeme-deux-phases`)
  et poussée sur `origin/freebuff/accelerateur-integre`, HEAD
  `989e7a95e87d93ddf4004fd5c5e0937a867a77d4`.
- Elle ajoute les 5 sources figées dans `agents/systeme-deux-phases/src/`
  (`phase1_train.py`, `accelerateur.py`, `gru_fusion.py`, `optimisations.py`,
  `stats_fusion.py`). **Aucun push n'a été fait sur
  `freebuff/systeme-deux-phases`** et son worktree n'a pas été touché (même
  état sale : `phase1_train.py` modifié non commité + 4 fichiers non suivis,
  SHA source inchangés à 16h29).
- Point corrigé avant de conclure : `core.autocrlf=true` avait normalisé les
  fins de ligne de `accelerateur.py` (fichier source CRLF, 20 880 octets) au
  premier commit, donnant un blob différent (20 352 octets). Ajout de
  `.gitattributes` (`-text`) et des octets exacts :
  - `freebuff/accelerateur-dans-tranches` : commit correctif
    `6a93af84c307634dbfa577df149b033fd64cc148` (après `9ec8cd3`) ;
  - `freebuff/accelerateur-integre` : commit correctif
    `989e7a9` (après `e6844f6`), avec `src/.gitattributes` pour les 5 fichiers.
- Vérification finale des blobs (`git cat-file blob` = SHA256 source live) :
  `phase1_train.py` `cddc773c…`, `accelerateur.py` `a784d0b1…`,
  `gru_fusion.py` `eb9c3a4c…`, `optimisations.py` `4655aa22…`,
  `stats_fusion.py` `da777e6d…` : **les 5 sont OK octet pour octet** sur les
  deux branches.

### 2. Vérification des 5 fichiers dans un répertoire propre — résultats honnêtes

Répertoire propre : archive de `freebuff/accelerateur-paquets` (tests et
modules `paquets.py`, `paquets_eval.py`, `mots_fusion.py` présents) avec les
5 fichiers écrasés par ceux de `freebuff/accelerateur-integre` (SHA vérifiés
identiques ci-dessus). 1 thread, exécuté pendant la tranche 3, sans mesure de
temps.

- `tests/test_paquets_eval_bits.py` (mode léger) : code de sortie **0**,
  `verdict = PASS`, mêmes valeurs (`val_loss = 5,452749252319336`,
  `test40_bpc = 2,1563087673541186`, `test_large_part_bpc = 1,9991694678453913`).
  **Mais ce PASS n'est pas probant** : l'`optimisations.py` figé a
  `LEVIERS = (delta-ctm, gru-fusion, stats)` et aucune branche
  `eval-paquets` dans `Optimisations.activer` ; le levier n'est donc pas
  activé et le test compare le chemin d'origine à lui-même.
- `tests/test_mots_bits.py` : **ÉCHEC** (code 1) —
  `ImportError: cannot import name 'LEVIERS_PROUVES' from 'optimisations'`.
  Le `optimisations.py` figé ne connaît ni `LEVIERS_PROUVES`, ni `mots`, ni
  `eval-paquets`.
- Sur `freebuff/accelerateur-integre` seul (sans overlay), il **manque**
  aussi `tests/`, `src/paquets.py`, `src/paquets_eval.py` et
  `src/mots_fusion.py` : les deux tests ne peuvent pas y être importés.
- Conclusion : les 5 fichiers figés sont le code exact de la tranche 3
  (3 leviers prouvés) ; ils ne suffisent pas aux leviers `eval-paquets` et
  `mots` ajoutés après. Pour utiliser ces leviers, il faudra fusionner aussi
  la branche `freebuff/accelerateur-paquets` (décision ultérieure).

### 3. Ordre exact des opérations après la fin de la tranche 3

1. **Figer la tranche 3** : laisser `lancer_tranches.py` terminer la tranche
   60 000 et écrire son résultat/commit ; vérifier sans modifier son worktree
   que `tranche_60000` est terminée (journal, checkpoint, `resultat_60000.json`,
   commit de tranche). Les sources de la tranche 3 sont déjà figées
   (`freebuff/accelerateur-dans-tranches`, `6a93af8`) et reportées sur
   `freebuff/accelerateur-integre` (`989e7a9`).
2. **Rendre la branche de tranche propre** : après la tranche 3 seulement,
   appliquer/pousser `freebuff/accelerateur-integre` sur
   `freebuff/systeme-deux-phases` (ou fusionner son commit `989e7a9`), pour
   que `freebuff/systeme-deux-phases` contienne les 5 sources sans fichiers
   non suivis ni `phase1_train.py` modifié. Ne rien pousser avant la fin de
   la tranche 3.
3. **Lancer les mesures machine libre** (aucun `lancer_tranches.py` /
   `phase1_train.py` actif, garde > 1,5 Go) :

```bash
cd accelerateur-paquets
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python agents/systeme-deux-phases/tools/lancer_mesures_sprint.py
```

   Le script refuse de démarrer si un entraînement tourne, enchaîne ABBA
   (2 moitiés de 5 blocs + assembleur), le chrono `bench_eval_ab.py`, puis
   écrit `mesures/accelerateur_paquets/sprint_mesures/decision.json` et
   `decision.txt`.
4. **Lire `decision.json`** : champs `paquets.verdict`, `intervalle_ic95_gain_s_pas`,
   `blocs_gagnants`, `blocs_total`, `decision`, ainsi que
   `eval_paquets.val_et_phrases_identiques` et
   `eval_paquets.ratio_A_sur_B_median`.
5. **Appliquer la décision** :
   - si `verdict == "PROUVE"` (IC 95 % du gain > 0 **et** ≥ 8 blocs gagnants
     sur 10) : annoncer le gain mesuré et ajouter `paquets` aux leviers
     prouvés (`LEVIERS_PROUVES` et donc `tout`) sur
     `freebuff/accelerateur-paquets` ; commit/push ;
   - si `verdict == "REJETE_NON_PROUVE"` : retirer `paquets` de `LEVIERS`
     (et le garder hors de `tout`), mettre à jour le rapport et les tests en
     conséquence ; commit/push ;
   - `eval-paquets` et `mots` restent hors de `tout` tant qu'aucun gain
     n'est mesuré ; `eval-paquets` ne se garde que si son ratio mesuré est
     positif et l'identité bits vraie.

---

## Suite du sprint du 21 décembre 2026 (16h40) — branche `freebuff/accelerateur-integre` complétée et validée

- Branche `freebuff/accelerateur-integre`, HEAD
  `9b70a6a` (poussée) : ajoute depuis `freebuff/accelerateur-paquets`
  `src/paquets.py`, `src/paquets_eval.py`, `src/mots_fusion.py`, `tests/`
  (4 fichiers), `tools/` (8 fichiers, dont `valider_integration.py`) ; étend
  `src/optimisations.py` avec `LEVIERS_PROUVES = (delta-ctm, gru-fusion,
  stats)` et les leviers optionnels `paquets`, `eval-paquets`, `mots` ;
  `tout` reste les 3 leviers prouvés. La copie figée de référence des 5
  sources de la tranche 3 est conservée dans `sources_figees/tranche_60000/`
  (SHA256 vérifiés, inchangée) ; dans `src/`, 4 des 5 sources restent
  identiques octet pour octet (`phase1_train.py`, `accelerateur.py`,
  `gru_fusion.py`, `stats_fusion.py`) et `optimisations.py` est la version
  étendue demandée (même comportement pour les 3 leviers de la tranche,
  appels d'activation inchangés dans le même ordre).
- `README.md` de la branche complété : rôle de chaque fichier ajouté et
  commande unique de validation
  (`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python agents/systeme-deux-phases/tools/valider_integration.py`).
- Validation exécutée dans un répertoire propre extrait de la branche
  (`git archive`), 1 thread, sans mesure de temps : les 3 tests sont **PASS** —
  `test_paquets_eval_bits.py` léger (`val_loss = 5,452749252319336`,
  `test40_bpc = 2,1563087673541186`, `test_large_part_bpc = 1,9991694678453913`),
  `test_mots_bits.py` (N = 1, 5, 20 pas + pas 1020, écart max pertes 0,0),
  `test_optimisations_paquets.py` (banc 3 pas, CLI 3 pas, reprise sur snapshot
  réel au pas 51 250, écart max pertes 0,0) ; `parser_leveaux("tout")` donne
  bien `delta-ctm, gru-fusion, stats`.
- Aucun temps ni ratio mesuré ; `paquets`, `eval-paquets` et `mots` restent
  hors de `tout` tant que leur vitesse n'est pas prouvée. La tranche 3 tourne
  toujours (pas 51 310/60 000 à 16h37).
