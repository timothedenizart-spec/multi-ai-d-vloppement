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
| 40000 | 40000 | 54764.8 | 0.5755 | 1779.4 | 1089.5 | 2.64 | 1.802500 | 2.157289 | 2.026067 | 2.005255 | -0.047321 | reussi |
| 60000 | 60000 | 14600.8 | 0.7121 | 1438.0 | 1089.5 | -1.05 | 1.785133 | 2.149668 | 2.024675 | 2.004795 | -0.024223 | reussi |
| 80000 | 80000 | 12491.9 | 0.6106 | 1677.1 | 1105.9 | 1.54 | 1.786970 | 2.128292 | 1.996663 | 1.976334 | 0.002562 | reussi |
| 97656 | 97656 | 11151.9 | 0.6176 | 1658.1 | 1189.1 | 3.04 | 1.775480 | 2.112467 | 1.996051 | 1.971726 | -0.016027 | reussi |

**Verdict étape 5 : echoue.**

- baisse_val_loss_nat_par_jeton : 3.055063
- baisse_val_loss_min_requise : 0.1
- baisse_val_loss_ok : True
- seuil_partiel_baisse : 0.03
- ecart_gardes_v6_final_moins_baseline_bpc : {'test40_bpc': -0.043841, 'test_large_bpc': 0.06914, 'test_ext_bpc': 0.076249}
- gardes_v6_seuil_degradation_max_bpc : 0.02
- gardes_v6_ok : False
- ecart_gardes_v6_max_par_tranche_bpc : {'test40_bpc': 0.005491, 'test_large_bpc': 0.126313, 'test_ext_bpc': 0.137215}
- tranches_toutes_reussies : True
- garde_memoire_non_depassee : False

Baseline (pas 0) : val_loss=5.531541, val_bpc_full=3.965770, test40=2.1563087673541186, test_large=1.926911423475642, test_ext=1.895476605806751.
Final (pas 97656) : val_loss=2.476477, val_bpc_full=1.775480, test40=2.1124674561772077, test_large=1.9960513204593655, test_ext=1.9717260921349835.

<!-- ETAPE5_AUTO_FIN -->
