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
| 4 — Phase 1 de référence 2 800 pas | en attente machine libre | code prêt (`--eval-val` et test40) ; run Wikipédia PID 8764 encore actif |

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
- Étape 4 non lancée : le processus Wikipédia `boucle_modele.py` (PID 8764, environ 594 Mo, 347 s de CPU à 16h54) tourne encore. Un seul entraînement lourd à la fois : le run de 2 800 pas (environ 37 min à 0,79 s/pas + validation) attend que la machine soit libre. Le code d'évaluation `val_bpc_full` et `test40` a été ajouté et testé en léger sur le checkpoint du smoke (`test40` sur 40 phrases sans erreur).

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
