# Boucle AXONE — P.U.L.S.E. <-> AXONE, like/dislike, distillation, verification, correction

Date : 18 decembre 2026. Branche : `freebuff/axone-boucle` (creee depuis
`origin/freebuff/axone-couche`, commit `ce25a71`). Dossier : `agents/axone-boucle/`.

**Aucun entrainement lourd n'a ete lance et aucun chiffre n'est encore mesure.**
Ce rapport decrit le code ecrit, les tests unitaires (jouets, calcul leger) et ce qui
reste a mesurer. Le plan (`etape-apres-sg-jepa-axone.md`) prevoit 4 agents A–D.

## 1. Ce qui est code

| fichier | role |
|---|---|
| `src/predifinies.py` | reponses predefinies AXONE extraites de `axone_ref/corpus.ts` (72 experts, 305 lecons), split etanche train/test, controle 8-grammes, sha256 |
| `src/couches.py` | couches de liaison P.U.L.S.E. <-> AXONE : adaptateur de latents 256-D -> 48-D, injecteur de retour like/dislike/correction, routeur d'experts par cosinus sur les 72 centroides, enveloppe `PulseAxoneBoucle` (pont v6 + portes a zero) |
| `src/feedback.py` | like (renforce), dislike (penalise), correction (entraine sur la bonne reponse) ; mesure avant/apres de la probabilite ; `VersionStore` avec rollback verifie au bit |
| `src/distillation.py` | distillation sur reponse texte et sur distribution (KL), budget egal ; variante distribution refusee sans logits enseignant |
| `src/verification.py` | couche de verification (reponse attendue, second passage, confiance), raffinage seulement si erreur, taux de fausses alarmes et d'erreurs detectees |
| `src/boucle.py` | boucle complete : question -> reponse -> verification -> (raffinage si erreur) -> like/dislike -> correction -> entrainement -> nouvelle version -> remesure sur banc fige ; journal JSONL |
| `src/run_axone_boucle.py` | point d'entree avec preflight bloquant (banque etanche, poids v6, aucun autre entrainement lourd) |
| `src/common.py`, `src/model_v6.py`, `src/axone_hash.py` | chemins, chargement des poids v6 (d), evaluation des bancs, hachage AXONE (copie exacte) |
| `vendor/socle_e1/pulse/` | socle P.U.L.S.E. copie de `freebuff/axone-couche` |
| `tests/test_axone_boucle.py` | 8 tests unitaires sans reseau, calcul leger (socle jouet 605k params) |
| `briefs/agent_A_brief.md` ... `agent_D_brief.md` | briefs des agents A (branchement), B (distillation + like/dislike), C (verification + correction), D (verification independante) |

## 2. Points de conception et limites honnetes

- **Portes a zero** : adaptateur de latents et injecteur de retour ont une porte
  vectorielle initialisee a 0. Verifie par test : logits identiques au bit avec ou sans
  signal/retour. Apres un pas, le gradient atteint les deux portes et elles bougent.
- **Reponses predefinies** : la banque vient de `corpus.ts` (le code AXONE dit lui-meme
  que ce sont des documents d'entrainement, pas des reponses parfaites). Elle est petite
  (305 lecons ecrites a la main). Le split separe les lecons de base (entrainement) des
  lecons supplementaires (test), et deplace en entrainement toute lecon de test qui
  partage un 8-gramme avec l'entrainement.
- **Distillation sur distribution** : AXONE fournit du texte en vocabulaire mots (1723),
  pas des logits alignes sur le vocabulaire BPE 1024 de P.U.L.S.E. La variante
  `distribution` exige un fournisseur de logits enseignant ; sans lui, elle retourne
  `available: false` avec la raison. Aucune simulation.
- **Like / dislike** : ce sont de vrais pas de gradient (like = descente sur la CE de la
  reponse approuvee, dislike = montee sur celle de la reponse rejetee). L'effet
  `delta_prob` est mesure avant/apres.
- **Correction humaine** : entrainement sur (question, bonne reponse), version sauvegardee,
  rollback possible au bit.
- **Verification** : sans signal (pas de reponse attendue, pas de second passage, pas de
  confiance), la verification ne conclut pas et ne raffine pas.

## 3. Tests executes

`python tests/test_axone_boucle.py` -> `mesures/tests.json` : **10/10 OK**
(banque etanche, routeur, portes a zero bit-exactes, portes entrainables, like/dislike/
correction + versions + rollback, distillation texte et distribution, verification,
boucle complete, chargement des vrais poids v6 graine 0, normalisation du texte et
encodage reel de phrases avec majuscules et accents).

Corrections apres la verification independante (`freebuff/axone-boucle-verif`) :
- `common.load_boucle_model` charge en `strict=False` et n'accepte que les cles manquantes
  de liaison (`latent.*`, `feedback.*`), qui restent a zero ;
- `common.sanitize_for_socle` (accents retires par NFD, minuscules, œ/æ -> oe/ae,
  caracteres hors alphabet remplaces) est applique avant tout encodage (`encode_socle`).
Verdict apres correction : reussi (10/10 controles de l'agent D).

## 4. Reste a faire (agents)

- Agent A : executer la banque, valider le routage et le cout des couches sur le vrai modele.
- Agent B : mesures a budget egal texte vs distribution (3 graines), effet like/dislike,
  retention.
- Agent C : mesures de detection d'erreur, fausses alarmes, gain apres raffinage,
  correction humaine versionnee.
- Agent D : verification independante a l'aveugle sur `freebuff/axone-boucle-verif`.
- Push : branche poussee sur GitHub (sans poids ni `__pycache__`).

## 5. Commandes

```bash
cd agents/axone-boucle
python src/predifinies.py                 # construit la banque etanche (aucun gradient)
python tests/test_axone_boucle.py         # 8 tests unitaires, calcul leger
python src/run_axone_boucle.py --seed 0 --limit 5   # boucle reelle (calcul lourd, a lancer seul)
```

## 6. Mesures reelles des agents B et C sur le vrai socle v6

Date : 19 decembre 2026. Branche : `freebuff/axone-boucle-mesures` (depuis
`freebuff/axone-boucle`, commit `9683ae9`). Poids : `ref_v6_s{0,1,2}.pt` (socle v6 +
pont MLP 384, 684 418 parametres dont 41 440 de liaison), tokenizer BPE 1024
(`assets/e10_bpe1024.json` + `e10_bpe1024_oov.json`). Banque `predifinies.py` :
305 lecons, 289 train / 16 test, 8-grammes partages = 0, sha256
`3fdb452f3189...`. 1 thread, pic RSS 0,38 Go. Aucun autre entrainement lourd touche.
Reglages (defauts du code et du brief B) : AdamW, lr = 1e-3, steps = 1, weight = 1.0,
clip 1.0. Script : `src/mesurer_reelles.py`. Resultats bruts par graine :
`mesures/mesures_reelles.json` (89 Ko, sans poids).

Commande executee :

```bash
cd agents/axone-boucle
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 \
  python src/mesurer_reelles.py --seeds 0,1,2 --lr 0.001 --steps 1 --weight 1.0 \
  --e2e-limit 5      # 391,95 s au total, 1 thread, pic RSS 0,38 Go
```

### 6.1 Portes a zero (controle d'ecart logits)

Sur les 3 graines : `latent_gate_norm = 0.0`, `feedback_gate_norm = 0.0`. Logits du
modele envelope (`PulseAxoneBoucle`) identiques au bit a la reference `PulseRefV6` :
`torch.equal = True`, ecart max = **0.0**. Avec signal AXONE + vecteur de retour :
ecart max = **0.0**, identiques au bit aussi.

### 6.2 Agent B — distillation texte sur toute la banque (289 lecons train)

| graine | NLL train avant | NLL train apres | delta | NLL test avant | NLL test apres | delta | lecons ameliorees | temps |
|---|---|---|---|---|---|---|---|---|
| 0 | 4.5328 | 2.6730 | -1.8599 | 4.7505 | 3.9010 | -0.8496 | 289/289 | 114.4 s |
| 1 | 4.5954 | 2.6804 | -1.9150 | 4.8409 | 3.9309 | -0.9100 | 289/289 | 111.6 s |
| 2 | 4.4896 | 2.6780 | -1.8116 | 4.7863 | 3.9706 | -0.8157 | 289/289 | 111.8 s |

- La perte baisse sur les 289 lecons d'entrainement et sur les 16 lecons de test
  (jamais vues) pour les 3 graines. Moyenne : train -1.862, test -0.858.
- Variante `distribution` : `distill_answer(..., mode="distribution")` retourne
  `available: false` (pas de logits enseignant alignes sur le BPE 1024). Non simulee.
- Les portes de liaison restent a 0.0 apres `distill_text` (aucun signal passe).
- Limite : la boucle ne cree pas d'optimiseur persistant (AdamW recree a chaque pas) ;
  c'est le comportement du code mesure, non modifie.

### 6.3 Agent C — like / dislike / correction (16 lecons test, modele remis a l'etat v6 avant chaque essai)

| graine | like prob avant | like prob apres | dislike prob avant | dislike prob apres | correction prob avant | correction prob apres | OK |
|---|---|---|---|---|---|---|---|
| 0 | 0.009664 | 0.017492 | 0.009664 | 0.004979 | 0.009664 | 0.017492 | 16/16 chaque |
| 1 | 0.008940 | 0.016611 | 0.008940 | 0.004516 | 0.008940 | 0.016611 | 16/16 chaque |
| 2 | 0.009314 | 0.017295 | 0.009314 | 0.004665 | 0.009314 | 0.017295 | 16/16 chaque |

- **Le signe tient** sur les vrais poids : like monte (16/16 par graine), dislike baisse
  (16/16 par graine), correction monte (16/16 par graine). Pas de code change.
- **La magnitude differe des faux poids** : like ~0.009 -> ~0.017 (proche du 0,005 -> 0,017
  sur faux poids) ; dislike ~0.009 -> ~0.0047 (divise par ~2), et non ~0,0002 -> 0,00001.
  Le dislike n'ecrase pas la probabilite sur les vrais poids.
- Correction humaine (lecon test 0, mauvaise reponse = sortie gloutonne reelle) :
  graine 0 bonne reponse 0.011277 -> 0.021264 ; graine 1 0.011608 -> 0.020934 ;
  graine 2 0.012881 -> 0.024270. La probabilite de la mauvaise reponse ne baisse pas
  (0.148301 -> 0.148720 ; 0.152883 -> 0.153456 ; 0.096833 -> 0.096094) car la perte
  de correction ne porte que sur la bonne reponse. Version changee a chaque fois,
  rollback identique au bit : **True** pour les 3 graines.

### 6.4 Agent C — verification sur reponses generees reelles (16 lecons test, greedy 16 jetons)

- Les 16 reponses generees sont toutes fausses au sens exact (similarite lexicale avec
  la reponse attendue entre 0.053 et 0.211, toutes < seuil 0.5) : detection **16/16**,
  erreurs manquees 0, fausses alarmes 0/0 sur ces reponses (il n'y a aucune reponse
  correcte parmi elles). Temps ~5.6 s par graine.
- Controles explicites : reponse attendue fournie -> `has_error=False`, `refined=False`
  (0 fausse alarme, aucun appel de raffinage) ; reponse fausse controlee -> `has_error=True`,
  `refined=True`. Le raffinage n'est appele que si une erreur est detectee
  (16 appels sur 16 detections, +1 pour le controle faux).
- Gain apres raffinage par regeneration du modele : moyenne similarite
  0.133 -> 0.125 (graine 0), 0.113 -> 0.108 (graine 1), 0.054 -> 0.070 (graine 2).
  **Pas de gain moyen demontre** : le modele v6 ne repare pas sa reponse via le prompt
  de correction.

### 6.5 Boucle complete A->B->C sur 5 exemples reels (graine 0)

5 cycles (like/dislike alternes), `eval_rows` = ces 5 lecons, journal 5 lignes :
`effect_ok=True` pour les 5 ; version changee a chaque cycle ; verification a detecte
une erreur et raffine sur les 5 ; delta NLL sur le banc fige : -0.01091, +0.01086,
+0.00466, -0.00650, -0.01119 ; temps 0.69-0.73 s par cycle (3.55 s au total).

### 6.6 Ce qui reste non mesure

- Distillation sur distribution avec un vrai enseignant a logits (aucun fournisseur
  aligne sur le BPE 1024 dans le projet).
- Retention sur les bancs v6 complets (`retention_report` : val_full, test40, test_large,
  test_ext) apres distillation/like/dislike : non mesuree ici (cout plus eleve, un seul
  entrainement lourd deja actif sur le PC).
- Effet de raffinage avec un oracle ou un re-echantillonnage autre que le prompt actuel.
- Essai multi-graines de la boucle complete A->B->C (seule la graine 0, 5 exemples).

## 7. Corrections agent C apres mesures reelles (correction contrastive, raffinage)

Date : 19 decembre 2026. Branche : `freebuff/axone-boucle-mesures`. Memes poids
`ref_v6_s{0,1,2}.pt`, tokenizer BPE 1024, banque 305 lecons (289 train / 16 test),
1 thread, pic RSS 0,38 Go. Aucun autre entrainement lourd touche. Resultats bruts :
`mesures/mesures_ameliorations.json`.

### 7.1 Correction humaine contrastive (corrige 6.3)

`feedback.apply_feedback` accepte un parametre optionnel `wrong_answer` (API
compatible : sans lui, comportement inchange). Pour `kind="correction"` avec
`wrong_answer`, la perte devient :
`weight * CE(bonne reponse) - weight * wrong_weight * min(CE(mauvaise reponse), 8.0)`
(AdamW, lr 1e-3, steps 1, clip 1.0, `wrong_weight=1.0`). `boucle.run_boucle` passe
la reponse generee (`answer`) comme `wrong_answer` si elle differe de la correction.
Rollback au bit exact et portes a zero inchanges (verifies).

Mesure sur 16 lecons test, poids remis a l'etat v6 avant chaque essai :

| graine | bonne avant | bonne apres | bonne monte | mauvaise avant | mauvaise apres | mauvaise baisse | portes |
|---|---|---|---|---|---|---|---|
| 0 | 0.00966 | 0.01539 | 16/16 | 0.14983 | 0.08972 | 16/16 | 0.0 / 0.0 |
| 1 | 0.00894 | 0.01466 | 16/16 | 0.15323 | 0.09556 | 16/16 | 0.0 / 0.0 |
| 2 | 0.00931 | 0.01479 | 16/16 | 0.10793 | 0.04938 | 16/16 | 0.0 / 0.0 |

- Avant (section 6.3) la mauvaise reponse restait a ~0.1483 -> 0.1487 ; maintenant elle
  baisse de ~40 % (0.14983 -> 0.08972) en 1 pas, 16/16 par graine, et la bonne monte
  aussi (16/16). Le prix : la hausse de la bonne reponse est un peu plus faible
  (0.00966 -> 0.01539 au lieu de 0.01749).
- Integration `run_boucle` (lecon test 0, correction) : bonne 0.01128 -> 0.01858,
  mauvaise 0.14830 -> 0.08943, version changee, journal 1 ligne, `eval_delta=-0.1151`
  sur les 5 lecons test (la perte du banc baisse, ce qui n'etait pas le cas avant).
- Rollback apres correction contrastive : identique au bit = **True**.
- Nouveau test `test_correction_contrastive_deux_effets` : 11/11 tests OK.
- `check_axone_boucle.py` (branche verif) : verdict `reussi` (10/10).
- Limite : `wrong_weight=1.0` est le defaut choisi ; un balayage 0.5 / 1.0 / 2.0 a
  ete fait sur la graine 0 (mauvaise 0.101 / 0.090 / 0.082, bonne 0.0165 / 0.0154 /
  0.0140) : 1.0 garde un bon compromis.

### 7.2 Raffinage (corrige 6.4) — variantes et controle apparie

Module `src/raffinage.py` (la boucle et `refine_if_error` ne changent pas). Mesure
sur **40 cas faux apparies** (16 test + 24 train, graine 0, sortie gloutonne 16 jetons,
similarite initiale < 0.5 ; 0.144 en moyenne). Controle apparie = meme cas sans
raffinage (`sim_before`). Stats appariees, t bilateral approche normale :

| variante | autonome ? | sim avant | sim apres | delta moyen | SE | t | p | gains / pertes / egalites | exacts |
|---|---|---|---|---|---|---|---|---|---|
| baseline actuel (prompt correction, 16 jetons) | oui | 0.144 | 0.110 | -0.033 | 0.008 | -4.14 | <0.001 | 15 / 25 / 0 | 0/40 |
| prompt feedback explicite + 32 jetons | oui | 0.144 | 0.110 | -0.033 | 0.008 | -4.14 | <0.001 | 15 / 25 / 0 | 0/40 |
| 3 candidats, choix par confiance du modele | oui | 0.144 | 0.144 | 0.000 | 0.000 | 0.00 | 1.0 | 0 / 0 / 40 | 0/40 |
| gradient supervise (10 pas, lr 3e-3) | **non (utilise expected)** | 0.144 | 0.236 | +0.092 | 0.017 | +5.41 | <0.001 | 33 / 7 / 0 | 0/40 |

- **Les variantes autonomes echouent** : le prompt de correction actuel degrade la
  similarite (-0.033, 25 pertes / 15 gains) ; le prompt de retour explicite + 32 jetons
  donne le meme profil (sorties differentes mais meme score) ; le choix par confiance
  garde la reponse initiale (le candidat de base a la NLL la plus basse) : aucun effet.
  Raison : le v6 produit une phrase generique quasi constante, il ne se corrige pas
  a partir du prompt.
- **La variante gradient supervisee marche** (33/40 gains, +0.092 en moyenne, p<0.001)
  mais elle utilise `expected` comme enseignant : ce n'est pas un raffinage autonome,
  c'est une correction supervisee en 10 pas. Aucun resultat exact (16 jetons sur des
  reponses longues ; la similarite plafonne autour de 0.5).
- Temps : 189 s au total pour toute la campagne (correction 3 graines + raffinage 40 cas
  x 4 variantes), 1 thread, pic RSS 0,38 Go.

### 7.3 Verdict et reste a faire

- Marche : correction humaine contrastive (bonne monte, mauvaise baisse, 16/16 chaque
  graine, rollback au bit exact, portes a zero) ; raffinage supervise par gradient
  (gain significatif mais non autonome).
- Echoue encore : raffinage autonome du v6 (aucune des 3 variantes autonomes n'apporte
  de gain ; la baseline actuelle degrade meme legerement la similarite).
- Reste a faire : un vrai mecanisme de raffinage autonome (par ex. modele plus grand,
  decodeur contraint, verification multi-passages avec selection par similarite
  interne) ; reglage de `wrong_weight` et de `steps` pour la correction ; retention
  apres correction sur les bancs v6 complets ; evaluation multi-graines du raffinage
  supervise.

## 8. Raffinage autonome (sans `expected`) — 40 cas faux apparies

Date : 19 decembre 2026. Branche : `freebuff/axone-boucle-mesures`. Memes poids
`ref_v6_s0.pt`, tokenizer BPE 1024, banque 305 lecons. Protocole identique a la
section 7 : **40 cas faux apparies** (16 test + 24 train, similarite initiale
moyenne 0.1439, sortie gloutonne 16 jetons), controle = meme cas sans raffinage
(`sim_before`), t bilateral approche normale. 1 thread, pic RSS 0,22 Go, 122 s au
total, palier 2 non touche. Resultats bruts :
`mesures/mesures_raffinage_autonome.json`.

**Aucun mecanisme de raffinage de cette section n'utilise `expected`** : seuls la
question, la reponse candidate et le modele servent. `expected` ne sert qu'a calculer
la similarite apres coup. `src/raffinage.py` ne contient plus aucune fonction qui
utilise `expected` ; la variante supervisee de la section 7 est isolee dans
`src/raffinage_supervise.py` (etiquetee non autonome).

Commande executee :

```bash
cd agents/axone-boucle
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 \
  python src/mesurer_raffinage_autonome.py --seed 0 --cases 40 --n-candidates 4
```

| piste / variante | autonome | sim avant | sim apres | delta | SE | t | p | gains / pertes / egalites | exacts | temps |
|---|---|---|---|---|---|---|---|---|---|---|
| 1. decodage contraint (mots question + candidat, sans repetition) | oui | 0.144 | 0.127 | -0.016 | 0.004 | -3.71 | 0.0002 | 9 / 27 / 4 | 0/40 | 6.5 s |
| 1. amorce question extractive (mots de contenu de la question ajoutes au candidat) | oui | 0.144 | 0.154 | **+0.010** | 0.004 | **+2.53** | **0.0114** | 13 / 27 / 0 | 0/40 | <0.1 s |
| 2. selection par vraisemblance, N=4 candidats echantillonnes | oui | 0.144 | 0.036 | -0.108 | 0.007 | -14.37 | <0.001 | 1 / 39 / 0 | 0/40 | 44.6 s |
| 2. meme selection avec la reponse d'origine en candidat | oui | 0.144 | 0.144 | 0.000 | 0.000 | 0.00 | 1.0 | 0 / 0 / 40 | 0/40 | 45.0 s |
| 3. iteratif 3 cycles (decodage contraint + meilleur par vraisemblance) | oui | 0.144 | 0.144 | 0.000 | 0.000 | 0.00 | 1.0 | 0 / 0 / 40 | 0/40 | 20.8 s |

### 8.1 Ce qui se passe

- **Piste 1, decodage contraint strict** : le masque limite aux mots de la question et
  du candidat, sans repetition ; le resultat perd en similarite (-0.016, 27 pertes).
- **Piste 1, amorce tiree de la question** (`refine_question_seed`) : ajoute a la reponse
  candidate les mots de contenu de la question (hors mots de gabarit : explique, quels,
  sont, principes, de, du, des, que, sais, tu, sur, donne, moi, conseil, et, la, le,
  l, d, a, un, une, les, au, aux, en, pour, par, avec). Aucun `expected` n'est lu.
  Gain moyen **+0.010** (0.144 -> 0.154), **t = 2.53, p = 0.0114**, significatif.
  Limite honnete : **13 gains contre 27 pertes** ; la moyenne est portee par des gains
  plus grands quand un mot de la question figure dans la reponse attendue, et de
  petites pertes quand il n'y figure pas. Aucun resultat exact (0/40).
- **Piste 2, selection par vraisemblance (N = 4)** : echantillonnage top-k 40 avec le
  prompt de feedback (temperatures 0.8 a 1.1, 16 jetons), choix par NLL conditionnelle
  la plus basse sous la question. Sans la reponse d'origine : effondrement
  (-0.108, 39 pertes / 1 gain). Avec la reponse d'origine : la gloutonne a toujours
  la NLL la plus basse, donc le choix retourne toujours l'original (0.000, 40 egalites).
  N = 4 (au lieu de 8) et 16 jetons pour rester sous ~1 min par variante.
- **Piste 3, iteratif 3 cycles** : cycles de decodage contraint, on garde le meilleur
  candidat par le meme score interne (NLL). La reponse d'origine reste la plus
  vraisemblable a chaque cycle : 0.000, 40 egalites.

### 8.2 Verdict et recommandation

- Ce qui ameliore vraiment en autonome : **seulement l'amorce question extractive**
  (+0.010 de similarite, p = 0.011), effet petit et fragile (27 cas sur 40 perdent un
  peu). Ce n'est pas une reprise pilotee par le modele : c'est l'ajout des mots de
  contenu de la question a la reponse candidate.
- Ce qui echoue : le decodage contraint strict, la selection par vraisemblance du
  modele (le modele juge toujours meilleure sa phrase generique), et le raffinage
  iteratif avec ce meme score interne.
- Recommandation : garder `refine_question_seed` comme raffinage autonome de repli
  (documente, sans `expected`), mais le vrai levier reste le modele : tant que le v6
  sort une phrase generique quasi constante, aucun raffinage autonome ne peut produire
  de reponse exacte. Prochaine etape utile : modele plus grand ou entraine sur les
  reponses de la banque, et un score interne de qualite qui ne soit pas la seule NLL
  (par ex. recouvrement avec la question ou un verificateur non supervise), valide sur
  plusieurs graines et sur plus de 40 cas.

## 9. Raffinage autonome solide — 5 graines de mesure x 100 cas faux apparies (piste 4)

Date : 21 decembre 2026. Branche : `freebuff/axone-boucle-mesures` (depuis
`6567dc2`). Memes poids `ref_v6_s{0,1,2}.pt`, tokenizer BPE 1024, banque 305 lecons.
1 thread, pic RSS 0,221 Go (garde 5,80 Go respectee), 121,05 s au total (22 a 28 s par
run, bien sous 10 min par run), palier 2 et `lancer_tranches.py` non touches.
Resultats bruts : `mesures/mesures_raffinage_solide.json`. Script :
`src/mesurer_raffinage_solide.py`.

**Limite de protocole assumee** : seuls 3 poids v6 existent (`ref_v6_s0/s1/s2.pt`) et
aucun entrainement lourd n'est autorise. Les 5 graines demandees sont donc **5 graines
de mesure = 5 runs** combinant les 3 poids v6 et 2 tirages aleatoires deterministes de
100 cas dans le pool (test + train) : `g0_s0_t0`, `g1_s1_t0`, `g2_s2_t0`, `g3_s0_t1`,
`g4_s1_t1`. Chaque run a ses propres 100 cas faux apparies (sortie gloutonne 16 jetons,
similarite initiale < 0.5, 5-6 test + 94-95 train), son controle apparie = le meme cas
sans raffinage (`sim_before`), et une p-value appariee (t bilateral approche normale).
Ce ne sont pas 5 poids differents : les runs `g0`/`g3` partagent le poids s0 et `g1`/`g4`
le poids s1.

**Aucun raffinage ne lit `expected`** : il ne sert qu'a calculer la similarite apres le
raffinage.

### 9.1 Deux variantes autonomes

- **Amorce question extractive** (`refine_question_seed`, section 8) : ajoute a la
  reponse candidate les mots de contenu de la question (hors mots de gabarit).
- **Piste 4 — amorce question ponderee par le modele** (`refine_question_seed_weighted`,
  nouvelle) : meme liste de mots de contenu uniques de la question, chaque mot est note
  par sa NLL conditionnelle sous le modele juste apres `question + " Reponse : " +
  candidat` (`answer_nll`), on garde les `top_k = 2` plus probables et on les ajoute a
  la reponse candidate. Aucun `expected`, aucun autre signal.

Commande executee :

```bash
cd agents/axone-boucle
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 \
  python src/mesurer_raffinage_solide.py --cases 100 --runs 0:0,1:0,2:0,0:1,1:1
```

### 9.2 Resultats par graine de mesure (100 cas faux apparies chacune)

Controle apparie sans raffinage : 500/500 egalites, delta 0.0000 (verifie dans le JSON).

| graine | poids / tirage | variante | sim avant | sim apres | delta | SE | t | p | gains / pertes / egalites | exacts |
|---|---|---|---|---|---|---|---|---|---|---|
| g0 | s0 / t0 | amorce extractive | 0.140 | 0.157 | +0.0177 | 0.0019 | 9.37 | 7.0e-21 | 62 / 38 / 0 | 0/100 |
| g0 | s0 / t0 | amorce ponderee modele | 0.140 | 0.157 | +0.0174 | 0.0019 | 9.34 | 9.8e-21 | 61 / 39 / 0 | 0/100 |
| g1 | s1 / t0 | amorce extractive | 0.117 | 0.135 | +0.0180 | 0.0019 | 9.65 | 5.0e-22 | 62 / 37 / 1 | 0/100 |
| g1 | s1 / t0 | amorce ponderee modele | 0.117 | 0.134 | +0.0177 | 0.0018 | 9.58 | 9.3e-22 | 61 / 38 / 1 | 0/100 |
| g2 | s2 / t0 | amorce extractive | 0.051 | 0.073 | +0.0221 | 0.0022 | 10.09 | 6.4e-24 | 62 / 33 / 5 | 0/100 |
| g2 | s2 / t0 | amorce ponderee modele | 0.051 | 0.072 | +0.0212 | 0.0021 | 10.21 | 1.9e-24 | 61 / 34 / 5 | 0/100 |
| g3 | s0 / t1 | amorce extractive | 0.135 | 0.151 | +0.0161 | 0.0019 | 8.55 | 1.2e-17 | 58 / 42 / 0 | 0/100 |
| g3 | s0 / t1 | amorce ponderee modele | 0.135 | 0.151 | +0.0160 | 0.0019 | 8.48 | 2.3e-17 | 57 / 43 / 0 | 0/100 |
| g4 | s1 / t1 | amorce extractive | 0.116 | 0.132 | +0.0165 | 0.0019 | 8.81 | 1.3e-18 | 58 / 42 / 0 | 0/100 |
| g4 | s1 / t1 | amorce ponderee modele | 0.116 | 0.132 | +0.0163 | 0.0019 | 8.69 | 3.6e-18 | 57 / 43 / 0 | 0/100 |

Agregat des 5 graines (500 cas apparies) :

| variante | n | sim avant | sim apres | delta | SE | t | p | gains / pertes / egalites | exacts | graines > 0 (p<0.05) |
|---|---|---|---|---|---|---|---|---|---|---|
| controle sans raffinage | 500 | 0.1116 | 0.1116 | 0.0000 | 0.0000 | 0.00 | 1.0 | 0 / 0 / 500 | 0/500 | 0/5 |
| amorce extractive | 500 | 0.1116 | 0.1297 | **+0.0181** | 0.0009 | 20.75 | 1.1e-95 | 302 / 192 / 6 | 0/500 | **5/5** |
| amorce ponderee modele | 500 | 0.1116 | 0.1294 | **+0.0177** | 0.0009 | 20.71 | 2.9e-95 | 297 / 197 / 6 | 0/500 | **5/5** |

### 9.3 Lecture honnete

- **Le gain de l'amorce extractive tient sur les 5 graines de mesure** : delta positif
  et significatif a chaque run (+0.016 a +0.022, p < 1e-16), 5/5 graines positives. Sur
  500 cas apparies : +0.0181 de similarite, 302 gains / 192 pertes / 6 egalites.
- **La piste 4 (ponderee par le modele) tient aussi** : +0.0177, 5/5 graines positives,
  297 / 197 / 6. Elle fait **un peu moins bien que l'amorce extractive sur chacune des
  5 graines** (-0.0001 a -0.0009). Le modele v6 ne trie donc pas utilement les mots de
  la question mieux que l'ordre brut : son classement ne change presque rien.
- **Ecart avec la section 8** : sur les 40 premiers cas du pool (graine 0, section 8),
  l'amorce extractive donnait +0.010 avec 13 gains / 27 pertes. Sur des tirages de 100
  cas, le profil est 58-62 gains / 33-43 pertes, avec une moyenne plus haute (+0.016 a
  +0.022). Le resultat de la section 8 etait donc fragile par echantillon (40 cas trie
  par ordre du pool), mais le signe du gain se confirme avec 100 cas et 5 graines.
- **Limites qui restent** : aucun resultat exact (0/500) ; environ 40 % des cas perdent
  un peu de similarite ; similarite moyenne apres raffinage 0.130 seulement ; le gain
  vient de l'ajout de mots de la question, pas d'une reprise pilotee par le modele.
  Les 5 graines reposent sur 3 poids v6 seulement.
- Tests : `tests/test_axone_boucle.py` 11/11 OK ; `check_axone_boucle.py` (branche
  verif) verdict `reussi` (10/10). Portes a zero et rollback inchanges (code non modifie
  sur ces points ; `apply_feedback`, `VersionStore`, `couches.py` non touches).

### 9.4 Verdict

**Oui, l'amorce question extractive tient sur les 5 graines de mesure** : delta positif
et significatif dans les 5 runs, +0.0181 sur 500 cas apparies, 5/5 graines positives.
**Oui aussi pour la nouvelle piste 4 (ponderee par le modele)**, qui est significative
dans les 5 runs (+0.0177) mais ne bat pas l'amorce extractive (inferieure sur les 5
graines). **Non** pour une vraie reprise pilotee par le modele : 0 reponse exacte sur
500 cas, et la ponderation apprise par le modele n'apporte rien de plus que l'ordre
brut des mots de la question. Recommandation : garder `refine_question_seed` (simple,
sans `expected`) ; ne pas retenir la piste 4 (plus couteuse, pas meilleure).

## 10. Retention apres correction contrastive (1 lecon / 3 lecons, correction masquee)

Date : 21 decembre 2026. Branche : `freebuff/axone-boucle-mesures` (depuis
`aae30dd`). Poids `ref_v6_s{0,1,2}.pt` dans `PulseAxoneBoucle`, tokenizer BPE 1024,
banque 305 lecons. 1 thread, pic RSS 0,437 Go (garde 5,80 Go respectee). Chaque
execution = un couple (graine, mode) ; modes : `baseline` (aucune correction),
`corr1` (1 lecon), `corr3` (3 lecons), `corr1_masked` (1 lecon, correction
masquee). Lecons corrigees = 3 premieres lecons de test ; `wrong_answer` = sortie
gloutonne reelle du modele avant correction ; `apply_feedback(kind="correction",
lr=1e-3, steps=1, weight=1.0, wrong_weight=1.0)`. Aucune tranche lourde touchee.
Resultats bruts : `mesures/mesures_retention.json`. Script : `src/mesurer_retention.py`.

**Correction masquee (idee 3)** : nouveau parametre optionnel
`allowed_token_ids` dans `apply_feedback` (API compatible : sans lui, comportement
inchange). Quand il est fourni, la softmax de la perte de correction est restreinte
aux tokens de la bonne et de la mauvaise reponse (logits des autres tokens a -1e9),
donc le gradient de la perte ne pousse que les lignes du vocabulaire concerne.
Mesure : `allowed_token_ids` = tokens de la bonne union tokens de la mauvaise
reponse (47 a 54 tokens selon la graine).

**Bancs mesures** : `val_full` = toutes les fenetres de `e10_tok.pt` (4085 fenetres,
128 jetons), `test40` (40 phrases), `test_large` (275 phrases), `test_ext` (462
phrases). Metrique : BPC (plus bas = mieux) et top-1 pour val_full. Ecarts = apres
moins baseline de la meme graine (delta positif = degradation).

### 10.1 Effet de la correction (avant/apres, lecon 0)

Sur les 3 graines et les 3 modes avec correction, la bonne reponse monte et la
mauvaise baisse (3/3 graines, toutes les lecons corrigees) :

| graine | mode | bonne avant -> apres | mauvaise avant -> apres |
|---|---|---|---|
| s0 | corr1 / corr3 | 0.01128 -> 0.01858 | 0.14830 -> 0.08943 |
| s0 | corr1_masked | 0.01128 -> 0.01777 | 0.14830 -> 0.10080 |
| s1 | corr1 / corr3 | 0.01161 -> 0.01841 | 0.15288 -> 0.09515 |
| s1 | corr1_masked | 0.01161 -> 0.01758 | 0.15288 -> 0.10894 |
| s2 | corr1 / corr3 | 0.01288 -> 0.02093 | 0.09683 -> 0.04455 |
| s2 | corr1_masked | 0.01288 -> 0.01938 | 0.09683 -> 0.05164 |

### 10.2 Retention : val_full, test40, test_large, test_ext

BPC absolu et ecart vs baseline de la meme graine :

| graine | mode | val_full | delta val | top1 val | delta top1 | test40 | delta test40 | test_large | delta large | test_ext | delta ext |
|---|---|---|---|---|---|---|---|---|---|---|---|
| s0 | baseline | 1.90949 | 0 | 0.2689 | 0 | 2.15631 | 0 | 1.92691 | 0 | 1.89548 | 0 |
| s0 | corr1 | 1.90988 | +0.00039 | 0.2683 | -0.0006 | 2.15442 | -0.00189 | 1.92694 | +0.00003 | 1.89594 | +0.00047 |
| s0 | corr3 | 1.91138 | +0.00190 | 0.2664 | -0.0026 | 2.15264 | -0.00367 | 1.92842 | +0.00151 | 1.89831 | +0.00284 |
| s0 | corr1_masked | 1.91024 | +0.00075 | 0.2687 | -0.0002 | 2.15363 | -0.00268 | 1.92729 | +0.00038 | 1.89616 | +0.00069 |
| s1 | baseline | 1.91569 | 0 | 0.2679 | 0 | 2.15388 | 0 | 1.93752 | 0 | 1.90319 | 0 |
| s1 | corr1 | 1.91618 | +0.00049 | 0.2677 | -0.0002 | 2.15064 | -0.00324 | 1.93745 | -0.00007 | 1.90336 | +0.00017 |
| s1 | corr3 | 1.91765 | +0.00196 | 0.2668 | -0.0011 | 2.14754 | -0.00634 | 1.93910 | +0.00158 | 1.90527 | +0.00208 |
| s1 | corr1_masked | 1.91690 | +0.00121 | 0.2678 | -0.0002 | 2.15366 | -0.00022 | 1.93816 | +0.00064 | 1.90400 | +0.00081 |
| s2 | baseline | 1.90713 | 0 | 0.2683 | 0 | 2.13270 | 0 | 1.92525 | 0 | 1.89664 | 0 |
| s2 | corr1 | 1.90731 | +0.00019 | 0.2676 | -0.0008 | 2.12966 | -0.00304 | 1.92502 | -0.00024 | 1.89697 | +0.00033 |
| s2 | corr3 | 1.90794 | +0.00082 | 0.2666 | -0.0018 | 2.12408 | -0.00863 | 1.92580 | +0.00055 | 1.89802 | +0.00139 |
| s2 | corr1_masked | 1.90773 | +0.00061 | 0.2677 | -0.0006 | 2.12869 | -0.00402 | 1.92542 | +0.00016 | 1.89719 | +0.00055 |

Moyenne des ecarts sur les 3 graines :

| mode | delta val_full | delta test40 | delta test_large | delta test_ext |
|---|---|---|---|---|
| corr1 | **+0.00036** | -0.00272 | -0.00009 | **+0.00032** |
| corr3 | **+0.00156** | -0.00621 | **+0.00121** | **+0.00210** |
| corr1_masked | **+0.00086** | -0.00231 | +0.00016 | +0.00055 |

### 10.3 Lecture honnete

- **La correction degrade legerement les bancs, et le degat grandit avec le nombre
  de lecons** : sur val_full, +0.00036 bpc en moyenne apres 1 lecon (+0.00019 a
  +0.00049), +0.00156 apres 3 lecons (+0.00082 a +0.00196), soit environ 4 fois plus.
  Meme chose sur test_ext (+0.00032 -> +0.00210) et test_large (-0.00009 -> +0.00121).
  L'ampleur reste faible : au pire +0.0020 bpc sur 1.91, environ 0.1 %, et le top-1
  val_full perd au plus 0.0026.
- **test40 s'ameliore** (-0.0027 apres 1 lecon, -0.0062 apres 3) : ce banc n'est pas
  banque de test des lecons, et l'effet y est favorable. Le bilan est donc mixte
  selon le banc, mais les 3 autres bancs se degradent un peu en moyenne.
- **Correction masquee : echoue.** Sur les 3 graines, elle fait moins monter la
  bonne reponse (ex. s0 0.01777 au lieu de 0.01858), fait moins baisser la mauvaise
  (s0 0.10080 au lieu de 0.08943), et degrade davantage la retention sur val_full
  (+0.00086 au lieu de +0.00036) et sur test_large/test_ext. Elle est strictement
  dominee par la correction pleine. Raison probable : restreindre la softmax a ~50
  tokens concentre le gradient sur ces lignes et abime davantage l'etat general.
- **Rollback : reussi sur les 12 executions (3 graines x 4 modes).** Apres
  `VersionStore.rollback` vers la version sauvegardee avant correction, le SHA256
  des poids (`state_hash`, hash des tenseurs) est identique au depart, et
  `torch.equal` est vrai sur tous les tenseurs (`sha256_after_rollback ==
  sha256_initial`, `tensor_bytes_equal_initial = True`). Hashes de depart (16 premiers
  hex, complets dans le JSON) : s0 `94324e7711d90450`, s1 `ab7018c67ed212ac`,
  s2 `f29b40991379939d`. Les modes avec correction changent bien les poids
  (`weights_changed_by_correction = True`), le mode baseline non.
- Tests : `tests/test_axone_boucle.py` 11/11 OK ; `check_axone_boucle.py` verdict
  `reussi` (10/10). Portes a zero et rollback inchanges (seul ajout : parametre
  optionnel `allowed_token_ids`).

### 10.4 Verdict

**Partiel.**
- Retenue : la correction contrastive est utile sur la lecon corrigee (bonne monte,
  mauvaise baisse, 3/3 graines), mais elle **degrade legerement** val_full
  (+0.00036 puis +0.00156 bpc) et test_ext (+0.00032 puis +0.00210), et **le degat
  grandit avec le nombre de lecons** (environ 4x de 1 a 3 lecons). test40 s'ameliore.
  Dégât faible en valeur absolue (~0.1 % au pire) mais non nul et croissant.
- Reussi : identite du rollback bit-exact sur les 3 graines et les 4 modes (SHA256
  des poids identique au depart apres restauration).
- Echoue : la correction masquee aux tokens de la bonne et de la mauvaise reponse
  est moins efficace sur les deux reponses et degrade plus la retention que la
  correction pleine. A ne pas retenir.

## 11. Reduire le degat de retention : ancrage aux poids v6 et mise a jour partielle

Date : 21 decembre 2026. Branche : `freebuff/axone-boucle-mesures` (depuis
`66173fd`). Poids `ref_v6_s{0,1,2}.pt`, tokenizer BPE 1024, banque 305 lecons.
1 thread, pic RSS 0,443 Go (garde 5,80 Go respectee). Meme protocole que la
section 10 : correction contrastive (1 ou 3 premieres lecons de test,
`wrong_answer` = sortie gloutonne reelle avant correction, lr 1e-3, 1 pas,
`wrong_weight=1.0`), 3 graines, memes fenetres (val_full 4085 fenetres, test40,
test_large, test_ext). Baselines et correction pleine (`corr1`, `corr3`) repris
de `mesures/mesures_retention.json` (memes poids, memes fenetres) ; nouvelles
mesures dans `mesures/mesures_ancrage.json`. Script : `src/mesurer_ancrage.py`.
Aucun temps machine annonce (la tranche lourde tourne en parallele).

### 11.1 Reglages testes

- **Ancrage L2 aux poids v6** (`anchor10`, `anchor30`, `anchor70`) : nouveau
  parametre optionnel `anchor_alpha` dans `apply_feedback`. Apres chaque pas, les
  poids sont ramenes vers leur valeur de depart : `p <- (1-alpha)*p + alpha*p_depart`
  (ancrage L2 decouple, alpha = 0.1, 0.3, 0.7).
- **Mise a jour partielle** : `update_scope="head"` (seules la couche de sortie
  poids + biais, liee a `ctm.readout`, recoit la mise a jour) ; `vocab_anchor` =
  seules les lignes de la couche de sortie des tokens de la bonne et de la
  mauvaise reponse sont mises a jour (gradient nul sur les autres lignes, perte
  inchangee), avec ancrage 0.3.
- API compatible : sans ces parametres, `apply_feedback` ne change pas. Tous les
  reglages gardent l'effet de correction sur la bonne et la mauvaise reponse
  (30/30 executions : bonne monte, mauvaise baisse) et le rollback bit-exact
  apres restauration (30/30, SHA256 des poids identique au depart).

### 11.2 Compromis effet de correction / degat de retention (moyenne 3 graines)

Ecarts vs baseline de la meme graine (delta positif = degradation du BPC).
« effet garde » = part de l'effet de la correction pleine conservee sur la
lecon 0 (bonne reponse qui monte, mauvaise qui baisse).

Apres 1 lecon :

| reglage | delta val_full | delta test40 | delta test_large | delta test_ext | bonne (lecon 0) | mauvaise (lecon 0) | effet garde (bonne / mauvaise) |
|---|---|---|---|---|---|---|---|
| correction pleine (corr1) | +0.00036 | -0.00272 | -0.00009 | +0.00032 | 0.01931 | 0.07638 | 100 % / 100 % |
| anchor10 | +0.00025 | -0.00250 | -0.00015 | +0.00022 | 0.01847 | 0.08093 | 89 % / 92 % |
| **anchor30** | **+0.00009** | -0.00203 | -0.00023 | **+0.00006** | 0.01687 | 0.09075 | 67 % / 75 % |
| anchor70 | -0.00006 | -0.00094 | -0.00019 | -0.00007 | 0.01391 | 0.11327 | 27 % / 35 % |
| head (derniere couche) | -0.00020 | -0.00189 | -0.00015 | -0.00013 | 0.01269 | 0.12348 | 10 % / 16 % |
| vocab_anchor (lignes token + ancrage 0.3) | -0.00013 | -0.00129 | -0.00015 | -0.00014 | 0.01234 | 0.12835 | 6 % / 8 % |

Apres 3 lecons :

| reglage | delta val_full | delta test40 | delta test_large | delta test_ext | bonne (lecon 0) | mauvaise (lecon 0) | effet garde (bonne / mauvaise) |
|---|---|---|---|---|---|---|---|
| correction pleine (corr3) | +0.00156 | -0.00621 | +0.00121 | +0.00210 | 0.01931 | 0.07638 | 100 % / 100 % |
| anchor10 | +0.00101 | -0.00603 | +0.00070 | +0.00151 | 0.01847 | 0.08093 | 89 % / 92 % |
| **anchor30** | **+0.00018** | -0.00529 | **-0.00006** | **+0.00057** | 0.01687 | 0.09075 | 67 % / 75 % |
| anchor70 | -0.00047 | -0.00274 | -0.00057 | -0.00030 | 0.01391 | 0.11327 | 27 % / 35 % |
| head (derniere couche) | -0.00029 | -0.00500 | -0.00004 | +0.00013 | 0.01269 | 0.12348 | 10 % / 16 % |
| vocab_anchor (lignes token + ancrage 0.3) | -0.00029 | -0.00410 | -0.00035 | -0.00032 | 0.01234 | 0.12835 | 6 % / 8 % |

Baselines val_full : s0 1.90949, s1 1.91569, s2 1.90713 bpc. Top-1 val_full :
perte au plus 0.0001 a 0.0015 selon reglage (contre 0.0005 a 0.0018 pour la
correction pleine). Ecarts par graine (val_full / test_ext) dans le JSON.

### 11.3 Lecture honnete

- **L'ancrage L2 reduit vraiment le degat, avec un compromis reglable et plutot
  favorable.** A 1 lecon, `anchor30` divise le degat val_full par 4 (+0.00009 au
  lieu de +0.00036) et annule quasiment le degat test_ext (+0.00006 au lieu de
  +0.00032) tout en gardant 67 % de la hausse de la bonne reponse et 75 % de la
  baisse de la mauvaise. A 3 lecons, `anchor30` divise le degat val_full par
  environ 9 (+0.00018 au lieu de +0.00156) et le degat test_ext par ~4 (+0.00057
  au lieu de +0.00210), en gardant les deux tiers de l'effet de correction.
  `anchor10` garde ~90 % de l'effet et coupe le degat d'environ 30-35 % ;
  `anchor70` supprime le degat (val_full et test_ext legerement meilleurs que la
  baseline) mais ne garde qu'environ 30 % de l'effet. Le compromis n'est pas
  proportionnel : le rappel de 30 % retire beaucoup plus de degat que d'effet de
  correction. Sur les 3 graines, `anchor30` est le meilleur compromis (val_full
  entre -0.00016 et +0.00041 apres 3 lecons, contre +0.00082 a +0.00196 pour la
  correction pleine).
- **La mise a jour partielle supprime le degat mais casse presque l'effet de
  correction.** `head` et `vocab_anchor` donnent des bancs legerement meilleurs
  que la baseline (val_full -0.00029 a +0.00013) et gardent l'effet dans le bon
  sens sur les 3 graines, mais seulement 6 a 16 % de l'effet de la correction
  pleine : la bonne reponse ne monte que de ~0.0008 a 0.0014 (au lieu de 0.0074)
  et la mauvaise ne baisse que de 0.004 a 0.009 (au lieu de 0.056). Ce n'est donc
  pas une reduction du degat « sans casser la correction » : c'est une correction
  tres affaiblie. `vocab_anchor` fait encore moins bien que `head`.
- **Bilan** : oui, l'ancrage L2 vers les poids v6 (surtout `anchor30`) reduit
  vraiment le degat de retention sans casser l'effet de correction, et mieux que
  proportionnellement. Non, la mise a jour partielle seule (derniere couche ou
  lignes du vocabulaire) n'est pas un bon compromis : elle protege la retention
  mais ne corrige presque plus.

### 11.4 Verdict

**Reussi pour l'ancrage L2 (`anchor30` retenu comme meilleur compromis) ;
partiel/insuffisant pour la mise a jour partielle.**
- `anchor30` : val_full +0.00009 (1 lecon) et +0.00018 (3 lecons) au lieu de
  +0.00036 et +0.00156 ; test_ext +0.00006 et +0.00057 au lieu de +0.00032 et
  +0.00210 ; 67 % de l'effet sur la bonne reponse et 75 % sur la mauvaise
  conserves ; 3/3 graines dans le bon sens ; rollback bit-exact 30/30.
- `anchor10` / `anchor70` tracent la courbe de compromis (effet fort / degat
  presque nul). `head` et `vocab_anchor` ne gardent que 6 a 16 % de l'effet :
  a ecarter comme solution de correction.
- Tests : `tests/test_axone_boucle.py` 11/11 OK ; `check_axone_boucle.py` verdict
  `reussi` (10/10). Portes a zero inchangees (parametres optionnels ajoutes a
  `apply_feedback`, comportement par defaut identique).

## 12. Affinage de l'ancrage, longue serie de 5 lecons, rollback repete

Date : 21 decembre 2026. Branche : `freebuff/axone-boucle-mesures` (depuis
`10e475d`). Poids `ref_v6_s{0,1,2}.pt`, tokenizer BPE 1024, banque 305 lecons.
1 thread, pic RSS 0,443 Go (garde 5,80 Go respectee). Meme protocole que les
sections 10 et 11 (correction contrastive, 1 pas, lr 1e-3, `wrong_weight=1.0`,
lecons de test, `wrong_answer` = sortie gloutonne reelle avant correction, memes
fenetres : val_full 4085 fenetres, test40, test_large, test_ext). Baselines et
correction pleine reprises de `mesures_retention.json` ; nouvelles mesures dans
`mesures/mesures_ancrage.json` (45 executions au total, 30 de la section 11 +
12 pour `anchor20`/`anchor50` + 3 pour 5 lecons). Aucun temps machine annonce.

### 12.1 Grille d'ancrage elargie et reglage par defaut

Ecarts moyens sur 3 graines (delta positif = degradation du BPC) ; « effet
garde » = part de l'effet de la correction pleine conservee sur la lecon 0.

Apres 1 lecon :

| reglage | delta val_full | delta test40 | delta test_large | delta test_ext | effet garde bonne / mauvaise |
|---|---|---|---|---|---|
| correction pleine | +0.00036 | -0.00272 | -0.00009 | +0.00032 | 100 % / 100 % |
| **anchor10** | **+0.00025** | -0.00250 | -0.00015 | **+0.00022** | **89 % / 92 %** |
| anchor20 | +0.00016 | -0.00227 | -0.00020 | +0.00013 | 78 % / 83 % |
| anchor30 | +0.00009 | -0.00203 | -0.00023 | +0.00006 | 67 % / 75 % |
| anchor50 | -0.00002 | -0.00151 | -0.00024 | -0.00003 | 46 % / 55 % |
| anchor70 | -0.00006 | -0.00094 | -0.00019 | -0.00007 | 27 % / 35 % |

Apres 3 lecons :

| reglage | delta val_full | delta test40 | delta test_large | delta test_ext | effet garde bonne / mauvaise |
|---|---|---|---|---|---|
| correction pleine | +0.00156 | -0.00621 | +0.00121 | +0.00210 | 100 % / 100 % |
| **anchor10** | **+0.00101** | -0.00603 | +0.00070 | **+0.00151** | **89 % / 92 %** |
| anchor20 | +0.00055 | -0.00572 | +0.00028 | +0.00100 | 78 % / 83 % |
| anchor30 | +0.00018 | -0.00529 | -0.00006 | +0.00057 | 67 % / 75 % |
| anchor50 | -0.00033 | -0.00416 | -0.00049 | -0.00004 | 46 % / 55 % |

- **Critere « garder au moins 80 % de l'effet »** : `anchor10` est le seul reglage
  qui garde au moins 80 % sur les deux effets (89 % sur la hausse de la bonne
  reponse, 91-93 % sur la baisse de la mauvaise, stable sur les 3 graines).
  `anchor20` garde 83-85 % sur la mauvaise mais seulement 77-78 % sur la bonne :
  il echoue de peu sur le critere. `anchor30`, `anchor50`, `anchor70` echouent.
- **Reglage retenu par defaut : `anchor_alpha = 0.1` (`anchor10`)** : il divise le
  degat val_full par ~1,4 apres 1 lecon (+0.00025 au lieu de +0.00036) et par ~1,5
  apres 3 lecons (+0.00101 au lieu de +0.00156), et le degat test_ext par ~1,4.
  Le compromis est moins fort que `anchor30` (section 11) mais respecte la regle
  des 80 %. Si l'on accepte de descendre a ~78 % sur la bonne reponse, `anchor20`
  est un peu plus protecteur (degat val_full +0.00016 / +0.00055).
- Note : `apply_feedback` garde `anchor_alpha=0.0` par defaut dans le code (API et
  tests inchanges) ; `anchor_alpha=0.1` est le reglage recommande pour la boucle.

### 12.2 Longue serie : 5 lecons differentes a la suite avec `anchor10`

5 premieres lecons de test corrigees l'une apres l'autre (chacune avec son
`wrong_answer` et l'ancrage vers les poids v6 de depart). Ecarts vs baseline :

| graine | lecons | delta val_full | delta top1 val | delta test40 | delta test_large | delta test_ext |
|---|---|---|---|---|---|---|
| s0 | 1 | +0.00028 | -0.0005 | -0.00177 | -0.00004 | +0.00035 |
| s0 | 3 | +0.00126 | -0.0022 | -0.00431 | +0.00091 | +0.00211 |
| s0 | 5 | -0.00044 | -0.0040 | -0.00233 | -0.00121 | +0.00163 |
| s1 | 1 | +0.00037 | -0.0002 | -0.00296 | -0.00014 | +0.00008 |
| s1 | 3 | +0.00135 | -0.0008 | -0.00581 | +0.00101 | +0.00148 |
| s1 | 5 | -0.00252 | -0.0036 | -0.02107 | -0.00369 | -0.00196 |
| s2 | 1 | +0.00011 | -0.0007 | -0.00278 | -0.00027 | +0.00024 |
| s2 | 3 | +0.00043 | -0.0015 | -0.00796 | +0.00019 | +0.00094 |
| s2 | 5 | -0.00320 | -0.0031 | -0.01887 | -0.00384 | -0.00216 |
| moyenne | 1 | +0.00025 | -0.0005 | -0.00250 | -0.00015 | +0.00022 |
| moyenne | 3 | +0.00101 | -0.0015 | -0.00603 | +0.00070 | +0.00151 |
| moyenne | 5 | **-0.00205** | **-0.0036** | **-0.01409** | **-0.00291** | **-0.00083** |

- **Le degat ne s'accumule pas lineairement : il se stabilise puis s'inverse.**
  Avec `anchor10`, le BPC se degrade un peu apres 1 et 3 lecons (val_full +0.00025
  puis +0.00101) puis devient meilleur que la baseline apres 5 lecons sur les 3
  graines (val_full -0.00044, -0.00252, -0.00320 ; test40 -0.0023 a -0.0211 ;
  test_ext +0.0016, -0.0020, -0.0022). L'ancrage vers les poids v6 borne le
  deplacement cumule des poids, ce qui empeche l'accumulation ; les lecons 4 et 5
  ramenent meme le modele legerement vers la distribution des reponses de la
  banque. Attention : le top-1 val_full baisse encore avec le nombre de lecons
  (-0.0005, -0.0015, -0.0036) : le BPC s'ameliore a 5 lecons mais la precision du
  prochain jeton, elle, continue de perdre un peu. Les deux ne racontent pas la
  meme histoire.
- **Effet de correction sur la 5e lecon (lecon 4)** : il reste du meme ordre que
  sur la 1re, en proportion. Bonne reponse : x1.52 (s0), x1.73 (s1), x1.59 (s2),
  contre x1.52 a x1.57 sur la lecon 0 pour `anchor10`. Mauvaise reponse : x0.42,
  x0.60, x0.41 contre x0.64, x0.65, x0.50 sur la lecon 0. En valeur absolue les
  gains sont plus petits (bonne +0.0025 a +0.0030 au lieu de +0.0060 a +0.0072 ;
  mauvaise -0.010 a -0.030 au lieu de -0.048 a -0.054) parce que les probabilites
  de depart de la lecon 4 sont plus basses (~0.0042 de bonne reponse contre
  ~0.011-0.013 pour la lecon 0). La correction garde donc son effet relatif ; la
  baisse vient de la calibration des reponses, pas d'une perte d'effet.

### 12.3 Rollback apres corrections repetees

Sur les 45 executions de `mesures_ancrage.json` (3 graines x {anchor10, anchor20,
anchor30, anchor50, anchor70, head, vocab_anchor} x {1, 3 lecons} + anchor10 a 5
lecons), apres `VersionStore.rollback` vers la version sauvegardee avant
correction : **rollback bit-exact 45/45** (SHA256 des poids identique au depart,
`torch.equal` sur tous les tenseurs, y compris apres 5 corrections repetees sur
les 3 graines). Les corrections changent bien les poids (45/45) et l'effet sur la
bonne et la mauvaise reponse est dans le bon sens a chaque lecon (45/45).

### 12.4 Ce qui reste a verifier sur les vrais bancs complets

- Les mesures portent sur les bancs v6 deja utilises : val_full (tout
  `e10_tok.pt`, 4085 fenetres), test40, test_large, test_ext. Il reste a verifier
  la retention sur d'autres bancs complets du projet (par exemple les bancs
  d'evaluation de la couche langue ou du palier 2) et sur des textes hors
  distribution, pas seulement sur ces 4 bancs.
- Le top-1 val_full baisse encore a 5 lecons malgre un BPC meilleur : a verifier
  sur des mesures de qualite en aval (generation, exactitude), pas seulement BPC.
- Seulement 3 poids v6 et des lecons de la banque AXONE ; les 5 lecons viennent
  du split test de la banque, et une seule graine de tirage. Il faut verifier avec
  des lecons plus variees (autres domaines, longueurs) et plus de 5 lecons.
- L'interaction avec like/dislike et la distillation dans la boucle complete
  (suite de corrections + likes + dislikes) n'est pas mesuree ici.

### 12.5 Verdict

- **Reglage retenu : `anchor10` (`anchor_alpha = 0.1`)**, seul a respecter le
  critere « au moins 80 % de l'effet » (89 % sur la bonne reponse, 92 % sur la
  mauvaise) avec le moins de degat parmi ceux qui le respectent : val_full +0.00025
  (1 lecon) et +0.00101 (3 lecons) au lieu de +0.00036 et +0.00156. `anchor20`
  (78 % / 83 %) est legerement plus protecteur mais rate le seuil de 2 points sur
  la bonne reponse.
- **Loi d'accumulation : le degat ne s'accumule pas lineairement avec l'ancrage.**
  Il monte un peu de 1 a 3 lecons puis se stabilise et s'inverse a 5 lecons
  (val_full -0.00205, test40 -0.01409 en moyenne, 3/3 graines meilleures que la
  baseline). L'effet relatif de correction reste le meme sur la 5e lecon
  (bonne x1.5-1.7, mauvaise x0.4-0.6). Reserve : le top-1 val_full continue de
  baisser (-0.0036 en moyenne a 5 lecons).
- **Rollback : reussi 45/45 bit-exact.** Tests : 11/11 OK ;
  `check_axone_boucle.py` verdict `reussi` (10/10). Portes a zero inchangees.

## 13. Serie a 10 lecons avec `anchor10`, suivi du top-1, liste finale d'integration

Date : 21 decembre 2026. Branche : `freebuff/axone-boucle-mesures` (depuis
`71c9727`). Poids `ref_v6_s{0,1,2}.pt`, tokenizer BPE 1024, banque 305 lecons.
1 thread, pic RSS 0,449 Go (garde 5,80 Go respectee). Meme protocole que les
sections 10 a 12 (correction contrastive, 1 pas, lr 1e-3, `wrong_weight=1.0`,
`anchor_alpha=0.1`, 10 premieres lecons de test corrigees l'une apres l'autre,
meme `wrong_answer` = sortie gloutonne reelle avant correction, memes fenetres :
val_full 4085 fenetres, test40, test_large, test_ext). Baselines reprises de
`mesures_retention.json` ; nouvelles mesures dans `mesures/mesures_ancrage.json`
(48 executions au total). Aucun temps machine annonce.

### 13.1 BPC a 1, 3, 5 et 10 lecons (`anchor10`)

Ecarts vs baseline de la meme graine (delta positif = degradation du BPC) :

| graine | lecons | delta val_full | delta test40 | delta test_large | delta test_ext |
|---|---|---|---|---|---|
| s0 | 1 | +0.00028 | -0.00177 | -0.00004 | +0.00035 |
| s0 | 3 | +0.00126 | -0.00431 | +0.00091 | +0.00211 |
| s0 | 5 | -0.00044 | -0.00233 | -0.00121 | +0.00163 |
| s0 | 10 | -0.00191 | +0.00349 | -0.00381 | +0.00213 |
| s1 | 1 | +0.00037 | -0.00296 | -0.00014 | +0.00008 |
| s1 | 3 | +0.00135 | -0.00581 | +0.00101 | +0.00148 |
| s1 | 5 | -0.00252 | -0.02107 | -0.00369 | -0.00196 |
| s1 | 10 | +0.00663 | -0.03466 | +0.00432 | +0.00800 |
| s2 | 1 | +0.00011 | -0.00278 | -0.00027 | +0.00024 |
| s2 | 3 | +0.00043 | -0.00796 | +0.00019 | +0.00094 |
| s2 | 5 | -0.00320 | -0.01887 | -0.00384 | -0.00216 |
| s2 | 10 | +0.00372 | -0.02618 | +0.00262 | +0.00612 |
| moyenne | 1 | +0.00025 | -0.00250 | -0.00015 | +0.00022 |
| moyenne | 3 | +0.00101 | -0.00603 | +0.00070 | +0.00151 |
| moyenne | 5 | -0.00205 | -0.01409 | -0.00291 | -0.00083 |
| moyenne | 10 | **+0.00282** | -0.01912 | **+0.00105** | **+0.00542** |

Valeurs absolues val_full a 10 lecons : s0 1.90758 (baseline 1.90949), s1 1.92232
(1.91569), s2 1.91085 (1.90713).

### 13.2 Suivi du top-1 val_full et test40

| lecons | top1 val_full moyen | delta top1 val_full | top1 test40 moyen | delta top1 test40 |
|---|---|---|---|---|
| 0 (baseline) | 0.2684 | 0 | 0.1715 | 0 |
| 1 | 0.2679 | -0.0005 | 0.1752 | +0.0036 |
| 3 | 0.2669 | -0.0015 | 0.1691 | -0.0024 |
| 5 | 0.2648 | -0.0036 | 0.1733 | +0.0018 |
| 10 | 0.2571 | **-0.0113** | 0.1715 | **0.0000** |

- **Top-1 val_full** : baisse monotone avec le nombre de lecons. Amplitude
  -0.0005 (1 lecon), -0.0015 (3), -0.0036 (5), -0.0113 (10). En relatif : -0.2 %,
  -0.6 %, -1.3 %, **-4.2 %**. Par graine a 10 lecons : -0.0105 (s0), -0.0123 (s1),
  -0.0112 (s2) : la baisse est stable et reelle sur les 3 graines. Elle est
  modeste jusqu'a 5 lecons, puis devient notable a 10 lecons : **pas acceptable
  en l'etat au-dela de 5 lecons** sur ce banc, et a surveiller des 3 lecons.
- **Top-1 test40** : pas de tendance claire. Moyenne +0.0036, -0.0024, +0.0018,
  0.0000 ; tres bruite entre graines (a 10 lecons : s0 -0.0055, s1 +0.0091,
  s2 -0.0036). Il ne montre pas la baisse systematique de val_full, mais test40
  n'est qu'un petit banc (40 phrases).
- Top-1 des autres bancs a 10 lecons (moyenne) : test_large -0.0112, test_ext
  -0.0121, meme ordre que val_full : la perte de precision du prochain jeton est
  donc generale a 10 lecons, meme quand le BPC s'ameliore ou reste proche.

### 13.3 Effet de correction a la 10e lecon et exceptions

Sur la 10e lecon (indice 9) :
- s0 : bonne 0.01892 -> 0.03042 (x1.61) ; mauvaise 0.00032 -> 0.00033 (x1.04,
  la mauvaise ne baisse pas : +3 % en absolu sur une probabilite deja tres basse).
- s1 : bonne 0.01943 -> 0.02549 (x1.31) ; mauvaise 0.00134 -> 0.00052 (x0.39).
- s2 : bonne 0.01909 -> 0.02578 (x1.35) ; mauvaise 0.00271 -> 0.00097 (x0.36).

La correction garde son effet relatif sur la bonne reponse et la mauvaise
(1.3 a 1.6x / 0.36 a 0.39x) sur 2 graines sur 3 ; sur s0 la mauvaise est si basse
(~3e-4) que le pas ne la fait plus baisser. Bilan des 48 executions : effet dans
le bon sens pour la bonne et la mauvaise reponse 47/48 (l'exception est cette
lecon 9 de s0 a 10 lecons).

### 13.4 Rollback et tests

- **Rollback bit-exact 48/48** (y compris les 3 executions a 10 lecons) : apres
  `VersionStore.rollback`, SHA256 des poids identique au depart et `torch.equal`
  vrai sur tous les tenseurs.
- `tests/test_axone_boucle.py` : **11/11 OK**.
  `check_axone_boucle.py` : verdict **`reussi` (10/10)**. Portes a zero inchangees.

### 13.5 Liste finale d'integration

**Fichiers a integrer (tous dans `agents/axone-boucle/`)** :
- `src/feedback.py` : correction contrastive (`wrong_answer`, `wrong_weight`,
  `wrong_cap`) ; parametres optionnels `anchor_alpha` (ancrage L2 decouple vers
  les poids de depart), `update_scope`, `head_rows`, `allowed_token_ids`
  (comportement par defaut inchange).
- `src/boucle.py` : passe `wrong_answer=answer` en correction si different.
- `src/raffinage.py` : raffinage autonome sans `expected` ; garder
  `refine_question_seed` (amorce question extractive) ; ecarter la piste 4
  ponderee et les autres variantes autonomes.
- `src/raffinage_supervise.py` : variante supervisee par gradient, isolee,
  utilise `expected`, non autonome (a ne pas utiliser comme raffinage).
- Tests : `tests/test_axone_boucle.py` (11 tests, dont
  `test_correction_contrastive_deux_effets`).
- Mesures et scripts : `mesures/mesures_{reelles,ameliorations,raffinage_autonome,raffinage_solide,retention,ancrage}.json` ;
  `src/mesurer_{reelles,ameliorations,raffinage_autonome,raffinage_solide,retention,ancrage}.py` ;
  `RAPPORT.md` sections 6 a 13.

**Commits de la branche `freebuff/axone-boucle-mesures`** (depuis `9683ae9`) :
`4e1c6ee` (mesures reelles B/C), `f153d71` (correction contrastive + raffinage
40 cas), `6567dc2` (raffinage autonome, section 8), `aae30dd` (raffinage autonome
solide, section 9), `66173fd` (retention, section 10), `10e475d` (ancrage L2 et
mise a jour partielle, section 11), `71c9727` (affinage anchor20/50, 5 lecons,
section 12), plus le commit de cette section 13.

**Reglage par defaut recommande** : correction contrastive
`lr=1e-3, steps=1, weight=1.0, wrong_weight=1.0` avec **`anchor_alpha = 0.1`**
(`anchor10`) : il garde 89 % de l'effet sur la bonne reponse et 92 % sur la
mauvaise, et divise le degat de retention par ~1,4 a ~1,5 a 1-3 lecons. Dans le
code, `apply_feedback` garde `anchor_alpha=0.0` par defaut (API et tests
inchanges) ; la boucle doit passer `anchor_alpha=0.1` explicitement.
Raffinage autonome : garder `refine_question_seed` uniquement.

**Verifications qui restent a faire sur les vrais bancs complets** :
- Retention sur les autres bancs complets du projet (bancs de la couche langue,
  palier 2, autres corpus) et sur des textes hors distribution, car ici on ne
  mesure que val_full + test40/test_large/test_ext.
- Qualite en aval (generation, exactitude) : le top-1 val_full baisse de 1.1
  point a 10 lecons (-4.2 % relatif) alors que le BPC ne se degrade pas de la
  meme facon ; il faut mesurer l'impact réel sur les taches.
- Series plus longues (au-dela de 10 lecons) et lecons variees : le rebond du
  degat a 10 lecons montre que 5 lecons n'est pas un plateau.
- Interaction avec like/dislike et distillation dans la boucle complete.
- Plus de 3 graines (seuls `ref_v6_s0/s1/s2.pt` existent ici).

### 13.6 Verdict

- **Le degat ne plafonne pas** : avec `anchor10`, val_full passe de +0.00025
  (1 lecon) a +0.00101 (3), -0.00205 (5), puis **+0.00282 (10)** ; test_ext
  +0.00022, +0.00151, -0.00083, **+0.00542** ; test_large revient a +0.00105 a
  10 lecons. Sur 3 graines, s1 (+0.00663 val_full) et s2 (+0.00372) se degradent
  a 10 lecons, s0 reste meilleur (-0.00191). Le creux a 5 lecons n'etait donc
  pas un plateau stable : **le degat repart a 10 lecons sur 2 graines sur 3**, et
  depasse le niveau de 3 lecons en moyenne. Seul test40 continue de s'ameliorer
  (-0.01912 a 10 lecons).
- **Top-1 val_full** : baisse monotone de -0.0005 (1) a -0.0113 (10), stable sur
  les 3 graines a 10 lecons (-0.0105, -0.0123, -0.0112). Amplitude ~4 % relatif a
  10 lecons : modeste jusqu'a 5 lecons (-1.3 %), **pas acceptable en l'etat a 10
  lecons**. Top-1 test40 : bruité, sans tendance (0.0000 en moyenne a 10 lecons).
- **Effet de correction** : conserve sur 2/3 graines a la 10e lecon ; 1 exception
  (s0, mauvaise reponse deja a ~3e-4 qui ne baisse pas). 47/48 executions avec
  les deux effets dans le bon sens.
- **Rollback bit-exact 48/48** ; tests 11/11 OK ; `check_axone_boucle.py`
  `reussi` (10/10). Recommandation : retenir `anchor_alpha=0.1` pour des series
  courtes (1 a 3 lecons, eventuellement 5) avec suivi du top-1, et ne pas
  considerer la retention comme acquise au-dela.
## 14. Ancrage plus fort sur 10 lecons (anchor30, anchor50) et regle pour series longues

Date : 21 decembre 2026. Branche : `freebuff/axone-boucle-mesures` (depuis
`3bda9cd`). Poids `ref_v6_s{0,1,2}.pt`, tokenizer BPE 1024, banque 305 lecons.
1 thread, pic RSS 0,449 Go (garde 5,80 Go respectee). Meme protocole que la
section 13 : 10 premieres lecons de test corrigees l'une apres l'autre, 3
graines, memes fenetres (val_full 4085 fenetres, test40, test_large, test_ext),
baselines de `mesures_retention.json`. Nouvelles mesures dans
`mesures/mesures_ancrage.json` (54 executions au total). Aucun temps machine
annonce.

### 14.1 Resultats a 10 lecons (ecarts moyens sur 3 graines vs baseline)

| reglage | delta val_full | delta test_ext | delta test_large | delta test40 | delta top1 val_full | top1 val_full absolu | effet garde (lecon 0) bonne / mauvaise |
|---|---|---|---|---|---|---|---|
| anchor10 | +0.00282 | +0.00542 | +0.00105 | -0.01912 | -0.0113 | 0.2571 | 89 % / 92 % |
| **anchor30** | **-0.00086** | **+0.00133** | **-0.00230** | -0.01593 | **-0.0088** | 0.2596 | 67 % / 75 % |
| **anchor50** | **-0.00568** | **-0.00411** | **-0.00678** | -0.01686 | **-0.0046** | 0.2638 | 46 % / 55 % |

Baseline val_full : s0 1.90949, s1 1.91569, s2 1.90713 bpc ; top1 val_full moyen
0.2684.

Par graine a 10 lecons (delta val_full / delta test_ext / delta top1 val ; effet
garde lecon 0 bonne/mauvaise) :

| graine | anchor30 | anchor50 |
|---|---|---|
| s0 | +0.00349 / +0.00709 / -0.0093 ; 67 % / 74 % | -0.00334 / -0.00067 / -0.0047 ; 46 % / 55 % |
| s1 | -0.00289 / -0.00168 / -0.0091 ; 67 % / 73 % | -0.00749 / -0.00665 / -0.0048 ; 46 % / 54 % |
| s2 | -0.00316 / -0.00141 / -0.0080 ; 67 % / 77 % | -0.00622 / -0.00502 / -0.0043 ; 47 % / 58 % |

Effet sur la 10e lecon (indice 9) :
- anchor30 : bonne x1.24 (s0), x1.25 (s1), x1.28 (s2) ; mauvaise x0.45, x0.49,
  x0.48. Les 10 corrections ont les deux effets dans le bon sens sur les 3
  graines.
- anchor50 : bonne x1.17, x1.18, x1.20 ; mauvaise x0.56, x0.61, x0.60. Les 10
  corrections ont les deux effets dans le bon sens sur les 3 graines.
- Test40 top1 : bruité, sans tendance (anchor30 moyenne 0.0000, anchor50 +0.0012 ;
  signes opposes selon la graine).

### 14.2 Lecture honnete

- **anchor30 ne fait pas disparaitre le degat de 10 lecons, mais l'annule en
  moyenne.** val_full moyen passe de +0.00282 (anchor10) a -0.00086 (legerement
  meilleur que la baseline), test_ext de +0.00542 a +0.00133, test_large de
  +0.00105 a -0.00230. Mais 2 graines sur 3 seulement s'ameliorent : s0 reste
  degrade (+0.00349 val_full, +0.00709 test_ext). Le top-1 val_full perd encore
  0.0088 (-3.3 % relatif) au lieu de 0.0113 : ameliore, pas regle. Effet de
  correction : 67 % sur la bonne reponse et 75 % sur la mauvaise, donc en dessous
  du critere de 80 % ; l'effet relatif sur la 10e lecon reste net (bonne x1.25,
  mauvaise x0.48) et les 30 corrections (3 graines x 10 lecons) ont le bon signe.
- **anchor50 supprime le degat de 10 lecons sur les 3 graines** (val_full
  -0.00568, test_ext -0.00411, test_large -0.00678 : les 3 graines meilleures que
  la baseline) et reduit la perte de top-1 val_full a 0.0046 (-1.7 % relatif).
  Mais il ne garde que 46 % de l'effet sur la bonne reponse et 55 % sur la
  mauvaise ; la hausse de la bonne reponse reste faible (x1.17 a x1.20 sur la 10e
  lecon). C'est le choix « protection d'abord », pas « correction intacte ».
- **Aucun des deux ne tient les deux bouts** : ni anchor30 ni anchor50 ne garde
  au moins 80 % de l'effet tout en supprimant le degat a 10 lecons.
- **Rollback bit-exact 54/54** (y compris les 6 nouvelles executions a 10 lecons) :
  apres `VersionStore.rollback`, SHA256 des poids identique au depart et
  `torch.equal` vrai sur tous les tenseurs. Effets dans le bon sens pour la bonne
  et la mauvaise reponse : 53 executions sur 54 (l'unique exception reste la
  lecon 9 de s0 avec anchor10, mauvaise reponse deja a ~3e-4).

### 14.3 Regle proposee pour les series longues

Regle simple, un seul parametre `anchor_alpha` dans `apply_feedback` :

- **1 a 5 lecons : `anchor_alpha = 0.1`** (`anchor10`) : il garde 89 % de l'effet
  sur la bonne reponse et 92 % sur la mauvaise, avec un degat faible jusqu'a
  3 lecons (+0.00101 val_full) et un creux a 5 lecons (-0.00205) ; le top-1
  val_full perd au plus 0.0036 (-1.3 %).
- **6 lecons et plus : `anchor_alpha = 0.3`** (`anchor30`) : a 10 lecons, il
  ramene le degat BPC moyen a ~zero (val_full -0.00086, test_ext +0.00133) et le
  top-1 val_full a -0.0088, en gardant ~2/3 de l'effet. Reserve claire : 1 graine
  sur 3 (s0) reste degradee et le top-1 val_full baisse encore de 3.3 %.
- Si la priorite est la retention pure (par exemple banc fige critique), passer a
  `anchor_alpha = 0.5` (`anchor50`) : degat nul sur les 3 graines a 10 lecons et
  top-1 val_full -0.0046, au prix de 46-55 % de l'effet de correction conserve.
- Utilisation simple : la boucle choisit `anchor_alpha = 0.1 if n_lessons <= 5
  else 0.3` et le passe a `apply_feedback` (le defaut du code reste 0.0 pour
  l'API et les tests). Aucun autre changement, aucun nouveau module.

### 14.4 Liste d'integration mise a jour

- Fichiers (inchanges depuis la section 13) : `src/feedback.py` (correction
  contrastive + `anchor_alpha`), `src/boucle.py` (`wrong_answer`),
  `src/raffinage.py` (`refine_question_seed` seul), `src/raffinage_supervise.py`
  (isole, non autonome), `tests/test_axone_boucle.py` (11 tests), 6 scripts
  `src/mesurer_*` et leurs JSON dans `mesures/`, `RAPPORT.md` sections 6 a 14.
- Commits de la branche `freebuff/axone-boucle-mesures` : `4e1c6ee`, `f153d71`,
  `6567dc2`, `aae30dd`, `66173fd`, `10e475d`, `71c9727`, `3bda9cd`, plus le commit
  de cette section 14.
- Reglage recommande : correction contrastive `lr=1e-3, steps=1, weight=1.0,
  wrong_weight=1.0` avec `anchor_alpha = 0.1` pour 1 a 5 lecons, `0.3` pour 6
  lecons et plus (`0.5` si priorite retention pure, au prix de l'effet) ; raffinage
  autonome : `refine_question_seed` seul.
- Verifications encore attendues sur les vrais bancs complets : autres bancs du
  projet et textes hors distribution ; qualite en aval (top-1 et exactitude) ;
  series au-dela de 10 lecons ; interaction avec like/dislike et distillation ;
  plus de 3 graines.

### 14.5 Verdict

- **Partiel.** `anchor30` a 10 lecons annule le degat BPC en moyenne (val_full
  -0.00086, test_ext +0.00133) mais pas sur les 3 graines (s0 reste a +0.00349 /
  +0.00709) et le top-1 val_full perd encore 0.0088 (-3.3 %) ; il ne garde que
  67 % / 75 % de l'effet. `anchor50` supprime le degat sur les 3 graines et
  ramene la perte de top-1 a 0.0046, mais ne garde que 46 % / 55 % de l'effet.
- **Regle retenue : `anchor_alpha = 0.1` pour 1 a 5 lecons, `0.3` au-dela (avec
  suivi du top-1 et reserve sur s0) ; `0.5` seulement si la retention prime.**
  Un seul parametre a passer a `apply_feedback`, donc usage simple.
- Rollback bit-exact 54/54 ; tests 11/11 OK ; `check_axone_boucle.py` verdict
  `reussi` (10/10). Portes a zero inchangees.
## 15. Correction de l'ancrage : ancre figee aux poids v6 d'origine (grille complete, 1 a 10 lecons)

Date : 22 decembre 2026. Branche : `freebuff/axone-boucle-mesures` (depuis
`c2da6a6`). Poids `ref_v6_s{0,1,2}.pt`, tokenizer BPE 1024, banque 305 lecons.
1 thread, pic RSS 0,5054 Go (garde 5,80 Go respectee). Aucune mesure de temps
machine annoncee (la tranche lourde tourne en parallele). 24 nouveaux runs
(2 ancrages x 4 longueurs x 3 graines) ; `mesures/mesures_ancrage.json` contient
maintenant 78 executions (54 des sections 11 a 14 + 24 de cette section).
Protocole inchange : correction contrastive (1 pas, lr 1e-3, `wrong_weight=1.0`,
`wrong_answer` = sortie gloutonne reelle avant correction), memes fenetres
(val_full 4085 fenetres, test40, test_large, test_ext), baselines de
`mesures_retention.json`.

### 15.1 Defaut corrige et mecanisme

- **Defaut** : dans `apply_feedback`, `anchor_sd` etait recapture a chaque appel.
  Sur une serie, la lecon 2 ancrait donc vers les poids apres la lecon 1, la
  lecon 3 vers les poids apres la lecon 2, etc. L'ancre n'etait plus les poids
  v6 d'origine.
- **Correction** : nouvelle fonction `capture_anchor_state(model)` (copies
  detachees des parametres) ; nouveaux parametres optionnels de `apply_feedback` :
  `anchor_to="original"` + `anchor_state` (ancre figee, capturee une seule fois
  au debut de la serie et identique pour toutes les lecons). Avec
  `anchor_to="original"`, `anchor_state` est obligatoire (sinon `ValueError` :
  pas de recapture silencieuse). Sans `anchor_to` (defaut `None`), le
  comportement historique est inchange (recapture au debut de l'appel ; API et
  tests compatibles).
- `run_boucle` transmet aussi `anchor_alpha`, `anchor_to`, `anchor_state` a
  `apply_feedback` (parametres optionnels, defauts inchanges).
- `mesurer_ancrage.py` : modes `fixed10` (alpha 0,1) et `fixed30` (alpha 0,3)
  qui capturent l'ancre une seule fois aux poids v6 d'origine avant la premiere
  lecon. Le `VersionStore` est isole par run pour les nouveaux modes
  (`versions/ancrage_fixe/s{seed}_{mode}_k{k}`) afin que des runs paralleles ne
  melangent pas leurs journaux de versions.
- Test ajoute : `test_ancrage_ancre_figee` (l'ancre ne bouge pas sur 3 lecons,
  alpha = 1 restaure exactement les poids d'origine, absence d'`anchor_state`
  refusee, comportement historique inchange). `tests/test_axone_boucle.py`
  passe a 12 tests.

### 15.2 Grille complete avec ancre figee

Ecarts moyens sur 3 graines vs baseline de la meme graine (delta positif =
degradation du BPC ; delta top-1 negatif = baisse de la precision). « Effet
garde » = part de l'effet de la correction pleine conservee sur la lecon 0
(hausse de la bonne reponse / baisse de la mauvaise).

| ancrage | lecons | delta val_full | delta test40 | delta test_large | delta test_ext | delta top1 val_full | effet garde (lecon 0) bonne / mauvaise |
|---|---|---|---|---|---|---|---|
| ancre figee alpha 0,1 (`fixed10`) | 1 | +0.000251 | -0.002503 | -0.000153 | +0.000222 | -0.000468 | 89 % / 92 % |
| `fixed10` | 3 | +0.000678 | -0.005528 | +0.000445 | +0.001136 | -0.001286 | 89 % / 92 % |
| `fixed10` | 5 | -0.003793 | -0.013340 | -0.004499 | -0.002710 | -0.002450 | 89 % / 92 % |
| `fixed10` | 10 | **-0.003509** | **-0.012530** | **-0.004682** | **-0.001512** | **-0.006794** | **89 % / 92 %** |
| ancre figee alpha 0,3 (`fixed30`) | 1 | +0.000087 | -0.002027 | -0.000225 | +0.000064 | -0.000284 | 67 % / 75 % |
| `fixed30` | 3 | -0.000121 | -0.003803 | -0.000198 | +0.000180 | -0.000772 | 67 % / 75 % |
| `fixed30` | 5 | -0.004854 | -0.010458 | -0.005260 | -0.004192 | -0.000956 | 67 % / 75 % |
| `fixed30` | 10 | **-0.006636** | **-0.009325** | **-0.007095** | **-0.005764** | **-0.001128** | 67 % / 75 % |

Baselines val_full : s0 1.90949, s1 1.91569, s2 1.90713 bpc ; top1 val_full
moyen 0.2684. Top-1 test40 (moyenne) : +0.0036, -0.0024, +0.0024, +0.0006 pour
`fixed10` et +0.0024, -0.0006, -0.0018, +0.0012 pour `fixed30` : bruite, signes
opposes selon la graine, sans tendance.

- **Comparaison directe a 10 lecons (alpha 0,1)** : l'ancre recapturee de la
  section 13 donnait val_full +0.002816, test_ext +0.005418, test_large
  +0.001050, top1 -0.011330. Avec l'ancre figee : val_full **-0.003509**,
  test_ext **-0.001512**, test_large **-0.004682**, top1 **-0.006794**. Les
  valeurs reproduisent la verification independante (-0.003509 / -0.001512 /
  -0.004682 / -0.006794).
- **Comparaison a 10 lecons (alpha 0,3)** : l'ancien `anchor30` donnait val_full
  -0.00086, test_ext +0.00133, test_large -0.00230, top1 -0.0088. Avec l'ancre
  figee : val_full -0.006636, test_ext -0.005764, test_large -0.007095, top1
  -0.001128 (-0,4 % relatif).
- **Par graine a 10 lecons avec `fixed10`** (delta val_full / test_ext /
  test_large / test40 / top1 val) :
  - s0 : +0.000377 / +0.003636 / -0.000523 / +0.012768 / -0.007380 ;
  - s1 : -0.005765 / -0.004647 / -0.007631 / -0.028064 / -0.006935 ;
  - s2 : -0.005138 / -0.003525 / -0.005893 / -0.022294 / -0.006066.
  La moyenne est tiree par s1 et s2 ; s0 reste legerement degrade sur val_full,
  test_ext et test40. Avec `fixed30`, les 3 graines sont meilleures que la
  baseline sur val_full, test_large, test_ext et test40 (top1 : -0.0017, -0.0006,
  -0.0011).
- **Effet de correction** : sur les 24 nouveaux runs, **114/114 lecons** ont la
  bonne reponse qui monte ET la mauvaise qui baisse (dont 30/30 a 10 lecons pour
  chaque alpha ; l'exception s0/lecon 9 de l'ancien `anchor10` disparait). Sur la
  derniere lecon a 10 lecons : `fixed10` bonne x1.29 a x1.34, mauvaise x0.48 a
  x0.56 ; `fixed30` bonne x1.23 a x1.27, mauvaise x0.66 (s0), x0.84, x0.91
  (baisse faible sur s1/s2). L'effet garde sur la lecon 0 est identique a
  l'ancien reglage (l'ancre est la meme au premier appel) : 89 % / 92 % pour
  alpha 0,1 ; 67 % / 75 % pour alpha 0,3.
- **Rollback bit-exact 24/24** sur les nouveaux runs (SHA256 des poids identique
  au depart apres `VersionStore.rollback` et `torch.equal` vrai sur tous les
  tenseurs), soit **78/78** avec les 54 executions des sections 11 a 14. Les
  poids changent bien a chaque run (24/24).

### 15.3 Regle finale simple

**Une seule valeur : `anchor_alpha = 0.1` avec une ancre figee capturee une fois
aux poids v6 d'origine au debut de la serie.** La regle par nombre de lecons de
la section 14 (`0.1` jusqu'a 5, `0.3` au-dela) est abandonnee : elle corrigeait
un defaut d'ancre, pas un besoin de changer d'alpha avec la longueur.

Pourquoi :

- Avec l'ancre figee, alpha 0,1 ne degrade plus les bancs a 10 lecons : val_full
  -0.003509, test_ext -0.001512, test_large -0.004682 (-0.00015 a +0.00068 de 1
  a 3 lecons, puis -0.0027 a -0.0038 a 5 lecons). Il n'y a plus de « degat de 10
  lecons » a compenser par un alpha plus fort.
- C'est le seul reglage qui garde au moins 80 % de l'effet de correction (89 %
  sur la bonne reponse, 92 % sur la mauvaise), avec 114/114 lecons dans le bon
  sens sur toute la grille.
- alpha 0,3 reste utile seulement si la retention et le top-1 priment : il
  ameliore encore val_full (-0.006636) et divise la perte de top-1 par ~6
  (-0.001128 au lieu de -0.006794), mais ne garde que 67 % / 75 % de l'effet et
  affaiblit la correction sur les dernieres lecons (mauvaise x0.66 a x0.91 a 10
  lecons). Ce n'est pas un reglage lie a la longueur.

Utilisation (une fois par serie, puis le meme `anchor_state` a chaque lecon) :

```python
from feedback import capture_anchor_state
anchor = capture_anchor_state(model)            # une seule fois, aux poids v6
apply_feedback(model, tok, q, "correction", bonne,
               wrong_answer=mauvaise, anchor_alpha=0.1,
               anchor_to="original", anchor_state=anchor)
```

Ou via `run_boucle(..., anchor_alpha=0.1, anchor_to="original",
anchor_state=anchor)`. Les defauts du code restent `anchor_alpha=0.0` et
`anchor_to=None` (API et tests inchanges) ; la boucle doit passer l'ancre figee
explicitement.

### 15.4 Ce qui reste incertain

- **s0 a 10 lecons avec alpha 0,1** reste degrade sur val_full (+0.000377),
  test_ext (+0.003636) et test40 (+0.012768) ; la moyenne (-0.003509 /
  -0.001512) vient de s1 et s2.
- **Top-1 val_full** baisse encore avec le nombre de lecons : -0.0005 (1),
  -0.0013 (3), -0.0025 (5), -0.0068 (10, soit -2,5 % relatif), stable sur les 3
  graines a 10 lecons. Le BPC s'ameliore mais la precision du prochain jeton
  continue de perdre un peu ; aucune mesure de qualite en aval (generation,
  exactitude) n'est faite ici.
- Toujours 3 graines (`ref_v6_s0/s1/s2.pt`), 4 bancs, 10 lecons maximum, lecons
  du split test de la banque. Restent a verifier : autres bancs du projet et
  textes hors distribution, series de plus de 10 lecons, interaction avec
  like/dislike et distillation, plus de 3 graines.
- La nouvelle ancre est testee sur les modes `fixed10`/`fixed30` seulement ; les
  anciennes entrees `anchor*` de `mesures_ancrage.json` gardent le comportement
  historique (ancre recapturee) et servent de comparaison.

### 15.5 Liste d'integration mise a jour

- `src/feedback.py` : ajout de `capture_anchor_state(model)` ; `apply_feedback`
  accepte `anchor_to` et `anchor_state` (`anchor_to="original"` exige
  `anchor_state` ; defaut inchange).
- `src/boucle.py` : `run_boucle` transmet `anchor_alpha`, `anchor_to`,
  `anchor_state` a la correction (optionnels, defauts inchanges).
- `src/mesurer_ancrage.py` : modes `fixed10`/`fixed30`, ancre capturee une fois,
  `VersionStore` isole par run, meta mise a jour.
- `tests/test_axone_boucle.py` : 12 tests (dont `test_ancrage_ancre_figee`).
- `mesures/mesures_ancrage.json` : 78 executions (54 anciennes + 24 avec ancre
  figee), pic RSS 0,5054 Go.
- `RAPPORT.md` : sections 6 a 15 (la section 15 remplace la regle de la
  section 14.3).
- Commits de la branche `freebuff/axone-boucle-mesures` : `4e1c6ee`, `f153d71`,
  `6567dc2`, `aae30dd`, `66173fd`, `10e475d`, `71c9727`, `3bda9cd`, `c2da6a6`,
  plus le commit de cette section 15.
- **Reglage par defaut recommande** : correction contrastive `lr=1e-3, steps=1,
  weight=1.0, wrong_weight=1.0` avec **`anchor_alpha = 0.1` et ancre figee**
  (`capture_anchor_state` une fois au debut de la serie,
  `anchor_to="original"`, meme `anchor_state` a chaque lecon). `anchor_alpha=0.3`
  seulement si la retention/le top-1 priment, au prix de l'effet. Raffinage
  autonome : `refine_question_seed` seul.
- Verifications encore attendues sur les vrais bancs complets : autres bancs du
  projet et textes hors distribution ; qualite en aval (top-1 et exactitude) ;
  series au-dela de 10 lecons ; interaction avec like/dislike et distillation ;
  plus de 3 graines.

### 15.6 Verdict

- **Reussi sur le defaut et la regle.** L'ancre figee aux poids v6 d'origine
  supprime le faux « degat de 10 lecons » : avec alpha 0,1 on passe de +0.002816
  a -0.003509 (val_full), +0.005418 a -0.001512 (test_ext), -0.011330 a
  -0.006794 (top1), avec 114/114 lecons ayant les deux effets dans le bon sens
  et un rollback bit-exact 24/24 (78/78 au total). Une seule valeur d'alpha
  suffit : `anchor_alpha = 0.1` avec ancre figee, qui garde 89 % / 92 % de
  l'effet.
- **Partiel sur la retention par graine et le top-1.** A 10 lecons, s0 reste
  legerement degrade (+0.000377 val_full, +0.003636 test_ext, +0.012768 test40)
  et le top1 val_full perd encore 0.0068 (-2,5 % relatif) sur les 3 graines.
  alpha 0,3 corrige ces deux points (val_full -0.006636, top1 -0.001128) mais ne
  garde que 67 % / 75 % de l'effet de correction : c'est un choix de priorite,
  pas une regle de longueur.
- Rollback bit-exact 78/78 ; tests 12/12 OK ; `check_axone_boucle.py` verdict
  `reussi` (10/10). Portes a zero inchangees.
