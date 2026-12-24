# Rapport — couche expérimentale enfichable sur v7 (premier mécanisme : NAB)

Branche `freebuff/couche-experimentale`, créée depuis `freebuff/confirmation-v7`
(`a621754`, qui contient le défaut v7 `ls005` et les bancs indépendants
`wiki_ext` / `wiki_large` récupérés de `freebuff/verification-sprint` `77dfb35`).
Dossier : `agents/couche-experimentale/`.
Machine locale DESKTOP-K9A2S55, 1 thread. Aucun poids ni `__pycache__` versionné.

## 1. Ce qui a été lu

- `agents/invention-couche-calcul/RAPPORT.md` et `CONCEPT_NAB.md`, `CONCEPT_SURSAUT.md`,
  `CONCEPT_VITAL.md` (commit `00272cb`) : NAB mesuré sur bancs wiki (6 graines, 400 pas
  gelés, socle gelé), SURSAUT et VITAL non testés.
- `agents/confirmation-v7/RAPPORT.md` (commit `9e54ea4` + défaut `a621754`) :
  `ls005` retenu comme défaut v7, protocole ordre B 600 pas joints + 800 pas gelés,
  bancs `wiki_ext` (232 phrases, 10 800 jetons) et `wiki_large` (116 phrases, 4 611 jetons).
- `agents/assemblage-v7/RAPPORT.md` (commit `8b81dc4`) : pont dense `48→384→48` GELU
  + porte 48, 37 440 p de pont, 642 978 p totales, lissage 0,05 par défaut.
- `agents/systeme-deux-phases/RAPPORT.md` (commit `9b70a6a`) : règles de Timothée
  (1 thread, garde mémoire, identité au bit près, checkpoint/reprise).
- Code v7 relu : `agents/confirmation-v7/src/v7_arms.py` (`PulseConfirm`,
  `DEFAULT_ARM = "ls005"`), `v7_model.py` (`PulseConfirm` fabrique le pont dense 384 +
  `label_smoothing = 0.05`), `mesurer_v7.py` (ordre B, éval wiki en CE non lissée),
  prototype NAB `agents/invention-couche-calcul/src/model_nab.py`.

## 2. Ce qui est construit

Dossier `agents/couche-experimentale/` :

| fichier | rôle |
|---|---|
| `src/couche.py` | interface de couche, mécanisme NAB, emplacements, wrapper `PulseV7Couche` |
| `src/common.py` | chemins, garde mémoire 5,80 Go, tokenizer, bancs SHA-256, éval en CE non lissée |
| `src/mesurer_couche.py` | protocole apparié 400 pas en deux phases + agrégat statistique |
| `tests/test_couche.py` | 8 tests unitaires exécutables |
| `bench/`, `assets/`, `vendor/socle_e1/` | copies SHA-256 vérifiées (bancs, tokenizer, socle) |
| `.gitignore` | `work/`, poids, `__pycache__` |

### Interface de la couche

- `PulseV7Couche(base, arm="ls005", layer="none", layer_kwargs=None)`.
- Un mécanisme implémente `ExperimentalLayer` : entrée `x` de forme `(B, L, 48)`,
  sortie `{"delta": (B, L, 48), "aux": scalaire optionnel}`. Le delta est multiplié
  par une porte vectorielle `gate` de 48 valeurs **initialisée à zéro** (couche active).
- Drapeau `layer` : `"none"` (défaut) délègue directement au forward `PulseConfirm`
  v7, inchangé ; tout autre nom insère `h = h + couche(h)` juste après le pont v7,
  sans toucher au pont ni au reste du socle.
- Emplacements déclarés : `none`, `nab` (branché), `sursaut`, `vital`, `head`,
  `memoire_rapide` (contrat identique, construction volontairement en
  `NotImplementedError` tant qu'ils ne sont pas branchés).

### Premier mécanisme branché : NAB

Choix argumenté : NAB est le seul des trois concepts dont le coût est déjà entièrement
spécifié et dont la sortie est un delta résiduel pur (entrée `x`, sortie `delta`), donc
il s'insère sans modifier le pont v7. SURSAUT réutilise une seconde passe du pont ;
VITAL demande un état d'usage et un ré-adressage entre pas (et un run plus long pour
être jugé). NAB reste un concept mesuré sur l'ancien protocole (400 pas, socle gelé) ;
il n'a jamais été testé comme couche ajoutée sur le protocole v7 à deux phases et
avec lissage 0,05.

Différence assumée avec le prototype NAB d'origine : porte initialisée à **0** (et non
0,1), exigence d'identité au bit près au départ. Le reste est identique : pool de
512 neurones, top-128, poids `128 · softmax(s_J)`, GELU, sortie `v_j`, perte
d'équilibrage `aux` (poids 0,01 optionnel).

### Coûts mesurés par les tests (convention v7)

| bras | params base | params pont | params couche | total | MACs linéaires / jeton | ratio vs v7 |
|---|---:|---:|---:|---:|---:|---:|
| v7 seul (`layer=none`) | 605 538 | 37 440 | 0 | 642 978 | 634 819,5 | ×1,0000 |
| v7 + NAB (512 / 128) | 605 538 | 37 440 | 74 944 | 717 922 | 671 683,5 | ×1,0581 |

NAB : 24 576 MACs (routeur) + 6 144 (entrée des 128 neurones actifs) + 6 144
(sortie des 128 actifs) = 36 864 MACs/jeton, comme le pont dense 384. Convention :
hors biais, LayerNorm, GELU, softmax, top-k et multiplication par la porte ; backward
≈ 2× forward. Activé, NAB ajoute 74 944 p (+11,7 % des paramètres totaux) et
+5,81 % de MACs totaux ; désactivé, coût nul.

## 3. Ce qui est mesuré — tests unitaires et essai de fumée

### Tests unitaires — 8/8 OK

Commande :

```bash
cd agents/couche-experimentale
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 python tests/test_couche.py
```

Sortie observée :

```
OK  test_flag_off_is_v7_bit_exact
OK  test_default_v7_class_identical
OK  test_zero_gate_bit_exact_and_nonzero_changes
OK  test_params_and_macs
OK  test_nab_topk_gradient_causality
OK  test_phase1_joint_phase2_frozen
OK  test_state_dict_roundtrip
OK  test_slots_declared
TESTS COUCHE OK : 8/8
```

Ce que ces tests vérifient :

1. `layer="none"` : logits identiques **au bit près** (comparaison des octets int32)
   à `PulseConfirm(arm="ls005")`, params 642 978, `label_smoothing = 0.05`.
2. `PulseConfirm(ls005)` = `PulseV7(d_mlp384, label_smoothing=0.05)` au bit près.
3. `layer="nab"` avec porte exactement nulle : logits identiques au bit près à v7
   (écart max 0,0 sur les octets) ; le pont v7 du bras est identique à celui du
   contrôle ; porte forcée à 0,05 : la sortie change.
4. Params/MACs : 74 944 p et 36 864 MACs/jeton pour NAB, total 717 922 p et
   671 683,5 MACs/jeton (×1,0581), 0 p / 0 MAC désactivé.
5. NAB : top-16 exact sur 64 neurones, `aux` fini, gradient de tâche nul sur les
   neurones non sélectionnés (entrées et sorties), gradient non nul sur les
   sélectionnés, pas de couplage entre positions (causalité par position).
6. Deux phases : phase 1 conjointe (socle, pont et couche bougent, porte sort de 0,
   gradient non nul sur le socle) ; phase 2 gelée (gradient nul sur le socle, socle
   strictement inchangé au bit près, pont et couche bougent).
7. `state_dict` aller-retour strict avec la couche, logits identiques au bit près.
8. Emplacements `sursaut`, `vital`, `head`, `memoire_rapide` non branchés ; nom
   inconnu refusé.

### Essai de fumée du script de mesure (2 pas, non une mesure)

Le script de mesure a été essayé avant la campagne sur 2 pas (1 joint + 1 gelé), sortie
dans `work/` non versionné : RC = 0, ~7–8 s par bras, RSS ≈ 0,54–0,60 GiB.

## 4. Mesure appariée 400 pas — contrôle `none` contre NAB

### Protocole exécuté (décision de Timothée du 24/12/2026)

- Socle `base_s{seed}.pt` (605 538 p, 2800 pas), graines 0, 1, 2.
- 400 pas en ordre B réduit : 200 pas joints (batchs 3601..3800, socle dégelé
  lr 1,5e-3, pont et couche lr 3e-3) puis 200 pas gelés (batchs 2801..3000, socle
  gelé, pont et couche lr 3e-3).
- AdamW wd 0,01, clip 1,0, batch 8, séquence 128, lissage 0,05 (défaut v7), évaluation
  en CE non lissée sur `wiki_ext` (232 phrases, 10 800 jetons) et `wiki_large`
  (116 phrases, 4 611 jetons).
- Contrôle `layer="none"` (v7 par défaut) et bras `layer="nab"` : mêmes socles, mêmes
  graines, mêmes lots, mêmes pas, même lr. Seule différence : le bras ajoute la couche
  NAB et sa perte d'équilibrage (poids 0,01).
- Avant chaque run, vérification par `tasklist` qu'aucun processus Python externe ne
  tourne ; attente sinon, sans jamais tuer de processus. La machine a été occupée par
  d'autres agents entre 14:16 et 16:02 ; les runs ont été lancés dans les créneaux
  libres : `none` s0 15:52:29, `none` s1 15:55:06, `none` s2 15:57:43, `nab` s0
  16:02:55, `nab` s1 16:06:27, `nab` s2 16:10:00. Un lanceur externe léger (27 Mo) est
  apparu pendant `nab` s1 ; aucun entraînement externe lourd n'a été observé pendant
  les runs. Aucun processus externe n'a été touché.
- Tous les runs : RC = 0, durée totale 151,2–206,8 s (sous 5 min), garde 5,80 Go
  respectée (RSS max 0,613 GiB), `wall_guard_ok_300s = true` pour les 6 runs.

### Résultats par graine (bpc, plus bas = mieux)

| graine | contrôle `wiki_ext` | NAB `wiki_ext` | Δ `wiki_ext` | contrôle `wiki_large` | NAB `wiki_large` | Δ `wiki_large` |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 3,288152 | 3,288290 | **+0,000138** | 3,043296 | 3,042453 | **−0,000843** |
| 1 | 3,291372 | 3,290686 | **−0,000686** | 3,069307 | 3,068561 | **−0,000746** |
| 2 | 3,251538 | 3,248201 | **−0,003337** | 3,028471 | 3,025009 | **−0,003463** |
| moyenne | 3,277021 | 3,275726 | **−0,001295** | 3,047025 | 3,045341 | **−0,001684** |

Δ = NAB − contrôle (négatif = NAB meilleur).

### Écart apparié (n = 3, Student df = 2)

| banc | Δ moyen | SE | t | p bilatéral | graines gagnantes | % relatif |
|---|---:|---:|---:|---:|---:|---:|
| `wiki_ext` | −0,001295 | 0,001048 | −1,24 | 0,3422 | 2/3 | −0,040 % |
| `wiki_large` | −0,001684 | 0,000890 | −1,89 | 0,1990 | 3/3 | −0,055 % |

### Santé du routeur NAB (512 neurones, top-128, 400 pas, 52 428 800 sélections)

| graine | neurones morts | entropie normalisée | charge min | charge max | `aux` moyen |
|---:|---:|---:|---:|---:|---:|
| 0 | 0 (0,0 %) | 0,99988 | 0,00175 | 0,00223 | 1,00665 |
| 1 | 0 (0,0 %) | 0,99991 | 0,00170 | 0,00220 | 1,00603 |
| 2 | 0 (0,0 %) | 0,99989 | 0,00169 | 0,00223 | 1,00659 |

Charge uniforme attendue : 1/512 = 0,001953. Le routeur est sain : aucun neurone mort,
entropie quasi maximale, équilibrage `aux` ≈ 1,007 (≤ 1,05).

### Temps par pas (indicatif, machine partagée)

| graine | contrôle total (s) | NAB total (s) | contrôle joint / gelé (s/pas) | NAB joint / gelé (s/pas) |
|---:|---:|---:|---:|---:|
| 0 | 151,9 | 206,2 | 0,4746 / 0,2561 | 0,6191 / 0,3752 |
| 1 | 151,2 | 206,8 | 0,4729 / 0,2547 | 0,6202 / 0,3788 |
| 2 | 161,6 | 205,0 | 0,5073 / 0,2698 | 0,6210 / 0,3694 |

Les temps par pas sont homogènes entre graines et proches des ordres de grandeur des
rapports v7 (le run `none` s2 est un peu plus lent, 0,507 s/pas joint). Aucune
conclusion de vitesse n'est tirée : la machine était partagée et aucun chronométrage
au calme n'a été fait. Observation à titre indicatif seulement : le bras NAB prend
≈ 1,3× à 1,5× le temps par pas du contrôle, cohérent avec le ramassage `gather` déjà
signalé dans le rapport NAB.

### Lecture

- La direction moyenne est favorable à NAB sur les deux bancs (−0,0013 bpc sur
  `wiki_ext`, −0,0017 sur `wiki_large`), avec 2/3 et 3/3 graines gagnantes.
- Mais l'effet est **petit en absolu** (~0,04–0,055 % relatif) et **non significatif**
  à n = 3 (p = 0,342 sur `wiki_ext`, p = 0,199 sur `wiki_large`). L'erreur-type est du
  même ordre que l'écart moyen. La graine 0 perd légèrement sur `wiki_ext`
  (+0,000138).
- Le gain n'est donc pas démontré sur ce protocole. Il n'y a pas non plus de
  dégradation claire : le résultat est dans le bruit à cette puissance.
- Ce chiffre est une **mesure indépendante du protocole réduit 400 pas à 3 graines**.
  Il ne juge pas NAB sur le protocole complet 600 + 800 pas : la question NAB est
  traitée dans un autre chat (6 graines contre `base384`, favorables ; protocole
  complet en cours).

## 5. Ce qui n'est pas mesuré

- SURSAUT, VITAL, tête et mémoire rapide : emplacements déclarés, non branchés.
  Décision de Timothée (24/12/2026) : SURSAUT et VITAL sont clos par l'autre chat
  (SURSAUT rejeté, VITAL ne bat pas NAB) ; aucun des deux ne sera branché ici.
- Le protocole complet 600 + 800 pas : il est le **juge final** et se déroule dans
  l'autre chat ; ce dossier ne l'exécute pas.
- Graines 3–5 : non financées ici, décision de Timothée : la question NAB est traitée
  dans l'autre chat.
- Autres lr, balayage de `n_neurons`, `top_k`, `aux_weight`, porte initialisée à une
  valeur non nulle ; chronométrage au calme ; génération ou long run.

## 6. Verdict honnête

**Partiel.** Le protocole apparié demandé a été exécuté proprement : 6 runs sur 6
réussis (RC = 0), sous 5 min, garde mémoire respectée, contrôle et bras appariés au
bit près au départ, routeur NAB sain (0 neurone mort, entropie 0,9999, `aux` 1,007).
Mais l'effet mesuré de NAB comme couche ajoutée sur v7 est **non démontré** :
−0,0013 bpc sur `wiki_ext` (2/3, p = 0,342) et −0,0017 bpc sur `wiki_large`
(3/3, p = 0,199), dans le bruit à 3 graines et très petit en absolu, pour +74 944 p
(+11,7 %), +5,81 % de MACs et un temps par pas plus élevé. Ce n'est pas un succès
pour l'hypothèse de gain de NAB dans cette configuration, et ce n'est pas un échec
franc (la moyenne va dans le bon sens sur les deux bancs). Rien n'est maquillé :
tous les chiffres viennent des JSON commités dans `mesures/`.

Ce dossier reste une **mesure indépendante du protocole réduit 400 pas** ; le verdict
sur NAB sur le protocole complet vient de l'autre chat.

## 7. Décisions prises par Timothée (24/12/2026)

1. On accepte « NAB ajouté à v7 : pas de gain établi sur le protocole réduit à
   3 graines ». Aucune graine 3–5 n'est financée ici : la question NAB est traitée
   dans l'autre chat (6 graines contre `base384`, favorables ; protocole complet
   600 + 800 pas en cours). Ce résultat reste utile comme mesure indépendante.
2. SURSAUT et VITAL ne seront pas branchés : clos par l'autre chat (SURSAUT rejeté,
   VITAL ne bat pas NAB).
3. Le **protocole réduit 400 pas** (200 joints + 200 gelés) est conservé comme
   **pré-test de dépistage** ; le **protocole complet 600 + 800 pas** est le
   **juge final**.
4. Le chantier `couche-experimentale` s'arrête là avec NAB comme seul mécanisme
   branché et mesuré.

## 8. Note sur le dossier de travail partagé

Plusieurs agents utilisent le même dossier `repo/`. Pendant le commit de la mesure,
la branche du dossier de travail a changé (`freebuff/veille-concepts`, autre agent) :
mon commit `cec7cfa` est d'abord parti sur cette branche. Je l'ai récupéré (cherry-pick)
sur `freebuff/couche-experimentale` sous `59007f1`, puis je l'ai poussé. J'ai aussi
ramené la branche locale `freebuff/veille-concepts` de l'autre agent à `d16db24` pour
retirer mon commit accidentel ; Timothée a indiqué de ne pas restaurer la branche d'un
autre agent soi-même — ce point est signalé, à traiter par lui. Pour la mise à jour
suivante du rapport, j'ai utilisé un worktree temporaire sur ma propre branche, sans
toucher au dossier partagé ni à la branche d'un autre agent.

## 9. Repro

Depuis `agents/couche-experimentale/` :

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 python tests/test_couche.py
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 python src/mesurer_couche.py \
  --layers none,nab --seeds 0,1,2 --steps 400
python src/mesurer_couche.py --aggregate-only --seeds 0,1,2 --layer nab
```

Fichiers produits (versionnés, légers) : `mesures/couche_none_s{0,1,2}.json`,
`mesures/couche_nab_s{0,1,2}.json`, `mesures/resume.json`. Logs de run dans `work/`
(non versionné).
