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

## 3. Ce qui est mesuré (commandes exécutées)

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

Machine occupée pendant ce travail (un processus Python d'entraînement d'un autre
agent tournait ; il n'a pas été touché). Pour vérifier le script de bout en bout,
essai très court sur 2 pas (1 joint + 1 gelé), sortie dans `work/` non versionné :

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 python src/mesurer_couche.py \
  --single --layer none --seed 0 --steps 2 \
  --work-root ../../../sprint-ponts/agents/sprint-ponts/work --out-dir work/smoke
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 python src/mesurer_couche.py \
  --single --layer nab --seed 0 --steps 2 \
  --work-root ../../../sprint-ponts/agents/sprint-ponts/work --out-dir work/smoke
python src/mesurer_couche.py --aggregate-only --seeds 0 --layer nab --out-dir work/smoke
```

Le script a produit les deux JSON et l'agrégat (RC = 0, ~7–8 s par bras, dont ~1 s
d'entraînement, RSS ≈ 0,54–0,60 GiB, bien sous la garde 5,80 Go). **Ces chiffres de
2 pas ne sont pas un résultat** : ils servent uniquement à prouver que le protocole
tourne (phases, perte lissée, `aux`, évaluation wiki, agrégat).

## 4. Ce qui n'est pas mesuré

- **Aucune mesure appariée 400 pas** de NAB contre contrôle sur les bancs wiki n'a
  été exécutée : la machine était occupée par un autre entraînement. Aucun chiffre
  de bpc de cette couche n'est donc revendiqué dans ce rapport.
- SURSAUT, VITAL, tête et mémoire rapide : emplacements déclarés, non branchés,
  non testés.
- Pas de test de run long (socle dégelé plus longtemps), pas de balayage de
  `n_neurons`, `top_k`, `aux_weight`, ni de l'init de la porte à une valeur non nulle.

## 5. Protocole prêt à lancer (quand la machine est libre)

Protocole apparié (défauts de `src/mesurer_couche.py`) : 400 pas en ordre B réduit,
200 pas joints (batchs 3601..3800, socle dégelé lr 1,5e-3, pont et couche lr 3e-3)
puis 200 pas gelés (batchs 2801..3000, socle gelé, pont et couche lr 3e-3) ; AdamW
wd 0,01, clip 1,0, batch 8, séquence 128, lissage 0,05, évaluation en CE non lissée ;
graines 0, 1, 2 ; contrôle `layer=none` = v7 par défaut. Chaque run démarre par
vérifier qu'aucun Python d'entraînement ne tourne ; le script s'arrête seul (code 43)
s'il approche 5 min et enregistre `wall_guard_ok_300s`.

Avant de lancer :

```bash
powershell.exe -NoProfile -Command 'Get-Process python -ErrorAction SilentlyContinue'
```

Puis, depuis `agents/couche-experimentale/` (séquentiel, 1 thread par run) :

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python src/mesurer_couche.py --layers none,nab --seeds 0,1,2 --steps 400
# agrégat seul (déjà écrit par la commande ci-dessus) :
python src/mesurer_couche.py --aggregate-only --seeds 0,1,2 --layer nab
```

Sorties : `mesures/couche_none_s{0,1,2}.json` (contrôle), `mesures/couche_nab_s{0,1,2}.json`
(bras), `mesures/resume.json` (écarts appariés, SE, t, p, graines gagnantes, santé du
routeur : neurones morts, entropie de charge, `aux` moyen). Les poids ne sont pas
sauvegardés (non nécessaires au rapport) ; les JSON de mesure sont légers et peuvent
être commités. Estimation à partir de l'essai de fumée : ordre de 2–4 min par run à
1 thread sur machine calme, sous la limite de 5 min.

## 6. Verdict honnête

**Partiel.** Le code de la couche, le mécanisme NAB, le drapeau, les emplacements,
les coûts et les tests sont faits et vérifiés (8/8, identité au bit près et deux
phases comprises). La mesure appariée 400 pas contre contrôle sur `wiki_ext` /
`wiki_large` **n'est pas faite** : la machine était occupée. Le protocole est prêt à
lancer tel quel ; aucun gain ni perte de NAB dans cette configuration n'est affirmé
avant l'exécution de ces runs.

## 7. Ce qu'il faut de Timothée

1. Confirmer le choix du protocole réduit à 400 pas (200 joints + 200 gelés, graines
   0–2) pour cette couche, ou demander le protocole complet 600 + 800 pas (~8–9 min
   par run, au-delà de la limite de 5 min actuelle ; nécessiterait d'assouplir ou de
   découper en deux runs avec checkpoint).
2. Dire s'il faut brancher SURSAUT ou VITAL dans un second temps comme second
   mécanisme (un seul à la fois), et si la porte doit rester strictement à 0 à
   l'initialisation pour tous les mécanismes (ici c'est le cas).
3. Autoriser le lancement des 6 runs de mesure dès que la machine est libre.
