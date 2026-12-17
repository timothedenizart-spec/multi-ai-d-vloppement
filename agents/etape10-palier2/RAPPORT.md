# Étape 10 — palier 2 par 2 : rapport

## Verdict

**Palier réel en cours d'exécution** depuis le 2026-12-17 18:16:30 (processus
détaché, reprise disque, 1 thread, garde 5,80 Go). Le livrable de conception et
l'essai à blanc restent **réussis** (`mesures/dry_run.json`, `dry_run_ok: true`).
Les entrées du palier 10.1 ont été trouvées et réutilisées ; les contrôles et
les 15 paires-graines s'enchaînent seuls. **Les résultats finaux contre le
contrôle à budget égal (SE, graines gagnantes, t, p) ne sont pas encore
 disponibles** : l'agrégateur est prêt et tournera dès que les évaluations
seront terminées. `agents/etape10-exec/` n'a été ni modifié ni relancé.

## Palier réel — lancement, entrées réutilisées et avancement

### Entrées réutilisées du palier 10.1

Trouvées dans `work/repo/agents/etape10-exec/work/` (dossier du chat 10.1,
non modifié ; copies locales dans `work/` hors git), avec empreintes dans
`mesures/reused_palier1.json` :
- **socle** : `base/base_s0..2.pt` (3 × 2 447 958 o) copiés en
  `work/palier1/socle_s0..2.pt` ; métriques identiques à `mesures/socle_s0.json`
  du palier 10.1 (test élargi 1,990676 pour s0) ; SHA-256 `17614ed1…e0e03`,
  `43fbc02e…d505f7`, `bdcb40b5…dd798` ;
- **corpus tokenisé** : `e10_tok.pt` (82 096 349 o, SHA-256 `371ea58f…002e2f`),
  4 603 786 jetons train / 527 089 val, conforme à `preparation.json` du
  palier 10.1 ;
- **test externe** : `test_ext_v6.csv` (462 phrases, 119 959 o, SHA-256
  `1ee14819…fe4c8`) ;
- **tokenisation r1** : `r1_run/direct_metrics.json` et `staged_metrics.json`
  copiés dans `work/palier1/` (`identical_bit_for_bit: true` : BPE
  `c6964d2c…7746f6`, `train_ids.npy` `2448cd18…c2f1`, `valid_ids.npy`
  `9176741e…86c8`) ; ces fichiers sont la preuve r1 direct = par étapes.

Poids partenaires 10.1 absents pour r2, réseau et mémoire (le palier 10.1 n'a
produit que socle, tokenisation r1 et pont 384) : ces partenaires sont
initialisés par `build_pair` avec graine fixe (`--allow-init-missing`) ; r1 et
règles sont des tables figées déterministes. Le socle est chargé pour les 3
graines depuis `work/palier1/socle_s*.pt`.

### Lancement détaché et plan

- `launch_palier2_detached.ps1` lance `supervise_palier2.py` en processus
  Windows détaché (`Start-Process -WindowStyle Hidden`, logs
  `work/logs/supervisor.out.log`, PID `work/logs/supervisor.pid` = 7540) ;
  le superviseur appelle `run_palier2.py` (cwd `agents/etape10-palier2`,
  `--threads 1 --batch 64 --micro-batch 8 --accum 8 --frozen-steps 400
  --joint-steps 600 --allow-init-missing --run-dir work/run_palier2`), avec
  reprise sur `trace.jsonl` et `state_internal.pt` ; en cas de sortie non nulle
  il attend 15 s et relance sans jamais repartir de zéro.
- Plan : **69 étapes** = 5 paires × 3 graines × 4 (init, 400 gelés, 600
  conjoints, éval+export) + 3 contrôles à budget égal × 2 (1 000 pas socle
  seul, éval) + 3 contrôles statiques (éval poids palier 1). Les contrôles sont
  évalués après les paires (aucun effet sur les poids) pour que le premier pas
  réel démarre immédiatement.
- Mesures réelles de démarrage (horodatées dans
  `mesures/progress_palier2.json`) : `socle_r1_s0_init` OK en 14,83 s,
  pic 225,7 Mo, porte initiale 0,0 ; `socle_r1_s0_frozen` avance à ~6,6 s par
  pas de lot effectif 64 (pas 1 : CE 3,6279, étape 20 : CE 3,5774, rejeu vrai
  au pas 20), RSS ~0,42–0,49 Go ; checkpoint interne vérifié au pas 50
  (`state_internal.pt`, 6,3 Mo) ; au pas 55 à 354 s, soit ~6,4 s/pas.
- Estimation de durée avec le contrôle à budget égal ajouté : ~42 h pour les
  63 étapes de paires/contrôles statiques + ~8 h estimées pour les 3 × 1 000
  pas du contrôle à budget égal, soit **~50 h** sur PC partagé à 1 thread
  (estimation dérivée du dry-run, à confirmer quand le contrôle tournera ; la
  mesure réelle des premiers pas est proche du chiffrage : 6,6 s contre 7,1 s
  par pas gelé estimé).

### Résultats (à compléter par l'agrégateur)

`aggregate_palier2.py` lit `work/run_palier2` et écrit
`mesures/progress_palier2.json`, `mesures/resultats_palier2.json` et
`mesures/resultats_palier2.md`. Pour chaque paire et chaque métrique (val_full,
test40, test élargi, test externe), il calcule l'écart apparié contre le
**contrôle à budget égal** (et contre le contrôle statique), avec moyenne, SE
(ddof=1), graines gagnantes, t et p bilatérale Student ; pour `socle+reseau`,
la sélection est comparée au hasard 10 % (+5 points requis). État actuel :
0 évaluation de paire/contrôle terminée, résultats en attente.

## Ce que fait le palier 2 par 2

5 paires dans l'ordre du PLAN : `socle+r1`, `socle+r2`, `socle+reseau`,
`socle+memoire`, `socle+regles` ; 3 graines (0, 1, 2). Chaque paire repart des
poids du palier 1, ajoute **un pont MLP dense 384** dans l'état caché (porte
vectorielle 48 initialisée exactement à 0, jamais dans les logits, vérifié
`max |delta logits| = 0.0`), puis : **400 pas gelés** (seule la liaison
s'apprend, AdamW lr 3e-3) et **600 pas conjoints** (tout dégelé ; liaison
3e-3, parties AdamW 3e-4 = liaison/10 ; r2 en SGD Nesterov lr 0,5 + EMA
0,999 ; r1 et règles sans gradient). Anti-oubli : rejeu 20 % (1 pas sur 5 sur
le flux palier 1) + distillation 1-par-1 (professeur = paire sans liaison,
T = 1,0, poids 0,5) ; tête auxiliaire 10 classes pour `socle+reseau`
(poids 1,0, sélection). Lot effectif 64 = 8 micro-lots de 8, seq 128.
Contrôle = socle seul avec poids palier 1 ; critère : delta apparié ≤ −2 SE
sur le test élargi (24 827 jetons), +5 points de sélection pour le réseau.
Détails et écarts assumés (largeur réseau 8, r2 compact, lr partie 3e-4
vs schema) dans `PLAN-palier2.md`.

## Essai à blanc (exécuté)

Commande : `python run_palier2.py --dry-run --run-dir <temp>/palier2_dryrun --force`
(Windows 11, Python 3.12.10, torch 2.15.0+cpu, 1 thread, PC partagé avec les
3 autres agents ; corpus minuscule reconstruit depuis les assets, poids
palier 1 factices ; sortie `mesures/dry_run.json`).

- **Équivalence moteur par étapes / moteur direct** (`socle+r1`, 2 pas gelés
  + 2 pas conjoints, accumulation 2×8 micro-lots) : 57 tenseurs comparés,
  `weights_max_abs_diff = 0.0`, `ema_max_abs_diff = 0.0`, pertes `ce`, `kd`,
  `aux`, `loss`, `grad_norm` : écart max `0.0` (tolérance 1e-6) ; SHA-256 du
  `state_dict` modèle identique (`4eae28fb…621f6`) ; `identical: true`.
- **Reprise** : relance du même plan → 4/4 étapes sautées, SHA-256 du
  checkpoint final inchangé (`e640c4ed…e959`), `resume_ok: true`.
- **Contrôle** : `PairModel ctrl` vs `PULSE` exact : `max_abs_diff = 0.0`,
  `equals_pulse: true` ; évaluation contrôle exécutée (`eval_ok: true`,
  bpc 3,55 / 3,59 / 3,70 sur le corpus minuscule — c'est un test de câblage,
  pas une mesure de qualité).
- **Câblage des 4 autres paires** (1 pas gelé + 1 pas conjoint chacune) :
  `socle+r2`, `socle+reseau`, `socle+memoire`, `socle+regles` OK, porte
  initiale 0,0, pertes finies, porte non nulle après pas, `wiring_ok` vrai
  pour les 5.
- **Étapes du plan principal** (4 sous-processus, reprise par `trace.jsonl`) :
  init 14,5 s / 229 Mo ; gelé 28,9 s / 474 Mo ; conjoint 27,4 s / 525 Mo ;
  éval+export 23,5 s / 822 Mo. Essai complet : 148,6 s.
- Garde 5,80 Go et réserve disque 2 Go actives parent + worker, jamais
  déclenchées ; aucun poids ni corpus commité.

## Chiffrage temps et RAM (mesuré puis extrapolé)

Mesure : `dry_run.json`, 1 thread, PC partagé (import torch 11,1 s, charge
variable selon les autres agents). Extrapolation au palier complet
(5 paires × 3 graines × 1 000 pas + 3 contrôles + 63 étapes) :

| paire | pas gelé (prod 64) | pas conjoint (prod 64) | entraînement 3 graines |
|---|---:|---:|---:|
| `socle+r1` | 7,14 s | 10,46 s | 7,61 h |
| `socle+r2` | 5,27 s | 9,52 s | 6,52 h |
| `socle+reseau` | 10,61 s | 17,13 s | 12,10 h |
| `socle+memoire` | 6,22 s | 10,59 s | 7,37 h |
| `socle+regles` | 5,20 s | 10,62 s | 7,05 h |

Total estimé : **~41,9 h** = 40,64 h d'entraînement + 1,05 h d'évaluations
(18 évaluations complètes à ~211 s) + 0,19 h de surcoût des 63 étapes
(import torch ~11 s chacune). Un premier essai sous charge plus forte avait
donné 72,7 h : la fourchette observée est **~42–73 h** selon la charge du PC,
à 1 thread. C'est très au-dessus de l'estimation PLAN (~10–15 min par paire)
car le palier fait 15 000 pas de lot 64 avec le socle de 605 538 p. Aucune
accélération n'est revendiquée.

RAM : pic mesuré **0,86 Go** (moteur direct, batch d'évaluation 16) et
0,82 Go par worker ; très en dessous de la garde 5,80 Go. Disque : chaque
checkpoint/export reste de l'ordre de quelques dizaines de Mo ; la réserve de
2 Go est vérifiée avant chaque écriture.

## Limites et ce qui reste

1. **Entrées manquantes pour le lancement réel** : poids palier 10.1
   (`socle_s<seed>.pt`, `<part>_s<seed>.pt` ou `manifest.json`) et
   `e10_tok.pt` (ou `--build-data --train-txt --val-txt --build-test-ext`).
   Les chemins de résolution et formats acceptés sont dans `PLAN-palier2.md`.
2. **Palier 4 par 4** : ajouter une liaison par paire interne + une liaison de
   groupe, même schéma 400/600, reprise depuis les checkpoints du palier 2 ;
   coût dérivé ~2× palier 2 (~84 h si même machine/charge), non mesuré.
3. **Palier 8 par 8** : réseau 8× (18,07 Go de poids) par paquets (~490 Mo
   résidents) ; ~2× palier 4 (~168 h dérivé), non mesuré. **16 par 16** :
   refus propre attendu par la garde disque (36,15 Go).
4. **Conjoint final** : 1 000 pas, 5 graines, lr socle 1,5e-3, tout dégelé,
   supervisé par le palier précédent ; ~60 min selon PLAN, non mesuré.
5. **Qualité** : aucun résultat de qualité du palier 2 (pas de poids palier 1
   réels) ; l'essai à blanc ne valide que le câblage, l'identité des moteurs,
   la reprise, le contrôle et la garde.
