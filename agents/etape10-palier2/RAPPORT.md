# Étape 10 — palier 2 par 2 : rapport

## Verdict

**Réussi** pour le livrable demandé : spécification (`PLAN-palier2.md`),
script bloquant/repreneur (`run_palier2.py` + `palier2/`), essai à blanc
2 + 2 pas validé (`mesures/dry_run.json`, `dry_run_ok: true`), chiffrage
(`chiffrage.csv`). **Le palier 2 réel n'a pas été lancé** : les poids du
palier 10.1 et le corpus tokenisé `e10_tok.pt` ne sont pas dans ce dépôt/chat,
et le coût estimé est de ~42 h sur ce PC partagé. `agents/etape10-exec/` n'a
été ni lu ni modifié.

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
