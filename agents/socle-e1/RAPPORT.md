# Socle E1 — P.U.L.S.E.

- Branche : `freebuff/socle-e1`
- Date : 2026-12-15
- Base locale : commit `f51efc6db19877633bb3c8c83052c6918c0e1477` (827 fichiers, 218 tests)
- Emplacement : `agents/socle-e1/`

## Ce qui est fait

Le dépôt contient le socle expérimental P.U.L.S.E. : un modèle de langage jouet CPU
(CTM / TRM / DeltaNet / BLT), les expériences E1 à E24, l'interface de chat locale,
les tests et les mesures qui vont avec.

- Code : `pulse/` (modules du modèle, corpus, tokenisation, langue), `experiments/`
  (scripts E1 à E24 et harnais), `chat/` (interface locale), `orchestrate.mjs`.
- Tests : `tests/`, 28 fichiers, **218 tests verts**.
- Mesures : `results/`, CSV, JSON et journaux des runs ; `docs/` contient les notes
  de résultats (`RESULTS.md`, `LANGUE.md` à `LANGUE19.md`, `PLAN.md`).
- Données utiles aux tests : corpus nettoyé `data/corpus` et `data/corpus2`,
  tokenizers JSON, jeux de phrases gelés et fixtures de test.
- Ce lot ne contient **aucun livre brut** (`data/**/raw/`), **aucun gros checkpoint
  d'entraînement**, aucun `.venv` et aucun `__pycache__`. Les seuls `.pt` conservés
  sont les 3 petites fixtures de test : `data/chat/copy.pt` (455 315 o),
  `data/chat/compose.pt` (445 968 o) et le checkpoint de fixture E13
  `results/e13_runs/s0/current_120.pt` (560 492 o), soit 1,4 Mo au total
  (nécessaires aux 218 tests).
- Total versionné dans ce dossier : **827 fichiers** (826 fichiers du socle + ce rapport).

## Chiffres mesurés

Les chiffres ci-dessous viennent des CSV/JSON de `results/` et des notes de `docs/`.
Aucun chiffre n'est estimé ici.

| sujet | mesure | source |
|---|---|---|
| suite de tests | **218 tests verts** | `pytest tests -o addopts='' -q` |
| socle langue d48, BPE 1024, seq_len 128 | **605 538 paramètres** ; bpc validation **1,972247**, bpc test **2,193953** (2 800 pas) | `results/e17_runs/`, `docs/LANGUE14.md` |
| E1 copie, sans mécanisme | génération libre max **0,833**, gap **0,142** (1 800 pas) | `docs/RESULTS.md`, `docs/PLAN.md` |
| E1 copie, tête de copie positionnelle | génération libre **1,000**, gap **0,000** dès 300 pas ; +2 665 paramètres | `results/e1_generation_induction3.csv` |
| E2 oubli catastrophique, 6 tâches | rétention **0,994 à 1,000** avec sous-espaces orthogonaux, contre **0,013 à 0,019** sans protection | `results/e2_summary.csv` |
| E3 FLOPs par octet | ratio **0,517**, soit **48,3 %** de FLOPs en moins avec les patchs | `results/e3_flops.csv` |
| E4 croissance bornée | écart de logits après `grow()` : **0,0** ; après 200 pas (4 pas de raffinement) : teacher 0,9375 → 0,9658 (+2,8 pts), free 0,6543 → 0,8164 (+16,2 pts) | `results/e5_self_improve.csv` |
| E1/E4 profondeur de raffinement | meilleur gain à l'inférence **+1,6 point** (cible +5) ; boucle retirée du design, `n_steps=1` | `docs/RESULTS.md`, `docs/LANGUE.md` |
| E9 BPE 4000 avec repli caractère | bpc validation **2,0407** (graine 0), bpc test **2,1184** ; run non convergé après 60 min | `docs/LANGUE3.md` |
| E14 données longues / capacité d64 | +1,0 et +2,0 points de top-1 position 1 (seuil +5) ; teacher exact **0/200** | `docs/LANGUE14.md` |
| E15 couches B/C/D | rejetées ; meilleur gain top-1 p1 **+1,0 point** ; teacher exact **0/200** | `docs/LANGUE15.md` |
| E16 mémorisation de 20 phrases | **876/880** prédictions exactes (**99,5455 %**), **20/20** suites de 4, **816/820** fenêtres glissantes | `docs/LANGUE16.md` |
| E16 LSTM C sur graines | rejeté définitivement : bpc test moyenne **2,155518** contre **2,184380** pour A (gain 0,0289 < 0,05) ; écart entre graines 0,0381 > gain | `docs/LANGUE16.md` |
| E17 objectif multi-token | rejeté : **0/200** teacher exact, top-1 p1 1,5 à 3,0 % contre 6,0 % au meilleur témoin | `docs/LANGUE17.md` |
| E18 décodeurs (glouton, faisceaux, rerankings, score de fin) | tous rejetés : **0/200** suite exacte, **0/200** candidat exact en validation, **0/32** sur le test gelé | `docs/LANGUE18.md` |
| E19 fenêtre 128 → 256 | rejetée : à pas égal, −0,043 bpc test mais −0,5 point p1 et **2,76×** le temps ; 512 non mesurable (>60 s/pas) | `docs/LANGUE19.md` |

## Ce qui reste

- **E1 sans mécanisme dédié** : la cible stricte n'est pas atteinte sans tête de copie
  (meilleur free 0,833, gap 0,142). La tête retenue apprend une distance fixe (16)
  pour des séquences de longueur fixe (33) ; la copie à longueur variable n'est pas testée.
- **Transfert en langue** : le socle d48 mémorise 20 phrases mais ne transfère pas sur
  les 200 segments tenus à l'écart : **0/200** suite exacte de 4 tokens en teacher forcing,
  top-1 position 1 entre 2,5 et 6,0 % (4-gramme : 4,5 %).
- **Piste suivante** : changer le **mécanisme de contexte** (état récurrent qui garde
  l'information sans coût linéaire) plutôt que d'empiler des couches, d'ajouter un
  objectif multi-token, de changer le décodeur ou d'allonger la fenêtre.
- **Données et poids** : les livres bruts ne sont pas dans ce dépôt ; ils se téléchargent
  depuis les URLs de `data/corpus2/sources.csv` puis se reconstruisent avec
  `pulse.corpus`. Les checkpoints d'entraînement se reconstruisent avec les scripts
  `experiments/e*_train.py` (commandes dans `README.md` et `docs/`).

## Vérifier et reproduire

Depuis la racine du clone :

```bash
cd agents/socle-e1
PYTHONPATH=. TORCH_NUM_THREADS=1 python -m pytest tests -o addopts='' -q
```

Résultat attendu : `218 passed`.

Reconstruire le socle 605 538 paramètres (d48, BPE 1024) :

```bash
PYTHONPATH=. TORCH_NUM_THREADS=1 python experiments/e17_train.py \
  --objective next --seed 0 --steps 2800 --minutes 15 --d-model 48 \
  --adapter-hidden 4842 --seq-len 128 --threads 1 --run e17_next2800_d48_s0
```

Documents de référence : `README.md`, `docs/RESULTS.md`, `docs/LANGUE.md` à
`docs/LANGUE19.md`, et les CSV/JSON de `results/`.
