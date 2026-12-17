# assemblage-v7

Suite de `assemblage-v6` (branche `freebuff/assemblage-v6`, commit `6259629`).
Objectifs : entraîner le meilleur bras `d_mlp384` (pont MLP dense 384, sans clé ni mémoire)
sur 10 graines avec contrôle socle seul équitable ; séparer l'effet du module clé et de la
perte `CE_key` (factoriel 2×2, 3 graines) ; prolonger les pas gelés jusqu'à 4 000 ;
tester la largeur 512 du pont.

## Protocole

- **Socles** : `base_s0..9.pt`, 2800 pas, `src/base_train.py` (identique v5/v6).
- **Ordre B** : conjoint 600 pas (batchs 3601..4200, lr socle 1,5e-3, ponts 3e-3) puis
  ponts seuls 800 pas (batchs 2801..3600, socle figé, lr ponts 3e-3).
- **Contrôle `ctrl`** : socle seul, 600 pas (batchs 3601..4200, lr 1,5e-3, CE_LM), aucun
  pont. Même budget de pas du socle que chaque bras, mêmes graines, mêmes lots, même lr.
- **Tâche 1 (10 graines 0–9)** : `d_mlp384` = `DenseBridgeMLP 48→384→48` (porte vectorielle
  48, 37 440 p de pont, 642 978 p totales) seul, sans clé ni mémoire, CE_LM.
- **Tâche 2 (3 graines 0–2, MLP dense 384, sans mémoire)** : factoriel clé × `CE_key` :
  `k_ce` (module clé + CE_key poids 1, 660 164 p), `k_noce` (module clé, CE_key poids 0,
  660 164 p), `ce_nokey` (pas de module clé, simple tête linéaire 48→10 pour CE_key,
  643 468 p), `d_mlp384` (ni clé ni perte, 642 978 p).
- **Tâche 3 (3 graines 0–2)** : `d_mlp384` prolongé de 800 à 4 000 pas gelés (batchs frais
  8001..11200), `val_full` aux pas 1000, 1200, 1600, 2000, 2400, 2800, 3200, 3600, 4000 ;
  évaluations complètes (test40, test élargi, test externe) aux pas 3200 et 4000.
- **Tâche 4 (3 graines 0–2)** : `d_mlp512` = `DenseBridgeMLP 48→512→48` seul (49 856 p de
  pont, 655 394 p totales), comparé à `d_mlp384` et `ctrl`.
- **Critères** : test élargi v3 (275 phrases, 24 827 tokens) = critère principal de
  sélection ; `val_full` (val.txt entier), `val_sub256`, test40, test externe v6
  (462 phrases, 40 620 tokens, sha256
  `1ee1481996335e327ba8a84088218603fc75c02f763a1427f05c20d96c6fe4c8`).
- **Garde mémoire** 5,80 Gio par processus (`MemoryGuard`, `src/common.py`), 4 processus
  au plus. Aucun poids, aucun corpus brut, aucun `__pycache__` commité.

## Résultats

Voir `RAPPORT.md` et `mesures/resume_v7.json`.

## Pipeline

```bash
export PY=/chemin/vers/python   # torch, numpy, psutil
bash launch.sh
```

Prérequis non commités dans `work/` : `train.txt`, `val.txt`, `e10_tok.pt`,
`task_labels.npy` (généré par `launch.sh` depuis `assets/task_labels_v3.json`),
`test_ext_v6.csv` (sha256 ci-dessus). Les CSV de phrases de test viennent de la branche v3 :

```bash
git show origin/freebuff/assemblage-v3:agents/assemblage-v3/assets/e10_test_phrases.csv > assets/e10_test_phrases.csv
git show origin/freebuff/assemblage-v3:agents/assemblage-v3/assets/test_large_v3.csv > assets/test_large_v3.csv
```
