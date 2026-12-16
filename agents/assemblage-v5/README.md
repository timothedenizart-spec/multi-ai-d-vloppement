# assemblage-v5

Suite directe de `assemblage-v4` (branche `freebuff/assemblage-v4`, commit `f411df5`).
La v4 a montré qu'en ordre B, le bras (b) sans spécialiste (635 255 paramètres) bat
le bras (c) MLP dense + spécialiste et le bras (a) `B_frozen` v3. La v5 départage
proprement **pont MLP seul** contre **pont MLP dense seul** et referme la question du spécialiste.

## Protocole

- **5 graines** (0–4), même socle de base (`work/base/base_s{0..4}.pt`).
- **Ordre B** : conjoint 600 pas (batches 3601..4200, lr socle 1,5e-3 / ponts 3e-3)
  puis ponts seuls 800 pas (batches 2801..3600, socle figé, lr ponts 3e-3).
- **Contrôle** `ctrl` : socle seul, 600 pas (batches 3601..4200, lr 1,5e-3, CE_LM),
  aucun pont, aucune perte auxiliaire.
- **Bras (b)** : clé + mémoire + MLP 48→96→48 à porte scalaire (9 457 paramètres),
  0 spécialiste, 0 banque, 0 routeur ; perte `CE_LM + 1,0 × CE_key`.
- **Bras (d)** : clé + mémoire + MLP dense 48→192→48 à porte vectorielle 48
  (18 816 paramètres), 0 spécialiste, 0 banque, 0 routeur ; perte `CE_LM + 1,0 × CE_key`.
- **Référence (a)** : checkpoints v3 `B_frozen` (graines 0–4), lus dans
  `assemblage-v3/mesures/v3_seed*.json` (aucun calcul supplémentaire).
- `val_full` **toutes les 100 pas** dans chaque phase ; critère principal = **test élargi**
  (24 827 tokens), avec test40 et val_sub256 ; gradients par groupe aux paliers, portes,
  paramètres, pic RSS, garde mémoire 5,80 Gio par processus.
- Mesures : `mesures/arm_{ctrl,b,d}_s{0..4}.json`, `mesures/resume_v5.json`.

Lire `RAPPORT.md` pour les chiffres et le verdict.

## Pipeline

```bash
export PY=/chemin/vers/venv/bin/python   # torch, numpy, psutil, tokenizers
bash launch.sh
```

Prérequis dans `work/` (ignoré par git, non commité) : `train.txt`, `val.txt`, `e10_tok.pt`,
`swarm_static_v2.npz` (non utilisé par la v5), `task_labels.npy`, `base/base_s{0..4}.pt`
(graines 3–4 reprises de la branche v3), `assets/e10_bpe1024*.json`, `assets/task_labels_v3.json`.

Les CSV de phrases de test viennent de la branche v3 (corpus brut, non commités ici) :

```bash
git show origin/freebuff/assemblage-v3:agents/assemblage-v3/assets/e10_test_phrases.csv > assets/e10_test_phrases.csv
git show origin/freebuff/assemblage-v3:agents/assemblage-v3/assets/test_large_v3.csv > assets/test_large_v3.csv
```
