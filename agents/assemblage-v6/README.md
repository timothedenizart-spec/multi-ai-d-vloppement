# assemblage-v6

Suite de `assemblage-v5` (branche `freebuff/assemblage-v5`, commit `a0627c6`).
Objectifs : trancher (b) MLP seul contre (d) MLP dense seul sur 10 graines, isoler
le rôle de la clé, de la mémoire et de la taille du MLP, et vérifier si prolonger
les pas gelés continue d'améliorer ou sature.

## Protocole

- **10 graines** : 0–4 reprises de v5 (mêmes checkpoints, mêmes métriques) + 5 nouvelles
  graines 5–9 (socles `base_s5..9.pt` entraînés 2800 pas, puis bras).
- **Ordre B** : conjoint 600 pas (batches 3601..4200, lr socle 1,5e-3 / ponts 3e-3) puis
  ponts seuls 800 pas (batches 2801..3600, socle figé, lr ponts 3e-3).
- **Contrôle** `ctrl` : socle seul, 600 pas, CE_LM, aucun pont.
- **Bras (b)** : clé + mémoire + MLP 48→96→48 à porte scalaire (9 457 p), 0 spécialiste.
- **Bras (d)** : clé + mémoire + MLP dense 48→192→48 à porte vectorielle 48 (18 816 p), 0 spécialiste.
- **Critère principal** : test élargi v3 (275 phrases, 24 827 tokens). Tests secondaires :
  test40, `val_full`, `val_sub256`, et **test externe v6** (`work/test_ext_v6.csv`,
  462 phrases, 40 620 tokens, 115 610 caractères) construit par `src/build_test_ext.py` :
  lignes de `val.txt` (jamais vues à l'entraînement) avec `i % 20 ∈ {13, 17}` (le test élargi
  utilise `i % 20 == 7`), hors lignes présentes dans `train.txt`, hors `test_large_v3`/`e10`,
  hors fenêtres `val_sub256`. Il reste inclus dans `val_full` (val.txt entier) ; voir
  `mesures/test_ext_stats.json`.
- **Tâche 2** (3 graines 0–2) : ablations `d_nokey` (mémoire + MLP dense, sans clé, donc CE_LM),
  `d_nomem` (clé + MLP dense, sans mémoire), `d_mlp` (MLP dense seul, sans clé ni mémoire) ;
  balayage de taille du MLP dense à porte vectorielle : `w8`, `w96`, `w384` (192 = bras d ;
  96 scalaire = bras b, ce qui sépare largeur et type de porte à 96).
- **Tâche 3** (3 graines 0–2, bras b et d) : prolongation de la phase gelée depuis les
  checkpoints v5 (+1200 pas, batchs frais 8001..9200), `val_full` à +200/+400/+800/+1200
  (pas gelés 1000/1200/1600/2000), évaluations finales complètes.
- Garde mémoire 5,80 Gio par processus ; aucun poids, aucun corpus brut, aucun `__pycache__`
  commité (`work/` ignoré par git).

Résumé : d − b sur 10 graines = −0,001254 (SE 0,000239, 9/10, p = 0,0005) sur le test
élargi et −0,001291 (SE 0,000209, 10/10, p = 0,0002) sur le test externe ; c'est réel.
La clé/CE_key coûte ≈ 0,0022 bpc, la mémoire est neutre ; le gain du MLP dense suit la
largeur (8 ≪ 96 < 192 < 384), pas la porte vectorielle ; la prolongation gelée continue
de baisser à 2000 pas sans saturer. Lire `RAPPORT.md` pour les chiffres et le verdict. Mesures : `mesures/resume_v6.json`,
`mesures/arm_*_s*.json`, `mesures/ext_*_s*.json`, `mesures/testext_v5_*_s*.json`,
`mesures/test_ext_stats.json`.

## Pipeline

```bash
export PY=/chemin/vers/venv/bin/python   # torch, numpy, psutil, tokenizers
bash launch.sh
```

Prérequis dans `work/` (non commités) : `train.txt`, `val.txt`, `e10_tok.pt`, `task_labels.npy`,
`base/base_s{0..4}.pt` (repris de v5/v3), `full/v5_{ctrl,b,d}_s{0..4}.pt` (checkpoints v5 pour
le test externe et la prolongation gelée), `assets/e10_bpe1024*.json`, `assets/task_labels_v3.json`.
Les CSV de phrases de test viennent de la branche v3 (corpus brut, non commités ici) :

```bash
git show origin/freebuff/assemblage-v3:agents/assemblage-v3/assets/e10_test_phrases.csv > assets/e10_test_phrases.csv
git show origin/freebuff/assemblage-v3:agents/assemblage-v3/assets/test_large_v3.csv > assets/test_large_v3.csv
```

`src/build_test_ext.py` reconstruit `work/test_ext_v6.csv` de façon déterministe.
