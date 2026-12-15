# assemblage-v4

Suite chronométrée de `assemblage-v3` (≈25 min de calcul). Deux priorités :

1. **Traduire les 25 % de sélection en bpc** : mesurer sur les checkpoints v3 `B_frozen`
   (graines 0–2) si la sortie du spécialiste est utilisée dans la perte et les logits.
   `src/probe_spec.py` balaie la porte du spécialiste à l'inférence
   (`gate_scale = 0`, valeur apprise, ×4, ×16, ×64, ±0,5, ±1,0), mesure les bpc
   test40 / test élargi / val_sub256, la taille du résidu vs l'état caché, le différentiel de logits,
   et le gradient de la perte LM seule vers `out_mix`, `gate_scale`, `gate_mlp`, `gain_table`, `q`
   (non nuls, normes vs socle), avec la contribution linéarisée `<grad_delta, delta>`.

2. **Trancher pont MLP seul contre MLP + spécialiste** : trois bras en ordre B, 3 graines,
   même socle (`base_s{0,1,2}.pt`), test élargi 24 827 tokens :
   - **(a)** `B_frozen` v3 existant (spécialiste 8 978 params, MLP 48→96→48 à porte scalaire) ;
   - **(b)** sans spécialiste : 0 paramètre spécialiste, pas de banque, pas de routeur
     (perte `CE_LM + 1,0 × CE_key` ; 635 255 paramètres) ;
   - **(c)** MLP plus dense (48→192→48, porte vectorielle 48, 18 816 params) + spécialiste
     à porte vectorielle 48, gain de sortie dense 48 et `gain_table` 350×10, porte initiale
     plus forte (0,8) pour irriguer le gradient (655 943 paramètres).

   Ordre B : conjoint 600 pas (batches 3601..4200) puis ponts seuls 800 pas (2801..3600, socle figé),
   lr socle 1,5e-3, ponts 3e-3. Pas de `val_full` intermédiaire en v4 (contrainte de temps) :
   évaluation finale `val_full`, test40, test élargi, sélection, portes, gradients, pic RSS.

Lire `RAPPORT.md` pour les chiffres et le verdict. Mesures : `mesures/resume_v4.json`,
`mesures/probe_spec.json`, `mesures/arm_{b,c}_s{0,1,2}.json`.

## Pipeline

```bash
export PY=/chemin/vers/venv/bin/python   # torch, numpy, psutil
bash launch.sh
```

Prérequis corpus (non commités, comme v3) : `work/train.txt`, `work/val.txt`
(extraits de `origin/freebuff/socle-e1:agents/socle-e1/data/corpus2/{train,val}.txt`),
checkpoints de base `work/base/base_s{0,1,2}.pt`, caches `work/e10_tok.pt` et
`work/swarm_static_v2.npz`, labels `work/task_labels.npy` (copie de `assets/task_labels_v3.json`).
Les checkpoints v3 `work/full/v3_B_frozen_s{0,1,2}.pt` et `v3_counters_s{0,1,2}.npz` servent
à la priorité 1 et au bras (a).

Les deux jeux de phrases de test (CSV, corpus brut) ne sont pas recommités en v4 ; les prendre
dans v3 avant `launch.sh` :

```bash
git show origin/freebuff/assemblage-v3:agents/assemblage-v3/assets/e10_test_phrases.csv > assets/e10_test_phrases.csv
git show origin/freebuff/assemblage-v3:agents/assemblage-v3/assets/test_large_v3.csv > assets/test_large_v3.csv
```

`work/` (corpus, checkpoints, caches) est ignoré par git. Garde mémoire 5,80 Gio par processus.
