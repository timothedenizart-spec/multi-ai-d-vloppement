# R3, tour 3 — combien de minutes faut-il vraiment ? (CPU seul)

Recette fixe dans tout ce tour : `sgd lr=1.0 momentum=0.9 nesterov clip=1.0 cosine
(plancher 0.1) batch=32 seq=64 emb=32 hid=128 (103 424 params) float32 1 thread
EMA=0.999`, entrée octets. 3 graines sauf mention contraire. Validation = les 100 000
caractères du Tour du monde (`data3/val_bytes.bin`, sha256 `d11bcbe8…`), jamais dans
l'entraînement.

Corpus : 3 M = `data3/train_bytes.bin` (3 000 000 caractères, sha256 `0da7b3f9…`) ;
10 M = `data10/train_bytes.bin` (10 000 000 caractères, sha256 `6b965338…`).

Coût de ce tour : **19 runs, 7 706 s = 2 h 08 de calcul, 85 min d'horloge** avec 2
workers de 1 thread. Aucun run n'a dépassé 20 minutes.

---

## 1. Courbes minutes → bpc (bpc à 1, 2, 4, 6 et 10 min)

bpc sur la validation, moyenne de 3 graines, écart-type entre parenthèses.
Les deux colonnes sont données : poids bruts et poids moyennés EMA 0,999.

### 3 M de caractères (3 graines)

| temps | bpc brut | bpc EMA | écart-type EMA |
|---|---|---|---|
| 1 min | 2,6151 | 2,7977 | (0,202) |
| 2 min | 2,5509 | 2,4192 | (0,021) |
| 4 min | 2,4944 | **2,3921** | (0,019) |
| 6 min | 2,4362 | 2,3683 | (0,020) |
| 10 min | 2,3775 | **2,3607** | (0,022) |

### 10 M de caractères (3 graines)

| temps | bpc brut | bpc EMA | écart-type EMA |
|---|---|---|---|
| 1 min | 2,5675 | 2,5104 | (0,011) |
| 2 min | 2,4960 | 2,3790 | (0,007) |
| 4 min | 2,4503 | **2,3344** | (0,005) |
| 6 min | 2,3730 | 2,3054 | (0,006) |
| 10 min | 2,3022 | **2,2822** | (0,012) |

### 10 M, run long (1 graine, 20 min)

| temps | bpc brut | bpc EMA |
|---|---|---|
| 1 min | 2,5582 | 2,5209 |
| 4 min | 2,4637 | 2,3427 |
| 10 min | 2,3778 | 2,3023 |
| 15 min | 2,3115 | 2,2733 |
| 20 min | 2,2810 | **2,2664** |

**Quand le plateau arrive réellement :**
- **3 M : vers la 6e minute.** De 6 à 10 min on gagne 0,008 bpc (2,3683 → 2,3607).
- **10 M : il n'y a pas de plateau à 4 min.** De 4 à 10 min on gagne encore 0,052 bpc,
  et de 10 à 20 min 0,016 de plus (1 graine). La courbe s'aplatit vers 15–20 min.
- **Le « plateau à 4 minutes » du tour 2 était celui du corpus de 1 M**, pas celui de la
  méthode : moins de données = répétition plus rapide = plafond plus tôt.
- **L'EMA à 1 minute est inutilisable** avec une décroissance 0,999 (2,7977, écart-type
  0,20) : elle traîne les poids du début. Il faut ~2 minutes avant qu'elle soit bonne.

---

## 2. Règle d'arrêt : 95 % du gain, et ce qu'on perd en s'arrêtant tôt

Définition : gain total = bpc(1 min) − bpc(fin) ; t95 = première minute où l'on a 95 % de
ce gain (interpolation linéaire entre deux points, colonne EMA, `analyse` ci-dessous).

| corpus | fin de référence | gain total | **t95** | perdu à 2 min | perdu à 4 min |
|---|---|---|---|---|---|
| 3 M | 10 min (2,3607) | 0,437 | **288 s (4,8 min)** | **0,0585 bpc** | **0,0313 bpc** |
| 10 M | 10 min (2,2822) | 0,228 | **482 s (8,0 min)** | **0,0968 bpc** | **0,0522 bpc** |
| 10 M | 20 min (2,2664), 1 graine | 0,254 | **840 s (14 min)** | **0,1149 bpc** | **0,0763 bpc** |

En clair :
- Sur 3 M, s'arrêter à 4 min coûte **0,031 bpc** (7 % du gain disponible en 10 min) ;
  s'arrêter à 2 min coûte **0,059 bpc** (13 %).
- Sur 10 M, s'arrêter à 4 min coûte **0,052 bpc** (23 % du gain de 10 min) ; à 2 min
  **0,097 bpc** (42 %). Il faut **8 min** pour prendre 95 % du gain de 10 min.
- Si l'on vise le niveau de 20 min sur 10 M, 4 min coûte 0,076 bpc et il faut 14 min.

**La règle pratique : environ 5 min pour 3 M, 8 à 10 min pour 10 M.** Une seule valeur en
minutes est fausse : elle dépend de la taille du corpus (nombre d'époques avant répétition).

---

## 3. Faut-il aligner la fin du cosinus sur l'arrêt ?

10 M, arrêt à 4 min (240 s), 3 graines. Deux réglages : cosinus étalé sur 240 s (aligné)
contre cosinus étalé sur 600 s puis arrêt à 240 s (étiré).

| réglage | bpc EMA moyen | écart-type | bpc brut moyen |
|---|---|---|---|
| cosinus aligné sur 240 s | 2,3238 | (0,012) | 2,3375 |
| cosinus étiré sur 600 s, arrêt à 240 s | **2,3242** | (0,014) | 2,3389 |

**Non, la fin du cosinus n'a pas besoin d'être alignée sur l'arrêt : 0,0004 bpc d'écart**
(en faveur du cosinus étiré, donc dans le bruit, écart-type 0,012). À 240 s, le cosinus
étiré est encore à 41 % du taux de base contre 10 % pour l'aligné, et cela ne change rien
au bpc : le modèle n'a pas besoin de la fin de la décroissance pour apprendre ici.

---

## 4. Contrôle honnête à temps de mur égal (3 M, 4 min, 3 graines)

| variante | bpc brut moyen | bpc EMA moyen | écart-type (EMA) |
|---|---|---|---|
| **SGD 1,0 + EMA** | **2,4041** | **2,3904** | 0,014 |
| AdamW 3e-3, poids bruts | 2,5552 | 2,5552 | 0,024 |
| AdamW 3e-3 + EMA | 2,5552 | 2,5552 | 0,026 |
| SGD 1,0, poids bruts | 2,4041 | — | 0,014 |

(AdamW et AdamW+EMA sont les deux colonnes des mêmes runs : l'EMA n'apporte rien à
AdamW ici, 0,0000 d'écart.)

**Oui, l'optimiseur gagne à temps de mur égal** : **−0,151 bpc** (SGD brut contre AdamW
brut) et **−0,165 bpc** (SGD+EMA contre AdamW+EMA). Ce n'est donc pas un effet du
comptage en pas : à 4 minutes de machine, SGD+EMA est à 2,390 et AdamW à 2,555.

---

## 5. Verdict par point

| point | verdict | chiffre |
|---|---|---|
| 1. courbes 3 M / 10 M + run long | **réussi** | 3 M : 2,361 ± 0,022 à 10 min ; 10 M : 2,282 ± 0,012 à 10 min, 2,266 à 20 min (1 graine) ; plateau réel 3 M ≈ 6 min, 10 M ≈ 15–20 min |
| 2. règle d'arrêt | **réussi** | t95 = 4,8 min (3 M) et 8,0 min (10 M) ; perdu à 2 min 0,059 / 0,097 bpc ; à 4 min 0,031 / 0,052 bpc |
| 3. alignement du cosinus | **réussi (négatif)** | 2,3238 contre 2,3242 : **0,0004 bpc**, aucun effet |
| 4. contrôle à temps égal | **réussi** | SGD+EMA 2,390 contre AdamW+EMA 2,555 : **−0,165 bpc** à 4 min |

Correction faite dans `docs/recherche/optimisation-tour2.md` : la phrase « c'est la donnée
qui fait descendre, pas la tokenisation » est remplacée par une hypothèse non prouvée.
Le contrôle à paramètres égaux de R1 (octets 2,641 / BPE 512 2,593 / BPE 1024 2,586) est
plus fort que mon observation à une graine et va dans l'autre sens.

---

## 6. Recette finale (4 lignes)

```
optimiseur : SGD lr 1.0, momentum 0.9 nesterov, clip de norme 1.0, cosinus plancher 0.1
durée      : 5 min sur 3 M de caractères, 8 à 10 min sur 10 M
arrêt      : quand le gain devient < 0,01 bpc par minute (t95) ; la fin du cosinus
             peut rester étalée sur la durée du budget, l'aligner ne change rien
EMA        : 0.999, évaluée après 2 min (inutilisable avant), coût ~0,3 % de débit
```

**bpc attendu : 2,36 ± 0,02 sur 3 M en 5 min ; 2,28 ± 0,01 sur 10 M en 10 min ;
2,27 sur 10 M en 20 min (1 graine).**

---

## 7. Ce que je n'ai pas mesuré

- Le run de 20 min n'a **qu'une graine** : la valeur 2,2664 et le t95 de 14 min sont une
  tendance, pas un résultat.
- Au-delà de 20 min et au-delà de 10 M : inconnu. La courbe 10 M descend encore de
  0,016 bpc entre 10 et 20 min ; on ne sait pas où elle s'arrête.
- Le coût réel de l'EMA (0,3 % de débit) vient du tour 1, pas d'une mesure refaite ici.
- Un seul modèle (GRU 103 k) : les conclusions sur les durées valent pour cette taille.
- Pas de mesure de mots français réels dans des échantillons (T = 0,7) : hors budget.

## 8. Fichiers et commandes

Nouveaux fichiers (les tours 1 et 2 sont intacts, sauf la phrase corrigée du tour 2) :

- `results/recherche/optimisation/prep_corpus10m.py` → `data10/` (10 M, sha256 ci-dessus)
- `configs/u1_w0.jsonl`, `u1_w1.jsonl` (point 1, 7 runs), `u2_w0.jsonl`, `u2_w1.jsonl`
  (points 3 et 4, 12 runs)
- `runs/u3_600_s0..2`, `runs/u10_600_s0..2`, `runs/u10_1200_s0`, `runs/u3a_cos240_s0..2`,
  `runs/u3a_cos600_s0..2`, `runs/u4_sgd_s0..2`, `runs/u4_adamw_s0..2`

```bash
cd results/recherche/optimisation
python prep_corpus10m.py data10
python run_grid.py configs/u1_w0.jsonl logs/totals.csv   # courbes 3 M / 10 M / 20 min
python run_grid.py configs/u1_w1.jsonl logs/totals.csv
python run_grid.py configs/u2_w0.jsonl logs/totals.csv   # cosinus + contrôle AdamW
python run_grid.py configs/u2_w1.jsonl logs/totals.csv
```
