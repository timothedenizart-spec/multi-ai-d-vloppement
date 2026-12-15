# R3, tour 2 — la recette SGD tient-elle ? (CPU seul)

Même protocole, mêmes empreintes que le tour 1 (`docs/recherche/optimisation.md`,
`data/train.bin` = `7afa77b6…`, `data/val.bin` = `43217dd6…`). Nouveautés de ce tour :
3 M de caractères + BPE 1024 pour le croisement avec R1, balayage de la décroissance EMA,
et trois largeurs de GRU. Tous les chiffres à 3 graines sauf mention explicite.

Rappel de la règle de mesure du tour 1 : la vitesse de la machine varie d'un facteur ~2
entre deux sessions, donc **je ne compare que ce qui a été mesuré dans la même session**,
et les comparaisons de qualité se font à nombre de pas identique.

---

## 1. La recette SGD au budget complet de 10 minutes (3 graines)

Recette : `sgd lr=1.0 momentum=0.9 nesterov clip=1.0 cosine batch=32 seq=64
emb=32 hid=128 fp32 1 thread EMA=0.998`, corpus 1 M, 600 s par graine.

| temps | bpc brut (moyenne 3 graines) | bpc EMA | caractères vus |
|---|---|---|---|
| 1 min | 2,7369 | 2,6764 | 2,8 M |
| 3 min | 2,6497 | **2,5287** | 8,6 M |
| 4 min | 2,6294 | **2,5185** | 11,4 M |
| 6 min | 2,5759 | 2,5104 (meilleur point) | 17,4 M |
| 10 min | 2,5459 | 2,5237 | 29,9 M |

Moyennes sur 3 graines, évaluation toutes les 60 s (`runs/t1_sgd_s0..2/eval.csv`).

**Quand le plateau arrive : à la minute 4.** L'EMA est à 2,5185 à 4 min, 2,5104 à 6 min
(le meilleur), puis **remonte** à 2,5237 à 10 min. Entre 4 et 10 minutes on ne gagne rien
et on perd 0,005 en fin de course (le corpus de 1 M est déjà vu ~45 fois). Les six
dernières minutes du budget, soit 60 % du calcul, sont gaspillées.

**Correction du tour 1.** Le « 2,50 bpc à 176 s » n'est **pas reproduit** : il venait d'une
seule graine, sur une session où la machine était ~1,7 fois plus rapide (46 M caractères
en 600 s au lieu de 27–34 M ici). À 3 graines, la meilleure valeur jamais atteinte est
**2,5006** (graine 1, à 6 min) et la moyenne à 6 min est 2,5104. Il faut donc lire :
« 2,51 bpc vers 4 à 6 minutes », pas « 2,50 à 3 minutes ».

---

## 2. Croisement avec R1 : le gain de l'optimiseur survit-il ?

**Les fichiers de R1 ne sont pas lisibles depuis mon chat** :
`results/recherche/tokenisation-donnees/` n'existe pas ici et le dossier de l'autre agent
répond `Permission denied` ; sa branche git (`freebuff/917a4487…`) est **vide** (aucun
commit). Je n'ai donc pas pu utiliser son BPE exact ni vérifier son 2,345 bpc.

J'ai reconstruit un équivalent, et je le déclare comme tel : **3 000 000 de caractères**
(Candide, Les Misérables T1, L'île mystérieuse, Vingt mille lieues, Madame Bovary) et un
**BPE octets de 1024 jetons** entraîné dessus (`data3/`, 2,473 caractère/jeton en
entraînement, 2,254 en validation). Modèle : `emb=16 hid=64 vocab=1024` = **98 688
paramètres**. Validation : 100 000 caractères du Tour du monde (même texte que le tour 1).
Le bpc est toujours en **bits par caractère** (bits par jeton divisés par les caractères
couverts), donc comparable aux chiffres octets.

600 s, 3 graines, même budget pour les deux optimiseurs (`runs/t2_*`) :

| optimiseur | bpc brut moyen | bpc EMA moyen | écart-type (brut) |
|---|---|---|---|
| SGD 1,0 cosinus | **2,7567** | **2,7428** | 0,013 |
| AdamW 3e-3 cosinus | 2,8646 | 2,8632 | 0,025 |

**Le gain de l'optimiseur se garde** : −0,108 bpc brut (−0,120 avec EMA) quand la
tokenisation et la donnée changent, contre −0,060 brut au tour 1 sur les octets. Même
signe, même ordre de grandeur, un peu plus fort.

**Les 2,345 bpc de R1 ne sont pas reproduits, et 1,9 n'est pas atteint** (mon meilleur
jeton : 2,74). Le problème n'est pas l'optimiseur, c'est la capacité : à 98 688 paramètres
la tête de sortie (1024 classes × 64) mange 66 % des poids et il ne reste que 64 unités
cachées. Preuve par le contrôle ci-dessous : sur **le même corpus de 3 M en octets** avec
le modèle octets de 103 424 paramètres, on descend bien plus bas.

Contrôle octets sur 3 M (600 s, **1 graine**, donc tendance déclarée, `runs/t2b_*`) :

| modèle (≈100 k paramètres, 600 s) | données | graines | bpc brut | bpc EMA |
|---|---|---|---|---|
| GRU octets (t1_) | 1 M | 3 | 2,5459 | 2,5237 |
| GRU octets | **3 M** | 1 | **2,3541** | **2,3353** |
| GRU octets, AdamW | 3 M | 1 | 2,4498 | 2,4405 |
| GRU BPE 1024 | 3 M | 3 | 2,7567 | 2,7428 |

Passer de 1 M à 3 M de caractères vaut ~0,19 bpc sur mon banc. **Je ne peux pas en
conclure que « c'est la donnée et pas la tokenisation »** : mon corpus n'est pas celui de
R1, et son contrôle à paramètres égaux (octets 2,641 / BPE 512 2,593 / BPE 1024 2,586,
intervalles disjoints) est plus solide que mon observation à une graine. Ce qui reste
mesuré chez moi : mon BPE 1024 de 98 688 paramètres fait 2,74 là où mon modèle octets de
103 424 paramètres fait 2,34. La cause (capacité de la tête de sortie plutôt que
tokenisation) est une **hypothèse non prouvée**.

---

## 3. L'EMA remplace-t-il de l'entraînement ? (3 graines, 4 000 pas = 8,19 M caractères)

| variante | bpc brut | bpc EMA | gain EMA |
|---|---|---|---|
| décroissance 0,99 | 2,6526 | 2,5469 | +0,106 |
| décroissance 0,998 | 2,6640 | 2,5259 | +0,138 |
| décroissance **0,999** | 2,6621 | **2,5196** | **+0,143** |
| 0,998, EMA démarrée à mi-parcours | 2,6557 | 2,5298 | +0,126 |
| pas d'EMA (mêmes runs, poids bruts) | 2,6640 | — | — |

- **0,999 ≥ 0,998 > 0,99.** L'écart 0,999 contre 0,998 (0,006) est dans le bruit de
  graine (écart-type 0,008) ; 0,99 est nettement pire (+0,027).
- **Démarrer l'EMA à la moitié du run ne coûte rien** : 2,5298 contre 2,5259, écart 0,004,
  sous le bruit. On peut donc lancer l'EMA tard et économiser la mémoire de la première
  moitié, sans perte mesurable.

**Combien de secondes l'EMA économise-t-elle ?** Comparaison directe, graine par graine,
sur la courbe de 10 minutes (`runs/t1_*`) : l'EMA à 4 min (2,518 / 2,515 / 2,522) est
**meilleure que les poids bruts à 10 min** (2,540 / 2,540 / 2,558). Les poids bruts
n'atteignent jamais le niveau de l'EMA dans la fenêtre de 10 minutes.

> **L'EMA vaut plus de 6 minutes d'entraînement** (360 s au minimum), soit >60 % du budget,
> et son coût est de ~0,3 % de débit (une copie de 103 k paramètres par pas).

---

## 4. Le plateau de 2,49 : l'optimiseur ou le modèle ?

Même recette SGD+EMA, même budget (**4 000 pas = 8 192 000 caractères**), 3 graines,
1 M de caractères (`runs/t4_*`, `runs/f1_sgd_s*` pour la largeur 128) :

| largeur | paramètres | bpc brut moyen | bpc EMA moyen | chars/s |
|---|---|---|---|---|
| hid 128 | 103 424 | 2,6593 | 2,5277 | 57–77 k |
| hid 200 | 200 048 | 2,5709 | **2,4303** | 32–35 k |
| hid 305 | 396 713 | 2,5372 | **2,4051** | 19–28 k |

- 103 k → 200 k : **−0,097 bpc** pour 2× les paramètres.
- 200 k → 397 k : **−0,025 bpc** pour 2× de plus, et 2 à 3 fois plus lent par pas.

**Verdict : le plafond est le modèle (et la donnée), pas l'optimiseur.** Le même optimiseur
descend à 2,405 quand on double deux fois la largeur ; il ne peut pas faire mieux que
2,52 à 103 k parce que le modèle n'a pas la capacité. Et à 3 M de caractères, le même
modèle de 103 k descend à 2,335 sans changer d'optimiseur (section 2) : la donnée compte
autant que la largeur.

---

## 5. Coût de ce tour

32 runs enregistrés, **10 909 s = 3 h 02 de calcul** (dont ~7 min perdus sur un run
interrompu et refait). Aucun run n'a dépassé 10 minutes. C'est au-dessus des 2 h 30
annoncées au tour 1 : le croisement R1 (6 × 600 s) et les deux largeurs ont coûté cher.

---

## 6. Verdict

**Partiel.**

| question | résultat |
|---|---|
| 1. recette à 10 min, 3 graines | **réussi** : 2,546 brut / 2,524 EMA à 10 min, plateau à 4 min, 60 % du calcul gaspillé |
| 2. croisement R1 | **partiel** : le gain de l'optimiseur se garde (−0,108 bpc sur BPE), mais les fichiers de R1 sont illisibles, son 2,345 n'est pas reproduit et 1,9 n'est pas atteint (2,74 en jetons, 2,335 en octets sur 3 M) |
| 3. EMA remplace-t-elle de l'entraînement | **réussi** : >6 min économisées, 0,999 ≥ 0,998 > 0,99, EMA démarrée à mi-parcours sans perte |
| 4. plateau : optimiseur ou modèle | **réussi** : c'est le modèle et la donnée (2,528 → 2,430 → 2,405 en élargissant) |

Chiffres clés, intervalles sur 3 graines :
- recette SGD à 10 min : **2,524 ± 0,010** (EMA), 2,546 ± 0,010 (brut) ;
- plateau : **4 minutes**, au-delà le bpc ne descend plus ;
- SGD contre AdamW sur BPE 1024 : **2,7428 contre 2,8632**, soit **−0,120** ;
- EMA : **−0,143 bpc** à 0,999 en 4 000 pas, et **>360 s** d'entraînement économisées ;
- largeur : **2,528 / 2,430 / 2,405** bpc (103 k / 200 k / 397 k) ;
- 3 M d'octets : **2,335** avec la recette, contre 2,44 avec AdamW.

## 7. La recette exacte à utiliser

```
optimiseur : SGD, lr = 1.0, momentum = 0.9, nesterov = true
gradient   : clip de norme globale à 1.0
horaire    : cosinus, plancher 0.1 × lr, horizon = 4 min sur 1 M de caractères,
             7 à 10 min sur 3 M (le plateau recule avec la donnée)
modèle     : GRU 1 couche, emb 32, hid 128 (103 424 params), entrée octets
lots       : batch 32, séquence 64
précision  : float32, 1 thread (bf16 et 2 threads n'apportent rien, cf. tour 1)
évaluation : poids moyennés EMA, décroissance 0.999, démarrée au plus tôt
données    : 3 M de caractères minimum ; le BPE 1024 n'aide pas à cette taille de modèle
arrêt      : 4 minutes CPU (~11 M caractères vus sur 1 M de corpus)
```

Résultat attendu avec cette recette : **2,33 bpc sur 3 M d'octets en 10 minutes**
(1 graine mesurée), **2,52 sur 1 M à 4 minutes** et 2,51 à 6 minutes (3 graines).

## 8. Fichiers et reproduction

Nouveaux fichiers (les anciens du tour 1 sont intacts) :

- `results/recherche/optimisation/configs/t1.jsonl` … `t4.jsonl` — les 32 configurations
- `results/recherche/optimisation/runs/t1_*`, `t2_*`, `t2b_*`, `t3_*`, `t3b_*`, `t4_*` —
  `step.csv`, `eval.csv`, `summary.json` par run
- `results/recherche/optimisation/prep_corpus3m.py`, `bpe_prep.py` (corpus 3 M + BPE 1024)
- `results/recherche/optimisation/bench_tok.py` (modèle à jetons, bpc par caractère)
- `results/recherche/optimisation/ema_econ.py` (secondes économisées par l'EMA)
- `results/recherche/optimisation/data3/` (train, val, jetons, offsets, tokenizer.json)

```bash
cd results/recherche/optimisation
python prep_corpus3m.py data3 && python bpe_prep.py     # corpus 3 M + BPE 1024
python run_grid.py configs/t1.jsonl logs/totals.csv      # recette 10 min, 3 graines
python run_grid.py configs/t2.jsonl logs/totals.csv      # croisement BPE, 3 graines
python run_grid.py configs/t34.jsonl logs/totals.csv     # EMA + largeurs
python bench_tok.py configs/t2.jsonl                     # version jetons (bpc/caractère)
```

## 9. Limites

- **R1 n'est pas vérifiable depuis mon chat** : son dossier est protégé et sa branche git
  est vide. Mon corpus 3 M et mon BPE 1024 sont une reconstruction, pas ses fichiers. Le
  comparatif « 2,345 → 1,9 » reste donc ouvert : il faut copier ses fichiers dans mon
  dossier pour le trancher.
- Les deux runs « octets sur 3 M » n'ont **qu'une graine** : tendance, pas résultat.
- La largeur 397 k coûte 2 à 3 fois plus cher par pas ; à budget de temps égal (10 min au
  lieu de 4 000 pas) son avantage serait plus faible que 0,12 bpc.
- Le plateau à 4 minutes vaut pour un corpus de 1 M (30–45 époques). Sur 3 M, l'EMA
  continue de descendre entre 3 et 10 minutes (2,3724 → 2,3353, soit −0,037, 1 graine)
  puis s'arrête vers 7 minutes : le plateau recule quand la donnée augmente.
