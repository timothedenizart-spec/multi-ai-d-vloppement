# R3 — Optimisation et vitesse d'apprentissage (CPU seul)

Chantier : trouver les réglages qui font apprendre plus vite un très petit modèle de
langue français (≈100 000 paramètres, CPU seul, 1 thread par run, 2 workers).
Protocole commun : `recherche-rapide.md` (corpus Gutenberg, empreintes SHA-256,
3 graines pour tout chiffre annoncé, runs ≤ 10 min sauf le run long de 20 min du tour 3).

Contenu du paquet : `agents/r3/docs/` (3 notes détaillées, tours 1 à 3) et
`agents/r3/results/recherche/optimisation/` (code, configs, logs, CSV/JSON des runs).
Corpus brut (`data/`, `data3/`, `data10/`), poids `.pt` et `__pycache__` exclus.

## Fait

**Banc** : GRU octets `emb=32, hid=128` = 103 424 paramètres (dans ±10 % de 100 000).
Validation fixe : 12 lots × 64 fenêtres × 128 octets. Métrique : bits par caractère (bpc).
Validations : 1 M (`data/`, sha256 `7afa77b6…`), 3 M (`data3/`, sha256 `0da7b3f9…`),
10 M (`data10/`, sha256 `6b965338…`). La vitesse machine dérive d'un facteur ~2 à ~5
entre sessions : seules les mesures d'une même session sont comparées, et les
comparaisons de qualité se font à nombre de pas/caractères égal.

**Tour 1 — optimiseurs** (4 000 pas, 3 graines, 103 k params) : SGD 1.0 + momentum 0.9
nesterov + clip 1.0 + cosinus devant AdamW, Muon et Lion. EMA très rentable avec SGD.
bf16 = bruit, `torch.compile` échoue (`Python.h` absent), aot_eager −4 %, 2 threads +12 %.

**Tour 2 — robustesse de la recette** : budget complet 10 min, balayage EMA, trois
largeurs de modèle, corpus 3 M + BPE 1024 reconstruit (R1 illisible à ce moment),
comparaison SGD / AdamW à budget égal.

**Tour 3 — durée et arrêt** : courbes minutes → bpc sur 3 M et 10 M (3 graines), run
20 min sur 10 M (1 graine), règle d'arrêt t95 (95 % du gain), test du cosinus aligné
contre étiré, contrôle honnête à temps de mur égal SGD+EMA contre AdamW.

**Correction** : la phrase du tour 2 « c'est la donnée qui fait descendre, pas la
tokenisation » est reformulée en hypothèse non prouvée (le contrôle à paramètres égaux
de R1 va dans l'autre sens).

**Coût total** : tour 1 = 8 811 s (48 runs) ; tour 2 = 10 909 s (32 runs) ;
tour 3 = 7 706 s (19 runs, 85 min d'horloge). Aucun run n'a dépassé 20 min.

## Chiffres obtenus

Tous à 3 graines sauf mention contraire.

- **Tour 1, 4 000 pas, bpc brut / EMA** : SGD 1.0 cosinus **2,6593 / 2,5277** ;
  Muon 3e-4 2,6918 / 2,6977 ; AdamW 3e-3 2,7194 / 2,6966 ; Lion 3e-3 3,8008 / 3,7819
  (échoue). EMA −0,132 bpc avec SGD.
- **Tour 2, 10 min, 1 M** : 2,5459 brut / 2,5237 EMA. Plateau vers 4 min (le mieux :
  2,5104 à 6 min). Le « 2,50 bpc à 176 s » du tour 1 n'est pas reproduit (1 graine,
  machine plus rapide) : lire « 2,51 bpc vers 4 à 6 min ».
- **Tour 2, BPE 3 M, 600 s, EMA** : SGD 2,7428 contre AdamW 2,8632. Octets 3 M (1 graine) :
  SGD 2,3353 contre AdamW 2,4405. EMA 0,999 meilleure (2,5196). Largeurs 103 k / 200 k /
  397 k : 2,5277 / 2,4303 / 2,4051.
- **Tour 3, courbes EMA (3 graines)** — 3 M : 1 min 2,7977 / 2 min 2,4192 / 4 min 2,3921 /
  6 min 2,3683 / 10 min **2,3607 ± 0,022**. 10 M : 2,5104 / 2,3790 / 2,3344 / 2,3054 /
  10 min **2,2822 ± 0,012**. 10 M, 20 min (1 graine) : 2,3023 à 10 min, 2,2664 à 20 min.
  L'EMA à 1 min est inutilisable (écart-type 0,20) ; elle devient bonne après ~2 min.
- **Tour 3, règle d'arrêt (t95)** : 288 s (4,8 min) sur 3 M ; 482 s (8,0 min) sur 10 M
  (réf. 10 min) ; 840 s (14 min) sur 10 M (réf. 20 min, 1 graine). Perdu à 2 min :
  0,0585 / 0,0968 / 0,1149 bpc ; à 4 min : 0,0313 / 0,0522 / 0,0763 bpc.
  Plateau réel : ~6 min sur 3 M, ~15–20 min sur 10 M. Le « plateau à 4 min » du tour 2
  était celui du corpus de 1 M, pas celui de la méthode.
- **Tour 3, cosinus** : aligné 240 s = 2,3238 contre étiré 600 s = 2,3242 (10 M, 3 graines)
  → **Δ 0,0004 bpc**, aucun effet. Inutile d'aligner la fin du cosinus sur l'arrêt.
- **Tour 3, temps de mur égal (3 M, 4 min)** : SGD+EMA 2,3904 contre AdamW+EMA 2,5552
  → **−0,165 bpc** ; poids bruts 2,4041 contre 2,5552 → −0,151 bpc. Le gain n'est pas
  un effet du comptage en pas.

### Recette finale

```
optimiseur : SGD lr 1.0, momentum 0.9 nesterov, clip de norme 1.0, cosinus plancher 0.1
durée      : 5 min sur 3 M de caractères, 8 à 10 min sur 10 M
arrêt      : quand le gain devient < 0,01 bpc par minute (t95) ; la fin du cosinus
             peut rester étalée sur la durée du budget, l'aligner ne change rien
EMA        : 0.999, évaluée après 2 min (inutilisable avant), coût ~0,3 % de débit
```

**bpc attendu** : 2,36 ± 0,02 sur 3 M en 5 min ; 2,28 ± 0,01 sur 10 M en 10 min ;
2,27 sur 10 M en 20 min (1 graine).

## Reste à faire

- **Croisement avec R1** : le faire sur le BPE exact de R1 (désormais publié sur la
  branche `freebuff/r1-tokenisation`), 3 graines, 600 s. Le croisement du tour 2 portait
  sur un BPE 1024 reconstruit, pas sur le sien.
- **Run 20 min sur 10 M** : il n'a qu'une graine. Refaire à 3 graines avant de citer
  2,2664 comme résultat.
- **Au-delà de 20 min et de 10 M** : inconnu. La courbe 10 M descend encore de 0,016 bpc
  entre 10 et 20 min.
- **Coût réel de l'EMA** (~0,3 % de débit) : chiffre du tour 1, pas remesuré au tour 3.
- **Généralisation** : un seul modèle (GRU 103 k), un seul type de texte (Gutenberg).
  Pas de mesure de français réel produit (T = 0,7), hors budget.
