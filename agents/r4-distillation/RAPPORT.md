# R4 — Distillation et données synthétiques

Agent R4, campagne « apprendre vite avec beaucoup moins », pulse-essaim.
Trois tours de travail sur CPU, corpus Gutenberg français (livres 1 à 3 pour l'entraînement,
livre 4 pour la validation), texte normalisé en ASCII (accents retirés) : 1 octet = 1 caractère,
donc le bpc est par caractère.

Modèle : petit transformeur pre-LN à embeddings liés (élève 109 312 paramètres, professeur
2 467 136, petit élève 30 228). Toutes les comparaisons du tour 3 sont à **nombre de pas fixé**,
car le débit de la machine varie d'un facteur 2,8.

## Ce qui a été fait

### Tour 1 — socle et premières mesures (`docs/recherche/distillation.md`)
- Corpus, vocabulaire de 80 caractères figé sur le professeur, professeur 2,32 bpc.
- Découverte et correction d'un bug KL : `F.kl_div(..., reduction="batchmean")` sur des logits
  à somme non normalisée donne une pénalité 64 fois trop grande et diverge à T = 2. Les runs
  fausses sont dans `results/recherche/distillation/discarded/`.
- Élève texte seul 2,466 ± 0,021 ; distillation en direct T = 1 2,666, T = 2 2,945 (pire) ;
  distillation avec cibles précalculées 2,463 (égale ou meilleure, sans professeur dans la boucle).
- Synthétique 0/25/50/100 % : 2,678 / 2,549 / 2,501 / 2,461.
- Curriculum facile → difficile 2,909 contre aléatoire 3,011.
- Petit élève 30 k : texte 2,738 contre distillation 2,945 ; le cache coûte plus qu'il ne rend.

### Tour 2 — contrôler le débit, balayer les réglages (`docs/recherche/distillation-tour2.md`)
- Référence reproduite : texte seul 2,4679 ± 0,0013 ; professeur 2,3194.
- Cibles précalculées contre texte seul, à pas égal : −0,087 / −0,063 / −0,045 bpc à
  3 600 / 7 200 / 10 800 pas.
- Élève 320 k : −0,071 bpc. Ordre des températures : T = 1 < T = 2 < T = 4.
- Balayage de lambda (0 → 1) : 2,4679 / 2,4667 / 2,4512 / 2,4332 / 2,4147 ; lambda = 1 retenu.
- Le point 5 (fractions de synthétique) était confondu par le nombre de pas.
- Le point 8× a été tué deux fois : budget du tour, puis redémarrage du runner.

### Tour 3 — banc de débit, 8× mesuré, professeur plus fort (`docs/recherche/distillation-tour3.md`)
17 runs, 107,1 minutes-cœur, 62 minutes d'horloge (plafond 85), machine laissée libre.

**Banc de débit** (`results/recherche/distillation-tour3/bench.csv`, 6 relevés horodatés,
lancé avant chaque paire d'armes) : **43 850 à 121 319 car/s**, facteur **2,8**. Le
« 54 040 car/s » du tour 2 et le « 77 263 » du tour 1 sont dans la même plage : un budget en
minutes compare des méthodes à nombre de pas différent.

**Point 5 refait à pas égal (5 000 pas, 3 graines) — verdict : réussi (réponse négative nette).**

| part de vrai texte | 100 % | 75 % | 50 % | 25 % |
|---|---|---|---|---|
| bpc | **2,5658 ± 0,0075** | 2,5591 ± 0,0052 | 2,5689 ± 0,0165 | 2,6160 ± 0,0167 |
| mots réels | 0,749 | 0,763 | 0,795 | 0,806 |

Aucune fraction de synthétique ne bat le vrai texte à débit neutralisé : 75 % est un match nul
(moins que l'écart type), 25 % coûte +0,050 bpc. Les mots réels augmentent quand le bpc se
dégrade : bpc et qualité de surface divergent. L'effet du tour 2 était un artefact de pas
(5 412 pas contre 4 395 pour le contrôle).

**Point 8× (28 800 pas, 1 graine) — verdict : réussi (1 graine).**
2,3908 bpc, 835 s, 70 622 car/s. Progression : 2,5358 / 2,4337 / 2,4103 / **2,3908** aux pas
3 600 / 7 200 / 10 800 / 28 800. Le 8× ne rapporte que **0,0195 bpc** : la courbe est plate.

**Professeur plus fort — verdict : réussi. Le plafond est du côté de l'élève.**
Professeur repris à chaud (`--init`), 22 min × 2 fils sur 2,26 M de caractères (104 min-cœur
au total) : **2,1502** contre 2,3194, soit **−0,169 bpc**. Élève à 7 200 pas, 3 graines :

| bras | professeur | bpc élève |
|---|---|---|
| texte seul | — | 2,4964 ± 0,0141 |
| distillé, ancien professeur | 2,3194 | 2,4337 ± 0,0156 |
| distillé, nouveau professeur | **2,1502** | **2,4207 ± 0,0073** |

Un professeur meilleur de 0,169 bpc ne rend que **0,013 bpc** à l'élève (limite du bruit).

## Recette recommandée

**Précalculer une fois les logits du professeur, apprendre l'élève dessus à T = 1, sans
professeur dans la boucle.** Conditions d'usage, toutes mesurées :

1. Élève ≥ 100 k paramètres (à 30 k la recette coûte 0,207 bpc ; à 320 k elle en rapporte
   0,071). Gain attendu : 0,03 à 0,08 bpc.
2. Entraînement d'au moins 3 minutes (≈ 5 000 pas) : le cache coûte 140 s-cœur, soit 4 120 pas
   d'élève. En dessous, le cache coûte plus qu'il ne rapporte.
3. Le professeur n'a pas besoin d'être fort, il a besoin d'exister : ne payez pas 44 min-cœur
   de professeur pour 0,013 bpc.
4. T = 1 pour le bpc ; T > 1 seulement si la qualité de surface prime (0,13 à 0,29 bpc de perte
   par doublement de T).
5. Pas de texte synthétique à la place du vrai.
6. N'espérez pas plus en entraînant plus longtemps : au-delà de 10 000 pas, le gain par
   doublement de calcul tombe à 0,02 bpc.

## Ce qui reste

- Texte seul à 28 800 pas : non mesuré, donc l'écart entre distillation et texte seul à 8×
  n'est pas connu (seule la saturation de la courbe distillée l'est).
- Point 8× à 3 graines : mesuré à 1 graine seulement.
- Professeur au-delà de 104 minutes-cœur : non testé.
- Égalité de temps mural entre bras : impossible à tenir sur une machine dont le débit varie
  d'un facteur 2,8 ; les comparaisons sont à pas fixé.

## Fichiers

- `docs/recherche/distillation.md`, `distillation-tour2.md`, `distillation-tour3.md` : les trois notes.
- `results/recherche/distillation/`, `distillation-tour2/`, `distillation-tour3/` : journaux
  csv/json/log de chaque run, tableaux `collect*.txt`, courbes `bench.csv`, et le code des
  expériences (`code/` dans chaque dossier de tour).
- `src/` : `distill_lab.py`, `make_teacher_cache.py`, `run_all.py`, `collect.py`, `check_cache.py`
  (code du tour 1, cache KV vérifié, écart max 0,0).
- Exclus : poids `.pt`, cache de logits `.npy` (160 Mo), corpus brut `data/`, `__pycache__`.
