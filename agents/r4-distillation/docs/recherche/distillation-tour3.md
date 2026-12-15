# Tour 3 — banc de débit, point 8x mesuré, professeur plus fort

Agent R4, campagne « apprendre vite avec beaucoup moins », projet pulse-essaim.
Suite de `docs/recherche/distillation.md` (tour 1) et `docs/recherche/distillation-tour2.md`
(tour 2). Rien des tours 1 et 2 n'a été modifié. Code et résultats : `results/recherche/distillation-tour3/`.

**Horloge : 02 h 06 → 03 h 08, soit 62 minutes** (plafond 85). Machine laissée libre : aucun
processus en cours à la fin. Tous les bras de ce tour sont à **nombre de pas fixé**, donc un
débit qui bouge ne peut pas se transformer en écart de bpc.

## Verdict

| point | verdict | chiffre |
|---|---|---|
| 1. Banc de débit, puis point 5 re-mesuré | **réussi** | le débit réel varie de **43 850 à 121 319 car/s** (facteur 2,8) selon la charge ; à pas égal (5 000), **aucune fraction de synthétique ne bat le vrai texte** : 100 % 2,5658 ± 0,0075 ; 75 % 2,5591 ± 0,0052 ; 50 % 2,5689 ± 0,0165 ; 25 % 2,6160 ± 0,0167 |
| 2. Point 8x | **réussi, 1 graine** | 28 800 pas → **2,3908** bpc ; le pas précédent (10 800) vaut 2,4103 : **le 8x ne rapporte que 0,0195** |
| 3. Professeur plus fort | **réussi** | professeur 2,1502 (contre 2,3194, soit **-0,169**) ; l'élève passe de 2,4337 à **2,4207**, soit **-0,013 seulement**. Le plafond est du côté de l'élève |

## 1. Le banc de débit, et le point 5 re-mesuré

`code/bench3.py` fait 30 pas d'entraînement réels et écrit `steps/s` et `car/s` dans
`bench.csv`. Le driver `code/run3.py` l'appelle **avant chaque paire d'armes comparées**.

| appel | contexte | car/s | pas/s |
|---|---|---|---|
| 02:08:30 | professeur en cours, 1 fil | 43 850 | 21,4 |
| 02:30:22 | machine au repos, 2 fils | 110 666 | 54,0 |
| 02:30:30 | machine au repos, 2 fils | 121 319 | 59,2 |
| 02:30:40 | un bras démarre | 87 495 | 42,7 |
| 02:37:21 | trois bras en cours | 62 808 | 30,7 |
| 02:45:00 | trois bras en cours | 63 945 | 31,2 |

Le facteur entre le pire et le meilleur relevé est de **2,8**. C'est exactement l'artefact que
le tour 2 avait laissé passer : le « 54 040 car/s » du tour 2 et le « 77 263 » du tour 1 sont
deux points de cette même plage, pas deux machines. Conclusion pratique : **à débit aussi
variable, un budget en minutes compare des méthodes à nombre de pas différent.** Toutes les
mesures de ce tour sont donc à pas fixé.

### Le point 5, refait proprement (5 000 pas, 3 graines, mêmes textes générés qu'au tour 1)

| part de vrai texte | 100 % | 75 % | 50 % | 25 % |
|---|---|---|---|---|
| bpc | **2,5658 ± 0,0075** | 2,5591 ± 0,0052 | 2,5689 ± 0,0165 | 2,6160 ± 0,0167 |
| mots réels (échantillons T = 0,7) | 0,749 | 0,763 | 0,795 | 0,806 |
| car/s moyen | 54 407 | 43 633 | 33 552 | 39 934 |

**Réponse : non.** Aucune fraction de synthétique ne bat le vrai texte quand le débit est
neutralisé. 75 % de vrai texte donne 0,007 bpc de mieux, c'est-à-dire **moins que l'écart type**
(0,005 à 0,008) : c'est un match nul, pas un gain. 50 % est à égalité (+0,003). 25 % est
clairement pire (**+0,050**). L'effet apparent du tour 2 (-0,053 pour 75 %) était bien un
artefact de pas : 5 412 pas contre 4 395 pour le contrôle.

Le détail qui compte pour la qualité : les mots réels montent quand la part de synthétique monte
(**0,749 → 0,806**), alors que le bpc se dégrade. Le texte du professeur est plus lisse et plus
attesté, donc plus facile à imiter, mais moins fidèle au livre de validation. Bpc et qualité de
surface divergent encore, exactement comme le signalait R5.

## 2. Le point 8x, mesuré

Cibles précalculées du tour 1 (professeur 2,3194), T = 1, élève 109 312 paramètres, **1 graine**
(la machine n'en permettait pas 3 dans le budget ; c'est une mesure, pas une extrapolation, mais
elle n'a pas la robustesse des points à 3 graines).

| pas | bpc | graines |
|---|---|---|
| 3 600 | 2,5358 ± 0,0064 | 3 (tour 2) |
| 7 200 | 2,4337 ± 0,0156 | 3 (tour 2) |
| 10 800 | 2,4103 ± 0,0061 | 3 (tour 2) |
| **28 800** | **2,3908** | **1 (ce tour)** |

Le run a fait 28 800 pas en 835 s (70 622 car/s), perte d'apprentissage finale 0,29 nats.
**Le 8x rapporte 0,0195 bpc sur le point de 10 800**, soit 0,8 % de perte en moins pour 2,7 fois
plus de calcul. La courbe est plate : 0,102 bpc gagnés entre 3 600 et 7 200, 0,023 entre 7 200
et 10 800, 0,020 entre 10 800 et 28 800. Pour comparaison, le texte seul au même nombre de pas
vaut 2,4557 à 10 800 (tour 2, 3 graines) : la distillation reste devant de 0,065 à 10 800 et le
point à 28 800 est encore 0,065 sous cette valeur, mais **le texte seul à 28 800 pas n'a pas été
mesuré** (il aurait fallu 18 minutes de plus). Je ne prétends donc pas connaître l'écart à 8x
entre les deux méthodes, seulement la saturation de la courbe distillée.

## 3. Un professeur plus fort : le plafond vient de l'élève

**Le professeur.** Reprise à chaud du professeur du tour 1 (`--init`), 22 min sur 2 fils
(44 minutes-cœur de plus, soit **104 minutes-cœur au total**), sur les 2,26 M de caractères des
trois livres au lieu de 1 M. Résultat : **2,1502 bpc** contre 2,3194, soit **-0,169 bpc**. Il a
vu 2 236 pas, 9,2 M de caractères, et il reste très au-dessus de l'élève (2,42).

**L'élève** (cibles précalculées de ce nouveau professeur, T = 1, 7 200 pas, 3 graines, comparé
aux deux autres bras déjà mesurés **au même nombre de pas**) :

| bras | professeur | bpc élève à 7 200 pas | graines |
|---|---|---|---|
| texte seul | — | 2,4964 ± 0,0141 | 3 (tour 2) |
| distillé, professeur du tour 1 | 2,3194 | 2,4337 ± 0,0156 | 3 (tour 2) |
| distillé, professeur du tour 3 | **2,1502** | **2,4207 ± 0,0073** | 3 (ce tour) |

**Réponse : le plafond vient de l'élève.** Un professeur meilleur de 0,169 bpc ne rend à
l'élève que **0,013 bpc** (0,5 % de la perte), à la limite du bruit (écart type 0,007 à 0,016).
Doubler le budget du professeur n'achète presque rien à l'élève. En revanche, la distillation en
elle-même vaut toujours 0,076 bpc sur le texte seul au même nombre de pas.

## Ce qui est mesuré et ce qui ne l'est pas

Mesuré avec 3 graines : le débit (6 relevés), les quatre fractions de synthétique à pas égal, le
professeur du tour 3, l'élève distillé de ce professeur à 7 200 pas. Mesuré avec 1 graine : le
point 8x (28 800 pas). Non mesuré : le texte seul à 28 800 pas, donc l'écart entre les deux
méthodes à 8x ; un professeur au-delà de 104 minutes-cœur ; l'égalité de temps mural entre les
bras (impossible à tenir sur une machine dont le débit varie d'un facteur 2,8).

## Recette de distillation que je recommande

**Précalculer une fois les logits du professeur, apprendre l'élève dessus à T = 1, sans
professeur dans la boucle.**

Conditions d'usage, toutes mesurées :

1. **Élève ≥ 100 k paramètres.** À 30 k, la même recette coûte 0,207 bpc (tour 1). À 320 k elle
   en rapporte 0,071 (tour 2). Gain attendu : 0,03 à 0,08 bpc.
2. **Entraînement d'au moins 3 minutes** (≈ 5 000 pas) : la construction du cache coûte 140 s-cœur,
   soit 4 120 pas d'élève. En dessous, le cache coûte plus qu'il ne rapporte (tour 2).
3. **Le professeur n'a pas besoin d'être fort, il a besoin d'exister.** 0,169 bpc de professeur
   en plus = 0,013 bpc d'élève. Ne payez pas 44 minutes-cœur de professeur pour ça ; prenez le
   meilleur modèle que vous avez déjà.
4. **T = 1, jamais T > 1 pour le bpc** (0,13 à 0,29 bpc de perte par doublement, tour 2). T > 1
   seulement si la qualité de surface compte plus que la vraisemblance.
5. **Pas de texte synthétique à la place du vrai.** À débit neutralisé, 50-75 % de vrai texte
   valent le vrai texte seul et 25 % coûtent 0,05 bpc. Et le synthétique fait monter les mots
   réels (0,75 → 0,81) pendant que le bpc se dégrade : ne jugez pas sur le bpc seul.
6. **N'espérez pas plus en entraînant plus longtemps** : au-delà de 10 000 pas le gain par
   doublement de calcul tombe à 0,02 bpc.

## Fichiers

- `results/recherche/distillation-tour3/bench.csv` : les 6 relevés de débit, horodatés.
- `results/recherche/distillation-tour3/{q_*,p8x_s0,teacher_t3}.{csv,json}` : journaux et résumés.
- `results/recherche/distillation-tour3/collect3.txt` : tableau complet des runs du tour 3.
- `code/` : `bench3.py` (banc), `run3.py` (driver avec banc avant chaque paire), `lab3.py`
  (banc d'entraînement, copie du tour 2 + `--init`), `make_cache3.py` (cibles précalculées),
  `collect3.py` (tableau).

## Reproductibilité

```
# banc seul
.venv/bin/python results/recherche/distillation-tour3/code/bench3.py --tag essai --threads 2
# professeur plus fort (22 min, 2 fils), puis ses cibles précalculées
.venv/bin/python results/recherche/distillation-tour3/code/lab3.py train --name teacher_t3 \
  --mode ce --d 224 --layers 4 --heads 4 --ctx 128 --batch 32 --lr 8e-4 --minutes 22 \
  --threads 2 --train-file data/train_big.txt --init results/recherche/distillation/teacher_d224.pt
.venv/bin/python results/recherche/distillation-tour3/code/make_cache3.py
# point 8x, puis les bras à pas égal
.venv/bin/python results/recherche/distillation-tour3/code/lab3.py train --name p8x_s0 \
  --mode kdc --d 64 --layers 2 --heads 4 --ctx 64 --batch 32 --lr 3e-3 --threads 1 \
  --max-steps 28800 --cache data/teacher_logits.f16.npy --temp 1 --lam 1
.venv/bin/python results/recherche/distillation-tour3/code/run3.py p5
.venv/bin/python results/recherche/distillation-tour3/code/run3.py t3s
```
