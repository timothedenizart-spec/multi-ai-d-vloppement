# R3 — Optimisation et vitesse brute d'entraînement (CPU seul)

Question : à modèle et données identiques, quels réglages font apprendre plus vite
(moins de temps CPU pour un bpc donné), et lesquels sont du bruit ?

Tout ce qui suit vient de commandes exécutées sur ce banc. Les CSV des runs sont dans
`results/recherche/optimisation/runs/<run>/` et le code qui les produit est dans
`results/recherche/optimisation/`.

---

## 1. Banc, corpus, modèle, métriques

**Corpus** (français, Project Gutenberg, découpage par livre) :

| fichier | octets | sha256 |
|---|---|---|
| `data/train.bin` (Candide + Les Misérables T1 + L'île mystérieuse) | 1 000 000 | `7afa77b6fc6526d77b4d39a0a3341a08218b0814c46bface7053f43693b61457` |
| `data/val.bin` (Le tour du monde en quatre-vingts jours, 100 000 premiers octets) | 100 000 | `43217dd680846aa4d782a6b278573b58a5f36e73644d138c70e2d8f8c270320d` |

Aucun livre n'est dans les deux ensembles. Entrée en **octets** (UTF-8), vocabulaire 256.

**Modèle de référence** (réécrit pour cette campagne) : `emb=32, GRU hid=128, tête
linéaire` = **103 424 paramètres** (dans la fourchette ±10 % de 100 000).

```
$ python -c "from bench_lib import n_params; print(n_params(32,128))"
103424
```

**Mesures** : bpc sur la validation (12 lots fixes de 64 fenêtres × 128 octets, mêmes
fenêtres pour tous les runs), chars vus par seconde, graine fixée, journal CSV par pas.
Chaque run s'arrête soit à l'horloge, soit à un nombre de pas fixé. Deux workers de
1 thread tournent en parallèle sur les 2 cœurs.

**Avertissement de mesure, important.** La vitesse de cette machine varie d'un moment à
l'autre : le même pas d'entraînement a coûté 10 ms puis 65 ms selon la session
(facteur ~5). Donc :
- les comparaisons de **qualité** ci-dessous sont faites à **nombre de pas et de
  caractères vus égaux** (12 runs de 4 000 pas = 8 192 000 caractères chacun) ;
- les chiffres de **chars/s** ne sont valables que dans une même session de mesure, et
  je les ai refaits en mesure entrelacée (3 tours alternés) pour les cas contestés ;
- un chiffre de chars/s isolé, pris à un autre moment, ne vaut rien.

---

## 2. Référence de contrôle (AdamW, 10 minutes, 1 graine)

```
$ python run_grid.py configs/f2.jsonl logs/totals.csv
{"name": "f2_adamw_600s", "opt": "adamw", "lr": 0.003, "sched": "cosine",
 "steps": 22451, "chars_per_s": 76432, "bpc_end": 2.6060, "bpc_ema_end": 2.6031}
```

| run | pas | caractères vus | bpc 1 min | bpc 3 min | bpc 10 min |
|---|---|---|---|---|---|
| AdamW 3e-3, cosinus (contrôle) | 22 451 | 46,0 M | 2,8428 | 2,6657 | **2,6060** (EMA 2,6031) |

C'est la base de comparaison de ce document (pas les chiffres du protocole commun).

---

## 3. Optimiseurs — classement à budget égal

Grille grossière de taux d'apprentissage par optimiseur, 180 s, 1 graine
(`runs/p1_*`, `runs/p1b`, table complète dans `logs/totals.csv`) :

| optimiseur | taux testés | meilleur taux | bpc à 3 min (brut / EMA) | ce qui casse |
|---|---|---|---|---|
| SGD + moment + norme | 3e-2 / 1e-1 / 3e-1 / 1 | 1,0 | 2,6393 / **2,5143** | ≥ 3 : divergence lente |
| AdamW | 1e-3 / 3e-3 / 1e-2 / 3e-2 | 3e-3 | 2,6806 / 2,6304 | 3e-2 : 3,0167 (instable) |
| Muon (NS5, RMS=1) | 3e-4 / 3e-3 / 1e-2 / 3e-2 | 3e-4 | 2,6582 / 2,6410 | 1e-2 : 3,63 ; 3e-2 : 4,59 |
| Lion | 3e-4 / 1e-3 / 3e-3 / 1e-2 | 3e-3 | 3,6940 / 3,6337 | tout est mauvais (3,6–4,1) |

**Confirmation à 3 graines, budget exactement égal : 4 000 pas = 8 192 000 caractères
par run** (12 runs, `runs/f1_*`) :

```
$ python analyze2.py f1_
name            chars     c/s     bpc     ema
f1_sgd_s0     8192000   57495  2.6329  2.5146
f1_sgd_s1     8192000   57375  2.6811  2.5236
f1_sgd_s2     8192000   76508  2.6641  2.5450
f1_muon_s0    8192000   49302  2.6833  2.6860
f1_muon_s1    8192000   49568  2.7101  2.7115
f1_muon_s2    8192000   70154  2.6821  2.6956
f1_adamw_s0   8192000   76468  2.7144  2.7001
f1_adamw_s1   8192000   65313  2.7412  2.7040
f1_adamw_s2   8192000   64944  2.7027  2.6858
f1_lion_s0    8192000   63729  3.7106  3.7210
f1_lion_s1    8192000   55286  3.9070  3.8811
f1_lion_s2    8192000   58601  3.7848  3.7435
```

| rang | optimiseur (meilleur réglage) | bpc moyen brut | écart-type | bpc moyen + EMA | écart-type |
|---|---|---|---|---|---|
| 1 | **SGD 1,0 + moment 0,9 + clip 1,0, cosinus** | **2,6593** | 0,024 | **2,5277** | 0,015 |
| 2 | Muon 3e-4 (matrices) + AdamW 3e-4 (le reste), cosinus | 2,6918 | 0,016 | 2,6977 | 0,013 |
| 3 | AdamW 3e-3, cosinus | 2,7194 | 0,020 | 2,6966 | 0,010 |
| 4 | Lion 3e-3 | 3,8008 | 0,098 | 3,7819 | 0,084 |

Écarts à retenir : SGD − AdamW = **0,060 bpc brut / 0,169 bpc avec EMA** au même nombre
de caractères. Muon et AdamW sont **à égalité** (0,03 d'écart brut, l'écart EMA est nul).
Lion est **hors course** (0,9 bpc de plus).

Pourquoi Lion échoue ici : Lion ne normalise pas par la magnitude adaptative, et sur un
GRU de 100 k paramètres à vocabulaire 256 c'est l'embedding et la tête (33 k paramètres)
qui portent l'essentiel du gain, et un pas de signe constant y est trop grossier. Toutes
les valeurs de taux essayées restent ≥ 3,6 bpc.

Muon : l'orthogonalisation coûte cher sur ce CPU (49–70 k chars/s contre 57–77 k pour
SGD) et **ne rend rien** en qualité. En taux constant ≥ 1e-2 il diverge (4,59 bpc à 3e-2).
En plus, l'EMA ne l'aide pas du tout (gain −0,006 bpc) : ses poids bougent peu.

---

## 4. Taux d'apprentissage : constant, cosinus, échauffement, muP

180 s, 1 graine (`runs/p2_*`) :

| réglage | bpc 1 min (EMA) | bpc 3 min (EMA) | verdict |
|---|---|---|---|
| SGD 1,0 constant | 2,5447 | **2,5143** | meilleure valeur à 3 min |
| SGD 1,0 cosinus | 2,5699 | 2,5247 | ~égal, mieux en fin de course |
| SGD 1,0 échauffement 2 % + cosinus | 2,5833 | 2,5318 | **aucun gain**, coûte 1–2 % au début |
| AdamW 3e-3 constant | 2,8081 | **2,6304** | |
| AdamW 3e-3 cosinus | 2,8388 | 2,6898 | **pire** à horizon 180 s |
| AdamW 3e-3 échauffement + cosinus | 2,8360 | 2,7265 | pire encore |

Conclusion : à budget court et horizon connu, un cosinus ne fait pas gagner (il coupe le
taux avant la fin utile) ; l'échauffement ne sert à rien sur ce modèle (pas d'instabilité
au départ). Le cosinus devient utile seulement sur 10 minutes (section 7 : SGD cosinus
atteint 2,4874 à 5 min, soit mieux que tout taux constant à 3 min).

**Transfert de type muP** (hid 64 = 43 648 param., hid 256 = 296 704 param., 180 s,
AdamW 3e-3 pris sur le petit modèle, 1 graine, `runs/p4_*`) :

| essai | taux | bpc 3 min (brut / EMA) |
|---|---|---|
| petit hid=64 | 3e-3 | 2,7971 / 2,7714 |
| grand hid=256, **même taux (transfert direct)** | 3e-3 | **2,6209 / 2,5626** |
| grand hid=256, taux caché × 0,25 (style muP) | 7,5e-4 | 2,7489 / 2,8223 |
| grand hid=256, taux global × 0,25 | 7,5e-4 | 2,8465 / 2,9490 |

Résultat honnête : **le taux trouvé sur le petit modèle s'est transféré tel quel** (et le
grand modèle fait mieux, malgré 3 à 4 fois moins de pas par seconde : 25–36 k chars/s
contre 118 k). Le réglage muP (taux caché ∝ 1/largeur) **a dégradé** le résultat ici :
0,13 bpc de plus que le transfert direct. Ce n'est pas une preuve contre muP en général
(un seul essai, 180 s, et AdamW est déjà quasi insensible à la largeur) : c'est la
mesure que muP n'apporte rien **sur ce banc**, et qu'il ne faut pas l'appliquer par
réflexe.

---

## 5. Hyperparamètres qui ne coûtent rien

180 s, 1 graine, base SGD 1,0 constant (`runs/p3_*`) :

| réglage | pas | caractères vus | bpc 3 min brut | bpc 3 min EMA |
|---|---|---|---|---|
| lot 16 | 9 884 | 10,1 M | 2,7919 | 2,5535 |
| lot 32 (base) | 6 108 | 12,5 M | 2,6393 | **2,5143** |
| lot 128 | 2 174 | 17,8 M | 2,6025 | 2,5399 |
| lot 128, taux × 2 | 2 170 | 17,8 M | 2,6148 | 2,5252 |
| sans EMA | 7 736 | 15,8 M | 2,6492 | — |
| EMA 0,99 | 7 730 | 15,8 M | 2,6531 | 2,5312 |
| pas 128 (séquence) | 4 267 | 17,5 M | 2,6119 | 2,5215 |
| clip désactivé (AdamW) | 8 410 | 17,2 M | 2,6853 | 2,6452 |
| clip 1,0 (AdamW) | 6 425 | 13,1 M | 2,6806 | 2,6304 |

**EMA : le seul gain gratuit net.** À 4 000 pas et 3 graines (section 3) :

| optimiseur | bpc brut | bpc + EMA 0,998 | gain | en % |
|---|---|---|---|---|
| SGD 1,0 | 2,6593 | 2,5277 | **−0,1316** | −5,0 % |
| AdamW 3e-3 | 2,7194 | 2,6966 | −0,0228 | −0,8 % |
| Lion 3e-3 | 3,8008 | 3,7819 | −0,0189 | −0,5 % |
| Muon 3e-4 | 2,6918 | 2,6977 | +0,0059 | +0,2 % |

Le gain EMA dépend de la « marche » des poids : énorme avec SGD (pas bruités), nul avec
Muon, faible avec AdamW. Et il **fond quand on laisse tourner** : sur 10 minutes, SGD
passe de 2,5178 brut à 2,5044 EMA seulement (−0,013). C'est un gain pour les budgets
courts, pas une amélioration du plafond. Une décroissance 0,99 est trop courte ici
(2,5312 contre 2,5143 pour 0,998).

**Taille de lot : bruit.** 16 → 128 change le bpc de 0,01–0,04, soit l'écart entre
graines (0,009–0,05). Le lot 128 voit 40 % de caractères de plus en 180 s mais fait 3
fois moins de mises à jour ; les deux effets s'annulent. **Décroissance des poids** : non testée séparément
(budget de calcul épuisé) — rien dans les runs ne permet de dire qu'elle aiderait ici.

**Clip de norme : bruit.** 2,6853 sans clip contre 2,6806 avec clip 1,0 (0,005 d'écart,
nettement sous le bruit de graine). Comme les gradients sont déjà petits, il ne déclenche
presque jamais. Le garder est sans risque, mais ce n'est pas un levier.

---

## 6. Coût machine réel (chars/s)

Mesure entrelacée, 3 tours alternés, 30 pas par mesure, modèle 103 424 paramètres,
`python sysbench2.py` (solo, aucun autre worker) :

| réglage | chars/s (3 mesures) | médiane | vs fp32 1 thread |
|---|---|---|---|
| fp32, 1 thread | 102 557 / 107 242 / 108 379 | 107 242 | référence |
| **bfloat16 (autocast), 1 thread** | 109 341 / 109 484 / 107 762 | **109 341** | **+2 %** |
| fp32, **2 threads** | 124 150 / 117 593 / 119 728 | **119 728** | **+12 %** |

- **bfloat16 : aucun gain.** +2 % dans la mesure entrelacée, et qualité identique
  (2 000 pas, AdamW 3e-3 : 2,8393 bf16 contre 2,8351 fp32). Une première passe, faite à
  un moment où la machine était 5 fois plus lente, donnait bf16 **2,1 fois plus lent**
  (18 227 contre 38 840 chars/s) : c'est exactement le genre de chiffre que la dérive de
  la machine fabrique. Sur ce CPU, bf16 n'est pas un levier — ni un piège.
- **2 threads : +12 %, pas +100 %.** Le GRU de 128 unités est trop petit pour que le
  parallélisme paie : 2 cœurs ne donnent que 12 % de plus qu'un seul, et consomment
  2 fois le budget CPU. La campagne entière a donc tourné à 1 thread.
- **`torch.compile` : inutilisable ici** (Inductor a besoin de `Python.h`, absent :
  `fatal error: Python.h: No such file or directory`). Le repli `backend="aot_eager"`
  donne **63 608** chars/s contre **66 442** en eager, soit **−4 %** : la compilation de
  graphe ne paie pas sur un GRU déjà fusionné en C++.
- **Taille du pas (séquence)** : 128 au lieu de 64 donne **43 895** chars/s contre
  **38 840** (+13 % de débit) mais **aucun gain de bpc** (2,5215 contre 2,5143 à 3 min).
  Le lot 64 fait **53 086** contre **38 840** (+37 % de débit), sans gain de bpc non plus.
- **Cache de données en mémoire** : le corpus entier (1 M d'octets) est chargé une fois
  en tenseur, zéro I/O pendant l'entraînement ; le temps de pas est dominé par le calcul
  du GRU. Il n'y a rien à gagner de plus côté données.

---

## 7. Le modèle est-il limité par les pas ou par les données ?

| run | pas | caractères vus | bpc (EMA) |
|---|---|---|---|
| SGD cosinus, 4 000 pas | 4 000 | 8,19 M | 2,5146 |
| SGD cosinus, 10 min | 22 620 | 46,3 M | **2,5044** |

5,6 fois plus de calcul pour **0,010 bpc**. Le modèle est **saturé** bien avant 10 minutes
sur ce corpus de 1 M de caractères (46 époques). Et 2,30 bpc n'est atteint par **aucun**
run, à aucun budget : le plafond de ce modèle de 103 k paramètres est autour de 2,49 bpc
sur cette validation.

Comparaison petit lot / gros lot à 10 minutes près (3 min, 1 graine) : lot 16 = 9 884 pas
et 10,1 M caractères → 2,5535 ; lot 128 = 2 174 pas et 17,8 M caractères → 2,5399. Ni
« plus de pas » ni « plus de données » ne tranche : les deux sont dans le bruit. Ce qui
limite, c'est la capacité et la diversité du corpus, pas l'ordonnancement.

---

## 8. Ce qui s'est révélé être du bruit (ou pire)

| idée | mesure | verdict |
|---|---|---|
| Échauffement du taux | 2,5833 contre 2,5447 (SGD, 1 min) / 2,5318 contre 2,5247 (3 min) | **inutile**, coûte au début |
| Cosinus sur budget court | AdamW : 2,6898 contre 2,6304 (constant) | **pire** si l'horizon est court |
| Taille de lot 16 → 128 | 2,5535 / 2,5143 / 2,5399 | **bruit** (écart < écart-type entre graines) |
| Clip de norme 1,0 | 2,6806 contre 2,6853 | **bruit** |
| bfloat16 | +2 % de débit, qualité identique | **bruit** (et 2,1× plus lent selon le moment : mesure instable) |
| 2 threads | +12 % | gain réel mais **marginal** pour 2× le CPU |
| `torch.compile` | −4 % (aot_eager), Inductor indisponible | **ne marche pas ici** |
| muP (taux caché ∝ 1/largeur) | 2,7489 contre 2,6209 (transfert direct) | **perd** sur ce banc |
| Muon | 2,6918 contre 2,6593 (SGD) | **égalité avec AdamW**, plus lent |
| Lion | 3,80 | **ne marche pas** |
| EMA avec Muon | −0,006 | **ne sert à rien** |
| Séquence 64 → 128 | débit +13 %, bpc égal | gain de débit seulement |

---

## 9. Recette (les réglages qui font apprendre plus vite, avec le gain chiffré)

1. **SGD + moment 0,9 (nesterov) à taux 1,0, cosinus, clip 1,0** au lieu d'AdamW 3e-3 :
   **−0,060 bpc brut, −0,169 bpc avec EMA** à 8,19 M caractères (3 graines). C'est le
   seul changement d'optimiseur qui paie.
2. **EMA des poids (0,998) pour l'évaluation** : **−0,132 bpc (−5,0 %)** avec SGD à
   8,19 M caractères, −0,013 seulement à 46 M. Coût : une copie de 103 k paramètres, non
   mesurable en temps.
3. **Ne pas toucher au lot, au clip, ni à l'échauffement** : aucun gain mesurable, et
   chaque réglage en plus est un risque. Lot 32 / séquence 64 / clip 1,0 restent la base.
4. **Rester en float32, 1 thread** : bfloat16 +2 %, 2 threads +12 % pour 2× le CPU,
   `torch.compile` −4 %. Le seul vrai levier de débit est de réduire le travail par pas,
   pas de changer de moteur.
5. **Arrêter tôt** : à 5 minutes (24,7 M caractères), SGD+EMA est à 2,4874 ; à 10 minutes
   il est à 2,5044. Le calcul au-delà de ~5 minutes ne rend rien sur ce corpus.

Recette complète mesurée : `sgd lr=1.0 momentum=0.9 nesterov clip=1.0 sched=cosine
batch=32 seq=64 emb=32 hid=128 float32 threads=1 EMA=0.998`. Elle atteint **2,50 bpc à
176 s** (EMA, graine 0) ; AdamW 3e-3 cosinus **n'atteint pas 2,50 en 10 minutes**
(2,6031). Le 2,30 bpc n'est atteint par aucune configuration en 10 minutes.

---

## 10. Coût de la campagne

48 runs enregistrés, **8 811 s de calcul d'entraînement (2 h 27)**, plus ~8 minutes
de sondes de débit (sysbench) : au total ~2 h 35 de CPU à 1 thread. Aucun run n'a dépassé 10 minutes.

## 11. Limites

- Une seule architecture (GRU 103 k paramètres, entrée octets) : les conclusions sur Lion,
  Muon et muP valent pour ce régime, pas pour un transformer de plusieurs millions de
  paramètres.
- Les comparaisons d'optimiseurs ont 3 graines à 8,19 M caractères ; les réglages
  « gratuits » (lot, clip, séquence, horaires) n'ont qu'**une graine** à 180 s — je les
  donne comme tendances, et les écarts observés sont sous le bruit de graine.
- La dérive de vitesse de la machine (±5×) interdit de comparer deux chars/s pris à des
  moments différents ; tous les chiffres de débit cités viennent d'une même session
  entrelacée, ou sont explicitement signalés.
- 2,30 bpc n'a jamais été atteint : la cible du protocole est hors de portée de ce modèle
  sur ce corpus, quel que soit l'optimiseur.

## 12. Reproduire

```bash
cd results/recherche/optimisation
python prep_corpus.py data          # corpus + sha256
python run_grid.py configs/f1.jsonl logs/totals.csv   # classement 3 graines
python run_grid.py configs/f2.jsonl logs/totals.csv   # 10 minutes
python sysbench2.py                 # fp32 / bf16 / threads, entrelacé
python analyze.py f1_               # tables bpc
python analyze2.py f1_ f2_          # temps pour atteindre une cible
```

Fichiers : `bench_lib.py` (modèle, optimiseurs, EMA, horaires), `run_grid.py` (worker),
`make_configs.py` / `configs/*.jsonl` (grilles), `sysbench.py`, `sysbench2.py`,
`prep_corpus.py`, `analyze.py`, `analyze2.py`. Résultats : `runs/<run>/step.csv`,
`eval.csv`, `summary.json`, plus `totals_all_runs.csv`.
