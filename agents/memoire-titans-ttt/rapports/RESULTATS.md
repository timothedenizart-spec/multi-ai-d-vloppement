# Résultats — mémoire Titans + TTT sur un petit LM français

Toutes les valeurs viennent de commandes exécutées sur cette machine
(`logs_*.txt`, `results/*.csv`). Graine unique **1337**, CPU 4 cœurs,
PyTorch 2.15.0+cpu, Python 3.12. Rien n'est comparé à un chiffre du projet
P.U.L.S.E. que je ne peux pas recalculer ici.

Commandes :

```bash
.venv/bin/python -m bench.assoc       # ~5 min
.venv/bin/python -m bench.lang        # ~2,5 min
.venv/bin/python -m bench.retention   # ~2 min
.venv/bin/python -m bench.cost        # ~1 min
.venv/bin/python -m unittest discover -s tests   # 14 tests, 0,35 s
```

Tests unitaires : **14 / 14 passent** (mémoire mise à jour, porte d'oubli,
momentum, transport d'état, indépendance du batch, gradient, absence de fuite
du futur dans le TTT, formes, BPE, bits/caractère).

## a) Rappel associatif synthétique — `results/assoc.csv`

8 paires clé→valeur écrites une fois, puis `d` pas de bruit, puis 8 requêtes.
Chance = 2,08 %. 1200 pas d'entraînement, batch 32, flux de 1048 tokens au plus
(16 écriture + 1000 bruit + 16 requêtes + remplissage), état transporté sur
tout le flux.

| bras | params | d = 10 | d = 100 | d = 1000 | s entraînement |
|---|---|---|---|---|---|
| base (GRU seul) | 94 761 | 0,309 | 0,324 | 0,320 | 22 |
| titans, sans momentum | 111 146 | 1,000 | 0,998 | 0,910 | 62 |
| **titans, momentum** | 111 146 | **1,000** | **0,998** | **0,996** | 63 |
| titans, porte d'oubli apprise | 115 274 | 0,461 | 0,496 | 0,465 | 75 |
| TTT seul | 98 857 | 0,373 | 0,340 | 0,010 | 29 |
| les deux | 115 242 | 1,000 | 0,988 | 0,340 | 72 |

Écarts de `titans-momentum` contre `base` : **+67,4 points** à d = 100,
**+67,6 points** à d = 1000. Aucun bras ne perd plus de 5 points à d = 10.

Observations :

- le momentum paie : +8,6 points à d = 1000 par rapport à la variante sans momentum ;
- la porte d'oubli apprise est nettement en retard à ce budget (0,46–0,50) :
  elle apprend plus lentement, et son oubli s'applique uniformément ;
- le TTT seul n'aide pas au-delà de la fenêtre : 0,010 à d = 1000, c'est-à-dire
  à peine la chance, et donc une dégradation par rapport au socle ;
- **les deux ensemble se dégradent à d = 1000** (0,340 contre 0,996 pour Titans
  seul) : avec TTT, l'état caché change pendant la lecture et les clés de la
  mémoire Titans ne correspondent plus à ce qui a été écrit.

## b) Langue — `results/langue.csv`

BPE 300 fusions sur 1,18 M caractères de 5 livres français (Gutenberg),
contexte 128 tokens, batch 16, 600 pas, mêmes données et même ordre pour tous
les bras. bpc = bits par caractère sur validation (37 458 tokens) et test
(36 971 tokens). Rappel long = exactitude sur les tokens déjà vus, par distance
depuis l'occurrence précédente (validation, 4 784 positions).

| bras | params | bpc val | bpc test | rappel 1–16 | 17–49 | **50–120** |
|---|---|---|---|---|---|---|
| base | 147 450 | 2,2952 | 2,2507 | 0,6836 | 0,6691 | 0,6482 |
| **titans** | 163 835 | **2,2368** | **2,1985** | 0,6895 | 0,6789 | **0,6598** |
| TTT | 151 546 | 2,3333 | 2,2898 | 0,6777 | 0,6601 | 0,6427 |
| les deux | 167 931 | 2,2837 | 2,2407 | 0,6855 | 0,6704 | 0,6448 |

Écarts contre `base` : Titans **−0,058 bpc** (val) et −0,052 (test) ;
TTT **+0,038 bpc** ; les deux −0,012 bpc.
Rappel 50–120 : Titans +1,16 point, TTT −0,55, les deux −0,34.

## c) Rétention — `results/retention.csv`

Tâche A = langue française (250 pas), tâche B = rappel associatif (250 pas).
Mêmes hyperparamètres pour tous les bras.

| bras | bpc A avant | bpc A après B | **chute** | exactitude B |
|---|---|---|---|---|
| base | 2,6859 | 7,8479 | +5,1620 | 0,156 |
| titans | 2,5852 | 8,0274 | +5,4422 | 0,262 |
| TTT | 2,8325 | 6,7017 | **+3,8692** | 0,145 |
| les deux | 2,7057 | 7,1516 | +4,4459 | 0,258 |

L'oubli catastrophique est massif partout : la tâche B casse la tâche A.
Réserve honnête : le point de départ de A n'est pas identique (2,59 à 2,83 bpc),
donc la comparaison des chutes est indicative. La comparaison la moins biaisée
est `les deux` (2,7057 avant, proche de 2,6859) : −0,72 bpc de chute en moins
que le socle, et une meilleure exactitude sur B (0,258 contre 0,156).

## Coût — `results/cout.csv` (T = 128, B = 16, un processus par bras)

| bras | paramètres | ms/pas entraînement | ms/pas évaluation | pic RSS |
|---|---|---|---|---|
| base | 147 450 | 25,2 | 4,7 | 350 Mo |
| titans | 163 835 (+11,1 %) | 84,6 (**×3,4**) | 18,8 (**×4,0**) | 386 Mo |
| TTT | 151 546 (+2,8 %) | 42,4 (**×1,7**) | 8,8 (×1,9) | 356 Mo |
| les deux | 167 931 (+13,9 %) | 100,2 (**×4,0**) | 22,0 (×4,7) | 392 Mo |

La mémoire Titans est une boucle de 128 pas en Python : c'est elle qui coûte,
pas les paramètres. Un noyau compilé ou une version par blocs réduirait ce coût.

## Verdict selon les critères écrits dans `docs/PROTOCOLE.md`

| famille | critère | résultat |
|---|---|---|
| a) rappel associatif | Titans ≥ base +15 pts à d=100, ≥ +25 pts à d=1000 | **réussie** (+67,4 et +67,6) |
| b) langue | bpc ≤ base +0,02 **et** +3 pts de rappel 50–120 | **échec partiel** : bpc oui (−0,058), rappel non (+1,16) |
| c) rétention | un bras avec chute ≤ chute(base) − 0,02 | **réussie** (TTT 3,87 et les deux 4,45 contre 5,16) |

**Verdict global : PARTIEL.**

Raison exacte : la mémoire Titans réussit la famille (a) et améliore la perte de
langue de 0,058 bpc, mais le gain de rappel long sur texte naturel (+1,2 point)
reste sous le seuil de 3 points fixé d'avance ; la rétention s'améliore avec TTT
et avec la combinaison, mais le socle seul oublie massivement.

## Ce que je n'ai pas mesuré

- une seule graine (1337) : pas d'intervalle de confiance, pas de test de
  significativité. Les écarts de langue (−0,058 bpc) sont petits et pourraient
  varier d'une graine à l'autre ;
- pas de transformer ni d'attention : le socle est un GRU ;
- pas de consolidation de la mémoire dans les poids lents : `M` et `V` meurent
  à la fin de chaque séquence, il n'y a donc pas de mémoire à long terme entre
  les textes, seulement pendant un flux ;
- le rappel long sur texte naturel ne mesure que la répétition exacte d'un
  token, pas une récupération sémantique ;
- pas de méta-apprentissage du TTT (une seule boucle interne, pas d'« apprendre
  à apprendre ») ;
- pas de mesure sur GPU, ni d'échelle (modèle < 170 k paramètres) ;
- la rétention teste un couple de tâches seulement, et la tâche A est sous-
  entraînée (600 pas de langue suffisent à 2,24 bpc, pas à convergence).
