# P.U.L.S.E. — mémoire Titans + Test-Time Training (prototype autonome)

Prototype en Python + PyTorch CPU qui teste deux idées sur un petit modèle de langue
français : une **mémoire neuronale apprise pendant l'inférence** (type Titans) et une
couche **Test-Time Training** (TTT). Quatre bras au même budget de pas : `base`,
`titans`, `ttt`, `both`.

Tout tourne sur CPU, sans GPU, sans dépendance autre que `torch` et `numpy`.

## Installation

```bash
python3 -m venv .venv
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install numpy
```

## Données

```bash
.venv/bin/python -m scripts.get_corpus   # 5 livres FR du domaine public (Gutenberg)
.venv/bin/python -m pulse.data           # BPE 300 fusions + tenseurs train/val/test
```

Le corpus est mis en cache dans `data/` ; aucun réseau n'est nécessaire ensuite.

## Tests

```bash
.venv/bin/python -m unittest discover -s tests -v
```

14 tests : mise à jour de la mémoire, décroissance de la porte d'oubli, transport
d'état égal au flux continu, indépendance du batch, gradient, absence de fuite du
futur dans le TTT, formes de tenseurs, BPE, métrique bits/caractère.

## Benchmarks

```bash
.venv/bin/python -m bench.assoc       # famille a : rappel associatif 10/100/1000 pas
.venv/bin/python -m bench.lang        # famille b : bpc val/test + rappel long
.venv/bin/python -m bench.retention   # famille c : deux tâches, oubli catastrophique
.venv/bin/python -m bench.cost        # coût : ms/pas, RSS, paramètres
.venv/bin/python -m bench.seeds          # 2 bras x 3 graines
.venv/bin/python -m bench.remedies       # rejeu 10 %, EWC, Titans + rejeu
.venv/bin/python -m bench.interference   # correction Titans + TTT (1 essai)
.venv/bin/python -m bench.quota          # quota de rejeu par tâche, 3 graines
```

Les résultats vont dans `results/*.csv`. Chaque script fixe la graine 1337.

## Structure

| fichier | rôle |
|---|---|
| `pulse/titans.py` | mémoire M (gradient associatif, momentum, porte d'oubli) |
| `pulse/ttt.py` | poids rapides appris en ligne, causal (pas de fuite du futur) |
| `pulse/model.py` | GRU + options, comptage de paramètres |
| `pulse/bpe.py` | BPE pur Python |
| `pulse/data.py` | corpus → tokens + table caractères/token |
| `pulse/assoc_data.py` | générateur d'épisodes clé→valeur |
| `docs/PROTOCOLE.md` | critères écrits **avant** les runs + addendum |
| `docs/TITANS.md` | description mathématique de la mémoire et du TTT |
| `pulse/remedies.py` | tampon de rejeu + Fisher/EWC |
| `docs/RESULTATS.md` | mesures, verdict, limites, recommandations (pièce 1) |
| `docs/PIECE2.md` | 3 graines, rétention (rejeu/EWC), interférence Titans+TTT |
| `docs/PIECE3.md` | rejeu sur 3 graines, balayage du taux, suite de 3 tâches |
| `docs/PIECE4.md` | quota de rejeu par tâche, fiche finale |
| `pulse/task_c.py` | tâche C : comptage mod 10 |

## Coût mesuré (sans GPU)

| bras | paramètres (LM, vocab 378) | ms/pas | pic RSS |
|---|---|---|---|
| base | 147 450 | 25,1 | 349 Mo |
| titans | 163 835 | 74,4 | 385 Mo |
| ttt | 151 546 | 29,4 | 385 Mo |
| both | 167 931 | 77,7 | 391 Mo |

(T=128, B=16, 4 cœurs CPU ; voir `results/cout.csv`.)
