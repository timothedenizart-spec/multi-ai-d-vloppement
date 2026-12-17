# assemblage-v2

Assemblage P.U.L.S.E. v2 : socle `socle-e1` réel + couches de liaison apprises dans l'état caché,
réentraînement d'abord ponts seuls (socle figé) puis toutes couches ensemble (3 graines),
ablations une par une et contrôle socle seul.

Lire `RAPPORT.md` pour les chiffres, le verdict et le diagnostic causal.
Mesures : `mesures/`.

## Pipeline

```bash
export PY=/chemin/vers/venv/bin/python   # torch, numpy, psutil
bash launch.sh
```

Ou étape par étape (depuis ce dossier) :

```bash
PY=/chemin/vers/venv/bin/python
$PY src/make_tokenized.py                 # work/e10_tok.pt depuis le corpus socle-e1
$PY src/swarm_v2.py                        # work/swarm_static_v2.npz
for s in 0 1 2; do $PY src/base_train.py --seed $s --steps 2800 --threads 1; done
$PY src/train_v2.py --seeds 0,1,2 --frozen-steps 400 --joint-steps 600 --threads 1
$PY src/ablate.py --seeds 0,1,2 --threads 1
$PY src/control_base.py --seeds 0,1,2 --steps 600 --lr 1.5e-3
$PY src/aggregate.py
```

Prérequis : corpus `socle-e1` dans `work/train.txt` et `work/val.txt` (non commités) :

```bash
git show origin/freebuff/socle-e1:agents/socle-e1/data/corpus2/train.txt > work/train.txt
git show origin/freebuff/socle-e1:agents/socle-e1/data/corpus2/val.txt > work/val.txt
```

`work/` (corpus, checkpoints, caches) est ignoré par git. Garde mémoire 5,80 Gio : `MemoryGuard`.
La banque dense des spécialistes (2,9 Go) est chargée une fois puis partagée par `fork` entre les graines.
