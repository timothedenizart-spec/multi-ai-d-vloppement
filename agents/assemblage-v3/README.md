# assemblage-v3

Suite directe de `assemblage-v2`. Objectif : corriger le plafond de routage (18 % de sélection)
et l'inertie des spécialistes par :
- une cible de tâche réelle (déciles de fréquence des jetons cibles, `assets/task_labels_v3.json`, plus `y%10`) ;
- une CE auxiliaire de poids 1,0 sur les logits de tâche du pont clé ET les logits de tâche agrégés du routeur ;
- un routage doux (attention softmax sur les 50 voisins au lieu du top-8 discret) ;
- un spécialiste allégé : 8 978 paramètres (gain compact 350×10) au lieu de 1 439 078, sans banque dense 2,9 Go ;
- des lr séparés : socle 1,5e-3, ponts 3e-3 ;
- deux ordres comparés : A = ponts seuls 800 pas puis conjoint 600 pas ; B = conjoint 600 pas puis ponts seuls 800 pas ;
- 5 graines, test élargi (`assets/test_large_v3.csv`, 275 phrases / 24 827 tokens, extrait de val.txt jamais entraîné),
  `val_full` suivi tous les 100 pas, et contrôle socle seul (600 pas, batches 3601..4200, lr 1,5e-3).

Lire `RAPPORT.md` pour les chiffres et le verdict. Mesures : `mesures/`.

## Pipeline

```bash
export PY=/chemin/vers/venv/bin/python   # torch, numpy, psutil
bash launch.sh
```

Prérequis corpus (non commités) :

```bash
git show origin/freebuff/socle-e1:agents/socle-e1/data/corpus2/train.txt > work/train.txt
git show origin/freebuff/socle-e1:agents/socle-e1/data/corpus2/val.txt > work/val.txt
```

`work/` (corpus, checkpoints, caches) est ignoré par git. Garde mémoire 5,80 Gio : `MemoryGuard`.
