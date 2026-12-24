# invention-architecture — trois concepts d'apprentissage/réorganisation sur le socle v7

Dossier de la branche `freebuff/invention-architecture`, créée depuis
`freebuff/confirmation-v7` (`a621754`, réglage v7 par défaut `ls005`).

## Contenu

| fichier | rôle |
|---|---|
| `CONCEPT_BOURGEON.md` | réallocation de capacité : élagage des neurones cachés de faible utilité + repousse alignée au gradient (testé) |
| `CONCEPT_ANTI.md` | auto-correction contrastive sur la propre erreur top-1 du modèle (testé) |
| `CONCEPT_CONSOLIDE.md` | trace éphémère gradient/dernier pas consolidée en méta-plasticité par neurone (testé) |
| `RAPPORT.md` | protocole, chiffres mesurés, écarts appariés, verdict honnête |
| `src/` | harnais reproductible (mêmes graines, mêmes lots, mêmes pas, même lr, 1 thread) |
| `mesures/` | JSON produits par `src/train_arch.py` et `src/aggregate.py` |
| `assets/`, `bench/`, `vendor/` | tokenizer, bancs Wikipédia indépendants (SHA-256 vérifiés), socle PULSE vendorisé |

## Protocole apparié

- Socle `base_s{seed}.pt` (605 538 p, 2800 pas) **gelé**.
- Pont dense v7 : 48→384→48 GELU + porte 48, 37 440 p, 642 978 p totales.
- 400 pas, lots 2801..3200, batch 8, séquence 128, lr pont 3e-3, AdamW wd 0,01,
  clip 1,0, lissage des étiquettes 0,05 (défaut v7), évaluation non lissée.
- Bancs indépendants `bench/wiki_ext.csv` (232 phrases, 10 800 jetons, critère) et
  `bench/wiki_large.csv` (116 phrases, 4 611 jetons) ; zéro recouvrement avec le corpus
  d'entraînement (vérifié dans `freebuff/verification-sprint`), SHA-256 revérifiés au
  démarrage de chaque run.
- 3 graines (0, 1, 2). Δ = bras − contrôle, SE appariée, t, p bilatéral Student df = 2.

## Repro

```bash
cd agents/invention-architecture
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python src/test_arch.py
for arm in ctrl bourgeon anti consolide; do
  for s in 0 1 2; do
    python src/train_arch.py --arm $arm --seed $s
  done
done
for arm in bourgeon anti consolide; do
  python src/aggregate.py --arm $arm --seeds 0,1,2
done
```

Les checkpoints de base et le corpus tokenisé sont lus hors dépôt dans
`sprint-ponts/agents/sprint-ponts/work` (ou `--work-root` / `PULSE_WORK_ROOT`).
Aucun poids, aucun `__pycache__`, aucun fichier de travail n'est versionné ici.
