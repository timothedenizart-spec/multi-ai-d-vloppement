# R1 — Tokenisation et données

Campagne « apprendre vite avec beaucoup moins », projet pulse-essaim.
Sujet : quel découpage du texte et quelle sélection des données font baisser le plus vite
les bits par caractère (bpc) d'un très petit modèle de langue français, à budget de calcul
et de paramètres égaux (CPU, 2 cœurs, torch 2.15.0+cpu). Aucune nouvelle expérience n'a été
faite pour ce dépôt : tout est déjà mesuré et documenté.

Rapport complet (25 sections, commandes et sorties exactes) :
`rapports/tokenisation-donnees.md`.

## Ce qui a été fait

- **Corpus** : livres Project Gutenberg français, préfixes figés de 100 k à 30 M caractères,
  validation de 100 k caractères d'un livre tenu à part (jamais vu). 68 fichiers, liste et
  SHA-256 dans `mesures/corpus/manifest.csv`. Le corpus brut n'est pas déposé.
- **Harnais** : GRU 1 couche, embeddings liés à la sortie, ~131 840 paramètres pour la
  référence octets, budget 600 s CPU mesuré en `time.process_time()`. `--dim auto` résout
  la dimension cachée pour un budget de paramètres donné.
- **Tour 1** : référence octets, BPE 512/1 024/2 048/4 096, mots entiers, déduplication,
  curriculum, filtrage par perplexité ; 122 min CPU.
- **Tour 2** : contrôle à paramètres égaux (3 graines), montée de 3 M à 30 M, preuve que le
  gain BPE n'est pas dû aux paramètres.
- **Tour 3** : points manquants à 3 M (d=85) et 15,57 M (3 graines), balayage du vocabulaire
  à 10 M (512/1 024/2 048), confirmation de l'optimiseur SGD + Nesterov + EMA (3 graines),
  dans un budget total de 45 min machine.

## Chiffres obtenus (3 graines sauf mention contraire)

| comparaison | bpc | note |
|---|---|---|
| référence octets 1 M, paramètres égaux | 2,641 [2,637 ; 2,649] | |
| BPE 512 à 1 M, paramètres égaux | 2,593 ± 0,003 | |
| BPE 1 024 à 1 M, paramètres égaux | 2,586 ± 0,002 | à 230 144 params : 2,618 (pas un effet de taille) |
| 10 M : octets / BPE 512 / BPE 1 024 | 2,399 / 2,222 / 2,171 | |
| 3 M, d=85 (131 k params) | 2,404 ± 0,012 | d=128 : 2,348 ± 0,008 ; d=85 coûte +0,056 |
| 15,57 M | 2,070 ± 0,003 | |
| 30 M | 2,047 [2,044 ; 2,051] | le calcul devient limitant vers 15 M |
| vocabulaire à 10 M : 512 / 1 024 / 2 048 | 2,222 / 2,171 / 2,174 | 2 048 : 1 graine ; 4 096 et 8 192 non mesurés |
| SGD + momentum 0,9 + Nesterov lr 0,5 + EMA 0,998, 10 M, BPE 1 024 | 2,133 ± 0,004 | contre 2,171 pour AdamW (−0,038) |
| déduplication exacte / quasi | +0,01 d'erreur, aucun gain | abandonnées |
| filtrage par perplexité / curriculum phrases courtes | +0,12 / +0,67 bpc | abandonnés |

## Recette finale (10 min CPU)

1. Corpus : 10 à 15 M de caractères de français du domaine public, livres entiers, sans
   déduplication, sans filtrage, sans tri. Validation : 100 k caractères d'un livre à part.
2. Vocabulaire : BPE 1 024 sous-mots appris sur 3 à 10 M de caractères du corpus (optimum
   mesuré, 68 100 caractères/s).
3. Modèle : ~131 000 paramètres (d=85 avec 1 024 sous-mots, embeddings liés).
4. Optimiseur : SGD + momentum 0,9 + Nesterov, lr 0,5, EMA 0,998, 600 s CPU.

**bpc attendu : 2,133, incertitude ±0,004 entre graines et ±0,05 sur le réglage**
(lr de SGD non balayé, 0,5 choisi par défaut). Sans l'optimiseur, 2,171 ± 0,002.

## Ce qui reste à faire

- vocabulaire BPE 4 096 et 8 192 à 10 M ;
- balayage du lr SGD (0,1 / 0,5 / 1,0) ;
- SGD sur 3 M et 15,57 M ; combinaison 15,57 M + SGD + BPE 1 024 (attendue sous 2,070) ;
- point 3 M à d=110 pour situer la taille optimale exacte.

## Contenu du dossier

- `rapports/tokenisation-donnees.md` : rapport complet.
- `code/` : `tokexp.py` (harnais), `seeds.py` (moyennes par graine), `report.py`
  (tableau `mesures/table.md`), `fetch_corpus.py`, `dedup_stats.py`, `baselines.py`,
  `word_stats.py`, `job.sh`, `run_one.sh`, `batch*.txt`.
- `mesures/runs/` : un CSV et un JSON par run (courbes bpc à 1/3/10 min, réglages).
- `mesures/logs/` : journaux des runs et des lots.
- `mesures/dedup/` : statistiques de doublons, contrôles sans apprentissage, métrique mots.
- `mesures/corpus/manifest.csv`, `mesures/table.md`.
- `tok/` : tokenizers BPE appris (JSON), sans poids de modèle.

Reproduire les tableaux : `seeds.py` et `report.py` lisent `runs/` et `logs/` par
chemin relatif ; les lancer depuis un dossier qui contient ces deux répertoires
(`python3 seeds.py`, `python3 report.py`).
