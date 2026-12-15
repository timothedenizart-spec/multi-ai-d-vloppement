# pulse-essaim — système assemblé et mesuré

Ce dossier est le système unique demandé : un seul code, une seule config
(`config.json`), un seul script de lancement (`launch.sh`), un seul banc
(`src/bench.py`), et 3 graines (0, 1, 2). Tous les chiffres du tableau sont
produits par des commandes réellement exécutées (voir `outputs/results.json`).

## Ce qui est dans le système

1. **Socle de langue** (`src/model.py`, `src/train_base.py`)
   - BPE 1024 appris sur 90 % du train, `dim=48`, `seq_len=128`, 12 couches,
     4 têtes, FFN 336, **605 538 paramètres** (dont 2 scalaires appris).
   - Normalisation avant lecture : `LayerNorm` finale avant `lm_head`.
   - Corpus public reproductible : Tiny Shakespeare (1 115 394 caractères),
     splits 90/5/5 en tokens.
   - Le dossier de départ était vide : le corpus et l'architecture ont été
     reconstruits à partir de la spécification fournie.

2. **Réseau de neurones** (`src/swarm.py`)
   - Active : 350 couches × 4096 = **1 433 600 neurones**, chacun avec un état
     dense de 512 `float32` : **2 936 012 800 octets (2,936 Go)**, réellement
     alloué et touché.
   - Capacité compacte : 727 couches × 4096 + 1 000 000 spécialistes =
     **3 977 792 enregistrements de 99 octets** (393,8 Mo), avec 8 liens creux
     par neurone (`target`, `src`, `dst`, `weight`, `gate`), un prototype 16-D
     et une clé de reconnaissance. Le dense à 4096 liens par neurone est interdit
     et n'est pas utilisé.
   - Chaque neurone porte une étiquette de tâche (chiffre 0..9).

3. **Couche de sélection / routeur** (`src/swarm.py`, `src/pulse_lm.py`)
   - Projection fixe 48 → 16, code LSH 8 bits, table des **50 voisins** autour
     du signal, compteurs `(n, s)` par neurone.
   - Probabilité d'envoi : `p = (s + 1) / (n + 2) + 1e-4 * proximité` ; le
     neurone choisi reçoit le signal. Calibration des compteurs sur de vrais
     états cachés du train, avec récompense = bonne étiquette de tâche.
   - Référence : proximité 25 % = tirage parmi les 12 voisins les plus proches
     des 50 (sans compteurs).
   - Branchement sérieux : le résidu du spécialiste est injecté dans les **états
     cachés** après les couches 2, 5, 8 et 11, puis traverse les couches
     suivantes du Transformer. Ce n'est pas une correction de logits. Le résidu
     est mêlé par une petite matrice apprise 48×48 par couche d'injection ;
     9 220 paramètres entraînables au total (4 portes + 4×48×48), socle gelé.

4. **Clé de reconnaissance** (`src/keys.py`)
   - Format : `base = symbole + chiffre de tâche`, puis `§révision§session§`.
     Exemple mesuré : `A7§1§8§` pour l'index 7.
   - Vérification sur 1 433 600 neurones **et** sur 3 977 792 : 0 collision,
     0 mauvais format sur les 1 000 premiers.

## Ce qui est rejeté (preuves de la mission, non ré-exécutées ici)

Fichiers et corpus des agents précédents absents : ces rejets sont repris de la
spécification fournie, ils ne sont pas recomptés dans le tableau.
- Fenêtre 256 (2,76× le temps) et 512 (aucun pas).
- Découplage (+51 % de paramètres).
- Liquid (0/3 graines).
- JEPA (rang effondré).
- Titans + rejeu seul.
- Croissance sur base saine (−10 pts).
- Dense à 4096 liens par neurone (16,4 Go) : interdit, non utilisé.

## Points critiques intégrés

- La clé seule ne prédit rien : elle sert uniquement d'identifiant de neurone,
  jamais de prédicteur.
- Le routage spécialiste peut perdre sur le texte : la couche est branchée dans
  les états cachés et son effet est mesuré contre le socle sans couche. Le
  tableau des résultats donne le delta réel, sans maquillage.

## Ce qui reste ouvert

- Seuil d'entrée, croissance sur groupes équilibrés (test 0,8008) et LSTM
  réparé : spécification absente de ce message, donc non intégrés.
- Le pool de 1 000 000 de spécialistes compacts est alloué et comptabilisé,
  mais le routage texte utilise les 350 couches actives.
- L'exactitude de sélection mesurée ici (étiquette de tâche de la cible) donne
  un taux bien plus bas que le 87,02 % annoncé par les agents précédents ; la
  métrique exacte de ce chiffre n'était pas fournie.

## Reproduction

```bash
./launch.sh
```

Le script vérifie les clés, entraîne les 3 graines du socle, entraîne la couche
sur chaque socle gelé, puis exécute le banc unique. Les sorties sont dans
`outputs/` et les journaux dans `logs/`.

## Résultats mesurés

## Résultats mesurés (3 graines)

| Graine | Variante | Paramètres | val bpc | test bpc | top-1 test | exactitude sélection test | pic RSS (Go) | temps/passage test (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | base | 605538 | 2.1409 | 2.4501 | 0.2570 | — | 0.53 | 0.2955 |
| 0 | pulse | 614758 | 2.1345 | 2.4465 | 0.2594 | 0.1672 | 3.94 | 0.4720 |
| 1 | base | 605538 | 2.1531 | 2.4535 | 0.2547 | — | 0.53 | 0.3034 |
| 1 | pulse | 614758 | 2.1474 | 2.4504 | 0.2555 | 0.1645 | 3.92 | 0.4092 |
| 2 | base | 605538 | 2.1507 | 2.4481 | 0.2559 | — | 0.53 | 0.3284 |
| 2 | pulse | 614758 | 2.1437 | 2.4444 | 0.2568 | 0.1764 | 3.95 | 0.3431 |
| moy±std | base | — | 2.1482 ± 0.0065 | 2.4506 ± 0.0027 | 0.2559 ± 0.0012 | — | 0.5341 ± 0.0002 | 0.3091 ± 0.0171 |
| moy±std | pulse | — | 2.1419 ± 0.0067 | 2.4471 ± 0.0030 | 0.2572 ± 0.0020 | 0.1694 ± 0.0062 | 3.9379 ± 0.0138 | 0.4081 ± 0.0644 |

### Écart pulse − base (bpc test)

- test bpc: -0.0035 ± 0.0003 (valeurs par graine: [-0.0036, -0.0031, -0.0037])
- val bpc: -0.0063 ± 0.0007 (valeurs par graine: [-0.0064, -0.0056, -0.0069])

### Routeur : compteurs (n, s) vs proximité 25 %

| Split | Compteurs | Proximité 25 % | Oracle 50 | Temps routeur |
|---|---:|---:|---:|---:|
| val | 0.1684 ± 0.0074 | 0.0998 ± 0.0021 | — | — |
| test | 0.1694 ± 0.0062 | 0.1003 ± 0.0024 | 0.9943 ± 0.0016 | 1.9984 ± 0.4109 µs/signal |

### Mémoire et clés

- Banque dense : 2.9360 ± 0.0000 Go (déclarée 2,936 Go)
- Enregistrements compacts : 375.5583 ± 0.0000 Mio (3 977 792 × 99 octets)
- Routeur (compteurs + buffers) : 9.3594 ± 0.0000 Mio
- Pic RSS pulse : 3.9379 ± 0.0138 Go (3.6674 ± 0.0129 GiB)
- Pic RSS base : 0.5341 ± 0.0002 Go
- Clés (key_check_active) : 1433600 neurones, 0 collision(s), 1433600 clés uniques
- Clés (key_check_capacity) : 3977792 neurones, 0 collision(s), 3977792 clés uniques

## Verdict honnête : partiel

- **Ce qui marche** : le système s'exécute de bout en bout ; les clés ont 0 collision sur 1 433 600 et 3 977 792 neurones ; le réseau compact de 99 octets/neurone et la banque dense de 2,936 Go sont réellement alloués ; le pic RSS mesuré est 3,94 Go (sous le plafond de 6,2 Go et sous 7,75 GiB) ; le routeur à compteurs (n, s) fait mieux que la proximité 25 % (16,94 % contre 10,03 % sur le test) ; la couche branchée dans les états cachés améliore la bpc sur les 3/3 graines (delta test −0,0035 bpc, delta val −0,0063 bpc).
- **Ce qui reste insuffisant** : le gain de la couche est très petit (0,14 % de la bpc test, top-1 +0,13 point) pour +3,40 Go de mémoire et +32 % de temps par passage ; l'exactitude de sélection reste à 16,94 %, loin des 87,02 % annoncés par les agents précédents (la métrique de ce chiffre n'était pas fournie) ; le socle mesuré ici (2,148 val / 2,451 test) ne reproduit pas la référence fournie (1,972 / 2,194), faute des fichiers, du corpus et de l'architecture exacte des agents précédents ; la normalisation avant lecture n'a pas pu être testée comme ablation séparée (la LayerNorm pré-lecture est dans le socle) ; seuil d'entrée, croissance équilibrée et LSTM réparé ne sont pas intégrés faute de spécification.

