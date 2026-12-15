# Pièce 14 — données longues contre capacité

Question : séparer la donnée de la capacité, après la pièce 13. Réponse courte : **aucun des deux leviers ne suffit à 2 800 pas.** La donnée longue donne **+1,0 point** de top-1 à la position 1 ; le d64 donne **+2,0 points**. Le seuil écrit était **+5 points**. Le teacher forcing reste **0/200** partout.

## 1. Ce qui a été entraîné

### Corpus long reconstruit

Le corpus court existant (`e14_filtered_train.txt`) ne contient que 9 402 phrases de 5–12 mots. Je l’ai donc reconstruit depuis le **train** de corpus2 :

- phrases complètes de **10 à 60 mots** ;
- ponctuation conservée, aucune troncature de mot ;
- doublons exacts retirés : **15** ;
- **78 072 phrases**, **10 185 066 caractères**, **3 572 358 tokens BPE 1024** ;
- validation et test inchangés.

Fichiers : `data/corpus2/e20_long_train.txt` et `data/corpus2/e20_long_tok.pt`. Le détail est dans `results/e20_corpus.json`. Quelques en-têtes Gutenberg passent le filtre (3 lignes sur 78 072) ; leur effet est négligeable.

Limite de réservoir : ce corpus long a **10,18M caractères** et **3 572 358 tokens BPE**, contre **13,25M** et **4 603 786 tokens** pour le corpus actuel, soit **-22,4 % de tokens**. À 2 800 pas, A voit **80,3 %** de son réservoir, le contrôle **62,3 %**. Le +1,0 point ne sépare donc pas proprement « phrases longues » de « moins de tokens et plus d’époques ». Les fenêtres d’entraînement font 128 tokens : le fichier ne coupe aucun mot, mais une fenêtre peut encore couper une phrase longue.

### Bras

Même recette que la référence : d48 ou d64, BPE 1024, AdamW lr 3e-3, weight decay 0,01, batch 8, seq 128, clip 1,0, **2 800 pas**, une graine par processus, un seul run lourd à la fois.

| run | bras | graine | d | paramètres | données | temps | caractères vus | bpc validation |
|---|---|---:|---:|---:|---|---:|---:|---:|
| pièce 13 s0 | contrôle | 0 | 48 | 605 538 | corpus actuel | 497,5 s | 8 252 209 | 1,972247 |
| pièce 13 s1 | contrôle | 1 | 48 | 605 538 | corpus actuel | 431,5 s | 8 254 453 | 1,973550 |
| A s0 | donnée longue | 0 | 48 | 605 538 | 78 072 phrases | 340,2 s | 8 172 823 | 2,062463 |
| A s1 | donnée longue | 1 | 48 | 605 538 | 78 072 phrases | 369,5 s | 8 175 503 | 2,066510 |
| B s0 | capacité | 0 | 64 | 820 786 | corpus actuel | 646,3 s | 8 252 209 | **1,929615** |

La capacité ajoute **+215 248 paramètres**. Le bras donnée est plus rapide par pas mais sa bpc de validation est **plus mauvaise** que le contrôle (+0,09 bit) ; le d64 est meilleur en bpc (-0,043 bit). Aucun des deux n’a été mesuré sur le top-1 global, par consigne.

## 2. Autopsie par position

Même jeu que la pièce 13 : **200 segments de validation filtrés**, préfixe 4 mots, cible 4 tokens BPE, vrai préfixe. Moyennes des graines quand il y en a deux.

### Top-1

| bras | position 1 | position 2 | position 3 | position 4 |
|---|---:|---:|---:|---:|
| contrôle pièce 13 | 2,50 % | 14,75 % | 22,00 % | 13,25 % |
| A, donnée longue | **3,50 %** | 14,75 % | 22,00 % | **16,00 %** |
| B, d64 | **4,50 %** | 13,00 % | 24,50 % | 14,00 % |

### Top-5

| bras | position 1 | position 2 | position 3 | position 4 |
|---|---:|---:|---:|---:|
| contrôle | 14,00 % | 33,00 % | 42,00 % | 28,50 % |
| A | 14,25 % | 34,00 % | 41,00 % | 33,25 % |
| B | 14,00 % | 34,00 % | 42,50 % | 29,00 % |

### Top-50, entropie et rang

| bras | top-50 p1–p4 | entropie p1–p4 (bits) | rang moyen p1–p4 |
|---|---|---|---|
| contrôle | 61,25 / 68,25 / 72,25 / 68,50 % | 6,13 / 5,49 / 5,09 / 5,22 | 95,2 / 78,6 / 68,0 / 83,7 |
| A | 60,00 / 67,50 / 73,75 / 69,75 % | 6,18 / 5,52 / 5,08 / 5,27 | 94,6 / 80,5 / 67,7 / 77,5 |
| B | 61,00 / 70,00 / 73,00 / 73,00 % | 6,00 / 5,32 / 4,88 / 5,10 | 83,0 / 77,3 / 56,4 / 72,1 |

Le d64 est plus net (entropie plus basse, rang meilleur, top-50 meilleur), mais son top-1 ne monte que de 2 points à la position 1 et baisse à la position 2. Le bras donnée ne change presque rien.

## 3. Teacher forcing et suites exactes

| run | teacher 4/4 | libre 4/4 | libre 0/30 | exact attendu /30 | exact attendu /200 |
|---|---:|---:|---:|---:|---:|
| contrôle s0 | 0/200 | 0/200 | 0/30 | 0,00256 | 0,0171 |
| contrôle s1 | 0/200 | 0/200 | 0/30 | 0,00381 | 0,0254 |
| A s0 | 0/200 | 0/200 | 0/30 | 0,00692 | 0,0461 |
| A s1 | 0/200 | 0/200 | 0/30 | 0,00417 | 0,0278 |
| B s0 | 0/200 | 0/200 | 0/30 | 0,00602 | 0,0401 |

Les corrélations phi restent faibles, entre **-0,088 et +0,198**. La borne exacte de Wilson pour 0/200 est **0,0188**, soit **0,565 succès attendus sur 30** : le 0/30 est normal pour ces précisions. Il n’y a toujours **aucune suite de 4 tokens exacte**, même avec les vrais tokens précédents.

## 4. Référence 4-grammes

Ordre 4, même jeu de 200 segments :

| référence | top-1 p1–p4 | top-5 p1–p4 | top-50 p1–p4 |
|---|---|---|---|
| corpus actuel | 4,5 / 17,0 / 27,0 / 25,0 % | 16,0 / 31,5 / 45,5 / 35,5 % | 31,5 / 43,5 / 57,0 / 52,0 % |
| corpus long | 4,5 / 17,0 / 26,5 / 24,0 % | 17,5 / 30,5 / 44,0 / 34,0 % | 31,5 / 44,5 / 56,5 / 50,5 % |

Le corpus long **n’améliore pas** la référence 4-grammes. Le modèle A reste sous cette référence à chaque position : 3,5 contre 4,5 ; 14,75 contre 17,0 ; 22,0 contre 26,5 ; 16,0 contre 24,0. Le modèle B est égal ou sous la référence. La donnée longue n’a donc pas rendu le prochain token de contenu plus prévisible localement.

## 5. Décision écrite

Critère : **+5 points absolus** de top-1 position 1 contre le contrôle.

| contraste | contrôle | bras | delta | seuil | passe ? |
|---|---:|---:|---:|---:|---|
| donnée longue | 2,50 % | 3,50 % | **+1,00 point** | +5 | non |
| capacité d64 | 2,50 % | 4,50 % | **+2,00 points** | +5 | non |

Les deux bras montent dans le même sens, aucun ne franchit le seuil. Le d64 fait un peu mieux que la donnée, mais avec **une seule graine** et sans suite exacte. Le verdict prévu est donc : **aucun des deux ne suffit à ce budget**.

## 6. Verdict

**Partiel, avec échec des deux leviers au seuil.** L’expérience est complète et la décision est nette : ni la donnée longue seule, ni la capacité d64 seule ne donnent +5 points au premier token de contenu. Le teacher forcing reste à zéro, donc le problème n’est pas le décodage ; il n’est pas non plus résolu par l’un des deux leviers isolés. Le mot « partiel » décrit l’expérience, pas un succès des leviers : les deux hypothèses échouent au seuil.

Le signal le plus net est le **bpc** : le d64 l’améliore (1,930 contre 1,972), le corpus long le dégrade (2,062–2,067). Mais cette amélioration de bpc ne se traduit pas en suites exactes.

## 7. Non mesuré

- Aucun top-1 global : la consigne était de ne pas conclure dessus, et il n’a pas été calculé.
- Une seule graine pour le d64.
- Aucun B manuel ; uniquement les suites exactes, le teacher forcing et les métriques top-k.
- Aucun seq_len supérieur à 128 ; le corpus long est vu par fenêtres de 128 tokens, donc les phrases longues sont encore coupées pendant l’entraînement.
- Aucun modèle d96 ; le d64 seulement.
- Aucun mélange données longues + d64.
- Le corpus long est plus petit en caractères et en tokens que le corpus actuel (10,18M / 3,57M contre 13,25M / 4,60M), même si les caractères vus à pas égal sont proches. Le bras donnée voit donc plus d’époques.
- Aucun fichier `e20_protocol.txt` séparé : les critères sont ceux de la demande écrite avant les runs ; le fichier de décision a été produit après.
- Les fenêtres de 128 tokens peuvent couper une phrase longue pendant l’entraînement, même si le fichier de corpus ne coupe pas les mots.

## 8. Prochaine pièce proposée

**D’abord refaire le bras donnée avec un réservoir de tokens comparable au contrôle et des lots qui ne coupent pas les phrases, puis seulement tester l’interaction d64 × corpus long.** Le +1,0 point actuel est confondu par -22,4 % de tokens et par les fenêtres de 128 tokens. Si le contrôle corrigé ne donne toujours pas +5, passer au **contexte** (seq_len 256) ou à l’**objectif**. Le teacher forcing à 0/200 dit que le verrou est la suite de tokens, pas la recherche.

## 9. Fichiers

- `experiments/e20_data.py` : reconstruction du corpus long, tokens et comptes.
- `experiments/e20_train.py` : d48 long et d64 actuel, 2 800 pas.
- `experiments/e20_autopsy.py` : autopsie E19 sur les contrôles et les bras.
- `experiments/e20_summarize.py` : bras et décision +5 recalculés depuis les CSV.
- `results/e20_corpus.json` : 10 185 066 caractères, 78 072 phrases, 3 572 358 tokens ; contrôle 4 603 786 tokens.
- `results/e20_arms.csv` : cinq runs, paramètres, bpc, top-1 p1, teacher.
- `results/e20_positions.csv` : 20 lignes, top-1/5/50, entropie, rang.
- `results/e20_joint.csv` : teacher forcing, libre, attendu, phi, Wilson.
- `results/e20_ngram_current.csv`, `results/e20_ngram_long.csv` : références 4-grammes.
- `results/e20_decision.csv` : deltas et seuil.
- `results/e20_runs/` : trois checkpoints et leurs journaux.
- `results/e20_autopsy.log` : sortie complète.
- `tests/test_e20.py` : filtre, phrases entières, doublons.
