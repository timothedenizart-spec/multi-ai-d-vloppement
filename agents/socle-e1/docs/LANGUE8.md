# Pièce 8 — le démarrage, les données, et un B plat

Question : pourquoi un modèle à 2,17 bpc ne sort aucune phrase correcte ? Trois tests : fermer le protocole 16/24, comparer un préfixe réel au démarrage à froid, puis réentraîner sur des phrases courtes et simples.

## 1. Protocole 16 contre 24, enfin propre

Quatre runs **solo**, un par un, BPE 4 000 + AdamW, 15 minutes, poids courants, même grille B de 30, même règle et même graine d'échantillons.

| taille | graine | paramètres | pas | bpc validation | bpc test | B |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 0 | 198 082 | 6 205 | **2,022047** | 2,201016 | **1/30** |
| 16 | 1 | 198 082 | 6 018 | **2,025265** | 2,196794 | **0/30** |
| 24 | 0 | 297 066 | 7 347 | **1,949530** | 2,160200 | **1/30** |
| 24 | 1 | 297 066 | 6 826 | **1,955379** | 2,176492 | **0/30** |

Moyennes : taille 16 **2,023656** validation, **2,198905** test, **0,5/30** B. Taille 24 **1,952455** validation, **2,168346** test, **0,5/30** B.

Le protocole est identique : même tokenizer, même optimiseur, même durée, même lecture B, quatre runs solo. La taille 24 gagne **0,071201 bit** et **ne gagne aucun point B**.

### Le chiffre clé

**0,0 point de B par 0,1 bit gagné.** Les deux tailles ont exactement le même B moyen, 0,5/30, et les mêmes comptes par graine, 1/30 puis 0/30. La pente est nulle, cette fois sans défaut de protocole.

Cela veut dire que **le score B ne dépend pas du bpc dans cette plage**. Ce n'est pas un échec : c'est un résultat. Augmenter la taille de 16 à 24 améliore la prédiction du caractère suivant, pas la qualité des phrases.

## 2. Démarrage à froid contre préfixe réel

Checkpoint : **E13 `current_120`**, BPE 1 024, `d_model=10`, 125 104 paramètres, 2,170150 bpc, B = 0/30 au démarrage à froid. C'est le modèle long de la pièce 7 ; la question porte sur ce modèle à 2,17 bpc.

Ce n'est **pas** le bpc minimal : `d_model=24` graine 0 vaut 1,949530 avec B = 1/30. Le choix est le checkpoint long qui motive la question, pas le « meilleur » au sens du bpc. Le décodage sur `d_model=24` n'a pas été fait.

- 30 préfixes de **4 mots** tirés du vrai corpus, continuations de 120 caractères.
- 30 départs à froid avec l'invite `il `.
- Glouton et échantillonnage T = 0,7 avec top-k 40.
- Même graine d'échantillonnage (100 + index) dans les quatre modes.
- **B est compté sur la continuation seule**, jamais sur le préfixe donné.

| démarrage | mode | B | observation |
|---|---|---:|---|
| préfixe réel | glouton | **0/30** | boucle « et de la papier » ; aucun segment correct |
| préfixe réel | T=0,7, top-k 40 | **0/30** | mots inventés, accords faux, fragments |
| à froid | glouton | **0/30** | boucle « xx, et de la papier » ; `xx` inventé |
| à froid | T=0,7, top-k 40 | **0/30** | fragments et inventions |

**Le préfixe ne débloque rien.** Les quatre scores sont nuls. Le problème n'est donc **pas le début de séquence** : même avec quatre mots réels, le modèle ne continue pas en français correct. L'hypothèse du démarrage est **rejetée**.

Les 120 continuations sont dans `results/e14_decode/` et `results/e14_decode_samples.csv`.

## 3. Données filtrées, un seul run

Filtre écrit avant le run (`results/e14_filter_rule.txt`) : phrases de **5 à 12 mots**, **90 caractères au plus**, aucun chiffre, virgule, guillemet, deux-points ou point-virgule, tous les mots dans le dictionnaire, aucun mot de plus de 12 lettres, aucune répétition immédiate.

- 129 735 phrases candidates ; **9 402 retenues** (7,2 %).
- **378 322 caractères**, **125 430 tokens BPE 1 024**.
- Départ : E13 `current_120`, `d_model=10`, 125 104 paramètres, 2,170150 bpc, B = 0/30.
- Réentraînement : SGD, lr 0,1, 15 minutes, un seul run.
- Validation et test **inchangés** ; B sur la même grille de 30 et la même graine.

| étape | bpc validation | bpc test | B |
|---|---:|---:|---:|
| départ, E13 current_120 | 2,170150 | 2,394883 | 0/30 |
| après 15 min filtrées | **2,460082** | **2,427238** | **1/30** |

Le bpc **monte** de 2,170150 à 2,460082 : il n'est pas comparable, il est pire de 0,290 bit. Le B passe de 0/30 à 1/30, avec un seul segment correct (« je ne savais point »). Ce n'est pas un progrès : le modèle a perdu en prédiction et gagne un point B isolé.

La réponse est donc : **un texte plus simple et plus court ne fait pas bouger B**. Le filtre a gardé 9 402 phrases sur 129 735, et le run de 15 minutes a dégradé la validation.

**Limite de causalité** : ce run change à la fois les données et la reprise d'optimisation (SGD, lr 0,1, sans schedule). Le bpc n'est pas comparable, donc il ne sépare pas l'effet des données de l'effet du nouveau pas d'apprentissage. On peut dire que ce sous-corpus n'aide pas ; on ne peut pas dire que la donnée seule est innocente.

## 4. Limites

- Le décodage n'a pas été refait sur `d_model=24`, le checkpoint au bpc le plus bas.
- Le run de données n'a qu'une graine et un lr frais ; le bpc change de 0,29 bit.
- Les comptes B sont une lecture humaine ; un deuxième lecteur n'a pas relu les 120 continuations ni les 30 échantillons de données.
- Le run 60 minutes sur la meilleure taille n'a pas été fait ; il n'était pas dans cette pièce.

## 5. Contrôles

- **195 tests** au total après E14 (190 avant + 5 E14).
- SHA du test gelé : `1153f2ff98ed8f64e2b2c0ebefd2359f1995375073cc822156272049315b5c30`.
- Aucun fichier E9 modifié ; `docs/recherche/` non touché.
- Tous les runs d'entraînement ont tourné **un par un**.
- 30 échantillons par condition ; lecture B humaine avec la règle écrite.

## 6. Verdict

**Partiel.**

- **Protocole 16/24 : réussi.** Quatre runs solo, même protocole, B identique 0,5/30 ; pente **0,0 point par 0,1 bit**.
- **Démarrage : réussi.** Les quatre modes donnent 0/30 ; l'hypothèse du préfixe est rejetée.
- **Données : partiel.** Le run filtré a bien été fait, mais le bpc n'est pas comparable (2,46 contre 2,17) et B reste à 1/30. Le run mélange données et reprise d'optimisation.

Le résultat principal est un **B plat** : ni la taille, ni le préfixe, ni le sous-corpus simple ne produisent des phrases correctes. Le problème n'est ni le début de séquence ni la capacité dans cette plage.

## 7. Recommandation

**Reprendre le test de données avec un lr faible et un schedule qui garde le bpc près de 2,17**, puis tester le décodage sur `d_model=24` graine 0. Si B reste nul, tester l'objectif d'entraînement (perte au niveau de la phrase ou des mots), pas la taille.

## 8. Fichiers

- `experiments/e14_decode.py` : quatre modes de décodage sans entraînement.
- `experiments/e14_data.py` : filtre et réentraînement de 15 minutes.
- `results/e14_capacity.csv` : les quatre runs 16/24.
- `results/e14_decode_b.csv` et `results/e14_decode_samples.csv` : lecture et annexe.
- `results/e14_filter_rule.txt`, `results/e14_filter_stats.json` : critère écrit avant le run.
- `results/e14_runs/data_filtered_s0/` : run de données.
- `results/e14_test_filtered_s0.csv` : détail du test.
