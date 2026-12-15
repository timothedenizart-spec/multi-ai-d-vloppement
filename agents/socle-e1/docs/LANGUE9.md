# Pièce 9 — autopsie du pipeline

## Correction en tête

Les scores B de la pièce 8 ont été générés avec une invite qui finissait par un espace. Le tokenizer transforme cet espace final en token `26` autonome. Ce token n'apparaît jamais avant un mot dans l'entraînement ; le modèle quitte sa distribution.

La preuve est directe, sur E13 `current_120` :

- après `« je ne sais »` (sans espace final), le top-1 est `« pas »` ;
- après `« je ne sais »` + token `26` autonome, le top-1 est `« ord »`, puis `« x »`, `« k »`, `« el »`.

**Les chiffres B corrigés :**

| run | ancien B | B corrigé |
|---|---:|---:|
| d16 graine 0 | 1/30 | **1/30** |
| d16 graine 1 | 0/30 | **0/30** |
| d24 graine 0 | 1/30 | **1/30** |
| d24 graine 1 | 0/30 | **1/30** |
| E13 `current_120` | 0/30 | **0/30** |
| données filtrées | 1/30 | **0/30** |

Conséquence : la moyenne capacité 16/24 n'est plus 0,5 contre 0,5, mais **0,5/30 contre 1,0/30**. Le changement vient d'**un seul échantillon** (d24 graine 1). La pente n'est donc pas exactement nulle ; elle vaut environ **+0,7 point B sur 30 par 0,1 bit** (0,5 point pour 0,0712 bit), mais elle n'est pas une pente mesurée : c'est un point qui bouge sur 30. Le « 0,0 » de la pièce 8 était un artefact du prompt. Les quatre scores de décodage restent **0/30** après correction.

Le bug est réel. Il ne crée pas toute la contradiction : même corrigé, B reste à 0–1/30.

## 1. Précision du prochain jeton

Mesure sur le texte de validation réel, avec les poids rechargés et le même tokenizer que l'entraînement.

| checkpoint | bpc attendu | bpc refait | top-1 | top-5 |
|---|---:|---:|---:|---:|
| d24 graine 0 | 1,949530 | **1,949530** | **19,41 %** | **38,18 %** |
| E13 `current_120` | 2,170150 | **2,170150** | **19,96 %** | **39,46 %** |

Le bpc est exact : aucun bug de calcul. Le hasard serait 0,025 % (BPE 4 000) ou 0,098 % (BPE 1 024) ; **20 % de top-1 est loin du hasard**. Mais 20 % reste loin du seuil de 35–40 % : le modèle connaît le jeton fréquent, pas la suite exacte. Une suite de 4 jetons exacts a une probabilité de l'ordre de 0,2⁴ = 0,16 %, soit environ 0,05 préfixe sur 30.

## 2. Audit du pipeline

- **Aller-retour** : 100 phrases de validation, 9 306 caractères, **100/100 exactes** et **9 306/9 306 caractères exacts**, pour les deux tokenizers. Le test automatique `tests/test_e15.py::test_e15_tokenizer_roundtrip` refait 20 phrases par tokenizer et **passe** ; le script en fait 100.
- **Même tokenizer** : E13 charge `e10_bpe1024_oov.json` et `e10_tok.pt` ; d24 charge `bpe_oov.json` et `tok_bpe_oov.pt`. C'est le couple utilisé pour l'entraînement et pour le bpc refait.
- **Poids** : `load_state_dict(strict=True)` puis bpc refait ; les deux valeurs sont identiques aux valeurs stockées, à `0,000000` près.
- **Contexte** : la génération forcée garde une séquence croissante. Les longueurs observées sont `5,6,7,8`, `10,11,12,13` ; aucune fenêtre n'est remise à zéro.
- **Bug trouvé** : l'invite finale avec espace. `tok.encode("il ")` donne `[57, 26]` ; `tok.encode("il")` donne `[57]`. Le token `26` est un espace autonome que le corpus n'utilise pas avant un mot.
- **Correctif** : `sample_token_texts` retire les espaces finaux avant l'encodage ; les scripts de décodage passent `"il"` et des préfixes sans espace final.

## 3. Génération forcée

30 préfixes réels de 4 mots, argmax à chaque pas, contexte complet, 4 jetons proposés par préfixe.

| checkpoint | jetons proposés dans le dictionnaire | préfixes avec 4 jetons exacts | jetons exacts |
|---|---:|---:|---:|
| d24 graine 0 | **90/120 = 75,0 %** | **0/30** | **4/120 = 3,3 %** |
| E13 `current_120` | **89/120 = 74,2 %** | **0/30** | **3/120 = 2,5 %** |

Le modèle propose souvent des mots français, mais rarement le bon mot au bon endroit. C'est cohérent avec un top-1 de 20 % : la génération n'est pas cassée par le décodeur, elle est incertaine au niveau du jeton. Le décodeur ne transforme pas un modèle correct en gloubi-boulga ; il transforme un modèle à 20 % en suites qui dérivent vite.

Les cibles sont construites sur `préfixe + « » + continuation` et le script vérifie que les identifiants du préfixe sont bien un préfixe exact. C'est le test qui manquait dans la première version ; il est maintenant dans `tests/test_e15.py` et l'ancien 5/120–7/120 est remplacé par **4/120 et 3/120**.

## 4. Données : non refait

Le test de données à lr faible sur deux graines n'a **pas** été lancé. Le budget de 120 minutes a été utilisé par l'autopsie et les mesures corrigées. Je ne le bâcle pas : il reste la prochaine pièce.

## 5. Verdict

**Partiel.**

- **Précision et bpc : réussi.** Le bpc est exact, top-1 19–20 %, top-5 38–39 %.
- **Pipeline : réussi avec un bug trouvé et corrigé.** L'aller-retour, les poids et le contexte sont bons ; l'invite avec espace final était fautive.
- **Génération forcée : réussi comme mesure.** 0/30 suites exactes, 75 % de mots français, 2,5–3,3 % de jetons exacts.
- **Données : non mesuré.**

Le bug du prompt invalide les comptes B exacts de la pièce 8, pas la conclusion « B reste très bas ». Après correction, la capacité donne 0,5/30 contre 1,0/30 : un demi-point, pas un décollage.

## 6. Ce que ça change pour la grille B

La grille B demande 20/30 segments corrects. Avec un top-1 de 20 %, une suite exacte de 4 jetons a une probabilité d'environ 0,16 % par essai, soit 0,05 préfixe sur 30. **La grille est trop stricte pour mesurer un modèle à ce niveau.** Elle ne distingue pas « 0 phrase » de « 1 phrase » de façon fiable.

Il faut garder B, mais l'accompagner de deux mesures continues : top-1/top-5 et la part de 4 jetons exacts. Le 3-gramme à 2,2 bpc peut sortir 2/30 ; ce n'est pas une preuve que le modèle neuronal est cassé, c'est un autre régime de sortie.

## 7. Recommandation

**Refaire le test de données à lr faible sur deux graines, avec l'invite corrigée, puis remplacer le seuil B 20/30 par un score continu** (top-1, top-5, 4 jetons exacts) pour la prochaine comparaison.

## 8. Fichiers

- `experiments/e15_autopsy.py` : top-1/top-5, bpc refait, aller-retour, génération forcée.
- `experiments/e15_b_corrected.py` : 30 échantillons B corrigés par checkpoint.
- `results/e15_metrics.csv` : précision, bpc et comptages.
- `results/e15_forced_prefixes.csv` : les 60 préfixes, contexte et prédictions.
- `results/e15_roundtrip.json` : 100/100 et 9 306/9 306.
- `results/e15_b_scores.csv` : ancien B et B corrigé.
- `results/e15_b_corrected/` : les six annexes de 30 échantillons.
