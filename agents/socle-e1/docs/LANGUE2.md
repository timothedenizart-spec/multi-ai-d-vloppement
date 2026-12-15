# Langue, pièce 2 — corpus ×10, tokenisation, calcul

Date : 13 décembre 2026. Machine : 2 cœurs CPU, PyTorch 2.15.0+cpu.
Tous les chiffres ci-dessous viennent d'une commande exécutée ; les fichiers
bruts sont dans `results/` et `data/corpus2/`.

## Résumé

| point | verdict | chiffre qui décide |
|---|---|---|
| 1. corpus ×10 | **réussi** | 14 725 694 caractères, 33 livres, 29 auteurs, 90/10 |
| 2. tokenisation | **partiel** | BPE exact 2,012 bpc ; mots 1,624 mais 11,42 % des caractères sont des `<unk>` |
| 3. entraînement plus long | **partiel** | 15 min au lieu de 3 h ; arrêt au temps ou early stopping ; reprise testée |
| 4. ablation | **réussi** | données −0,064 ; calcul −0,073 ; architecture +0,146 bit |
| 5. niveau atteint | **partiel** | A atteint par BPE (0,910 mot / 0,348 trigramme) ; B 1/30 |
| 6. projection | **échoué** | courbe sur 3 min, non convergée ; aucune projection B crédible |

Le résultat central est un piège de mesure : la tokenisation en mots donne le
meilleur **bpc brut**, mais elle cache 11,42 % des caractères de validation
derrière un seul jeton `<unk>`. Elle n'est donc pas comparable aux octets ou au
BPE pour le bpc, et ses échantillons contiennent beaucoup de `?`. La meilleure
tokenisation **exacte** est le BPE : 2,012 bpc, contre 2,299 pour les octets et
2,288 pour le 3-gramme de caractères.

## 1. Corpus ×10

Le corpus de la pièce 1 (`data/corpus`, 1 468 951 caractères) est conservé. Le
nouveau corpus est dans `data/corpus2` ; il ne le remplace pas.

| mesure | valeur |
|---|---:|
| caractères | **14 725 694** |
| mots | **2 683 049** |
| phrases | **145 719** |
| paragraphes | 56 688 |
| vocabulaire de mots | **57 840** |
| alphabet | 33 caractères |
| livres inclus | **33** |
| auteurs | **29** |
| entraînement | 13 251 160 caractères |
| validation | 1 474 533 caractères (10,01 %) |
| SHA-256 du corpus nettoyé | `5cf760ea28e24f8ca527684bd54dd4aa40fa9400e80cb4480b1b5e54a126251a` |

Auteurs : Molière, Racine, La Fontaine, Voltaire, Rousseau, Diderot, Stendhal,
Balzac, Hugo, Flaubert, Zola, Maupassant, Verne, Dumas, Sand, Gautier,
Baudelaire, Rimbaud, France, Loti, Daudet, Goncourt, Proust, Rolland, Gide,
Alain-Fournier, Colette, Ségur, Erckmann-Chatrian. Les textes vont du XVIIe au
XXe siècle. La liste complète (titre, auteur, URL Gutenberg, SHA-256 brut et
nettoyé, nombre de caractères) est dans `data/corpus2/meta.json` ; les empreintes
brutes sont aussi dans `data/corpus2/checksums.sha256` et un fichier
`raw/<clé>.sha256` par livre.

Nettoyage et découpage : mêmes fonctions que la pièce 1 (`clean_text`,
`split_text`), 90/10 **par livre**, au saut de paragraphe le plus proche. Aucun
livre n'est absent de la validation. Déduplication exacte sur le SHA-256 brut
**et** sur le SHA-256 nettoyé : 0 doublon détecté sur les 33 fichiers.

Commande :

```bash
python -m pulse.corpus --root data/corpus2 \
  --manifest data/corpus2/sources.csv --rebuild --stats
```

## 2. Tokenisation

Trois vues du même texte, à budget de paramètres égal :

| vue | vocabulaire | jetons/char | chars/jeton | d_model | têtes | sous-espaces | adaptateur | paramètres |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| octets | 256 (33 utilisés) | 1,000 | 1,000 | 68 | 4 | 4 | 128 | **125 040** |
| BPE | 4 000 | 0,281 | 3,555 | 10 | 2 | 2 | 1 866 | **125 104** |
| mots | 8 000 | 0,393 | 2,548 | 5 | 1 | 1 | 3 320 | **125 096** |

Les trois modèles sont le même P.U.L.S.E. (`n_ticks=1`, `n_steps=1`, sans tête
de copie, sans `ByteEncoder`), avec la sortie liée (`tie_output=True`) et un
adaptateur résiduel initialisé à zéro pour remplir le budget. L'écart au budget
de 125 100 est inférieur à 0,05 %.

Le BPE est appris sur `train.txt` seulement, 3 967 fusions, et se décode
exactement. Le tokenizer de mots garde les 7 992 mots les plus fréquents, un
jeton `<unk>` et un jeton par séparateur ; il se décode exactement pour les mots
connus, mais `<unk>` devient `?`. Sur la validation, `<unk>` représente
**3,55 % des jetons** et **11,42 % des caractères**.

## 3. Bits par caractère

Mesure sur 8 segments contigus de la validation (intervalle à 95 %), et sur la
validation complète. Le bpc est toujours normalisé par les caractères source.

| modèle | paramètres | 8 segments | validation complète | bits/jeton | exact ? |
|---|---:|---:|---:|---:|---|
| uniforme (octets) | — | — | **5,0444** | — | oui |
| 3-gramme de caractères | — | — | **2,2876** | — | oui |
| P.U.L.S.E. octets | 125 040 | 2,2986 ± 0,0284 | 2,2991 | 2,299 | oui |
| P.U.L.S.E. BPE | 125 104 | 2,0133 ± 0,0405 | **2,0122** | 7,171 | oui |
| P.U.L.S.E. mots | 125 096 | 1,6246 ± 0,0242 | 1,6242 | 4,138 | **non** (11,42 % de chars en `<unk>`) |
| GRU mots | 136 432 | — | 1,7704 | 4,509 | non (même `<unk>`) |

Le 3-gramme sur les 32 fenêtres de la pièce 1 donne 2,5872 ; la validation
complète donne 2,2876. Le bpc de la tokenisation en mots est **optimiste** : un
seul jeton `<unk>` couvre en moyenne plusieurs caractères, et le modèle n'a pas
à choisir lesquels. Il ne faut pas comparer 1,6242 à 2,0122 comme deux mesures
de la même chose. Les bits par jeton valent 2,299 (octets), 7,171 (BPE), 4,138
(mots) et 4,509 (GRU) ; ils dépendent du nombre de caractères par jeton et ne
remplacent pas le bpc.

**Qui gagne, et de combien.**

- **Bpc brut** : les mots gagnent de **0,389 bit** contre le BPE (1,6242 contre
  2,0122). L'intervalle des segments ne se recoupe pas.
- **Tokenisation exacte** : le BPE gagne de **0,285 bit** contre les octets
  (2,0122 contre 2,2991) et de **0,275 bit** contre le 3-gramme de caractères
  (2,0122 contre 2,2876). C'est le gain utilisable.
- Le GRU de mots fait 1,7704 : il bat le BPE de 0,242 bit, mais il utilise le
  même `<unk>` et n'est donc pas une référence exacte. Le P.U.L.S.E. de mots le
  bat de 0,146 bit.

## 4. Ablation : données, calcul, architecture

Toutes les cellules utilisent la tokenisation en mots, le même budget de
paramètres (125 096) et la **même validation** (`data/corpus2/tok_word.pt`).
Le petit corpus est la pièce 1 (`data/corpus`, 1,32 M caractères) ; le grand est
le nouveau (13,25 M). Les bpc sont mesurés sur la validation du grand corpus,
pas sur la validation du petit.

| cellule | données | temps | caractères vus | bpc (grande validation) |
|---|---|---|---:|---:|
| petit, court | P1 (1,32 M) | 3 min | 1,92 M | 1,8255 |
| grand, court | P2 (13,25 M) | 3 min | 1,70 M | 1,7611 |
| petit, long | P1 | 15 min | 8,83 M | 1,7520 |
| grand, long | P2 | 14 min | 8,35 M | **1,6242** |
| architecture GRU | P2 | 10 min | 15,24 M | 1,7704 |

Effets (négatif = meilleur) :

| effet | calcul | valeur |
|---|---|---:|
| données, à calcul court | 1,7611 − 1,8255 | **−0,0644** |
| calcul, sur petit corpus | 1,7520 − 1,8255 | **−0,0735** |
| données, à calcul long | 1,6242 − 1,7520 | **−0,1279** |
| calcul, sur grand corpus | 1,6242 − 1,7611 | **−0,1369** |
| architecture | GRU 1,7704 − PULSE 1,6242 | **+0,1462** |

Les trois leviers comptent. L'architecture (P.U.L.S.E. contre GRU) est le plus
grand écart ; les données et le calcul valent chacun 0,06 à 0,14 bit. Le petit
corpus entraîné longtemps (1,7520) reste proche du grand corpus (1,6242) : à ce
budget, **plus de données ne suffit pas si le nombre d'époques reste faible**.
Le grand corpus a vu 8,35 M caractères en 14 min ; le petit en a vu 8,83 M en
15 min, soit plusieurs passages sur 1,32 M. C'est le calcul/les époques qui
manquent, pas seulement les caractères.

## 5. Niveau atteint

Seuils de la pièce 1 : A = mots réels ≥ 0,80 **et** trigrammes du corpus ≥ 0,10 ;
B = 20 phrases correctes sur 30, jugées à la main.

| modèle | mots réels T=0,7 | trigrammes T=0,7 | A ? | B |
|---|---:|---:|---|---:|
| BPE | **0,910** | **0,348** | **atteint** | **1 / 30** |
| mots (strict, `?` compté faux) | 0,782 | 0,313 | non | 0 / 30 |
| mots (brut, `?` ignoré) | 1,000 | 0,313 | trompeur | 0 / 30 |

Le BPE atteint A sur les deux chiffres. À T=0,2, il monte à 1,000 / 0,888,
mais les échantillons bouclent (« et le monde, et il avait ete… ») : le proxy de
phrase ne suffit pas. Le test B est négatif : **1 phrase correcte sur 30** pour
le BPE (« il prit quelque chose de la main »), **0 sur 30** pour les mots. Les
30 phrases et le verdict par phrase sont dans
`results/echantillons2/bpe_niveau_b_30_verdict.txt` et
`word_niveau_b_30_verdict.txt`.

Les échantillons bruts (16 par température, dont les plus mauvais) sont dans
`results/echantillons2/bpe_t07.txt`, `bpe_t02.txt`, `word_t07.txt`,
`word_t02.txt`. Le BPE reste lisible par endroits mais invente des mots
(« uite », « engrot », « olieur ») ; les mots produisent beaucoup de `?`.

**Première faute** : nombre de caractères avant le premier mot hors dictionnaire
ou avant le premier `?` (marqueur d'inconnu du tokenizer de mots), selon
`first_fault(..., unknown_marker="?")` ; `aucune` si aucun. Le dictionnaire est
celui de la pièce 1 (43 995 mots), plus strict que le vocabulaire du corpus2
(57 840) ; les chiffres sont donc conservateurs. Un `0.0` dans un ancien fichier
signifiait « aucune faute », pas « faute au premier caractère » ; les en-têtes
ont été corrigés.

## 6. Projection

Quatre tailles, même tokenisation en mots, même budget de 3 min, sans
adaptateur :

| paramètres | bpc (validation complète) |
|---:|---:|
| 72 398 | 1,8242 |
| 137 288 | 1,7201 |
| 202 648 | 1,7155 |
| 268 556 | 1,6627 |

Ajustement `bpc = a · P^-alpha` : **alpha = 0,0659**, R² = **0,9359**. La pièce 1
donnait alpha = 0,0651 : l'exposant est stable.

Le chiffre apparent pour bpc = 1,5 est **1 325 077 paramètres**, 26,5 M jetons
(hypothèse non validée de 20 jetons par paramètre), **1,88 heure CPU** au débit
de 3 909 jetons/s. **Je ne le retiens pas.** Les quatre points sont des runs de 3 min, non convergés ; le
modèle de 125 k paramètres entraîné 14 min fait 1,6242, alors que le point de
125 k à 3 min fait 1,7611. La courbe mesure donc le début de l'entraînement,
pas le rendement à convergence. De plus, le bpc en mots est gonflé par
`<unk>`. Aucune projection crédible pour B n'est possible avec ces mesures ; le
chiffre de la pièce 1 (181 M paramètres, 30 ans) n'est ni confirmé ni infirmé.

## 7. Ce qui n'a pas marché

- **Le bpc en mots est biaisé par `<unk>`** : 11,42 % des caractères de
  validation sont derrière un jeton générique. Le chiffre 1,6242 est le meilleur
  du tableau, mais il ne mesure pas la même chose que les octets/BPE.
- **Les échantillons en mots sont pleins de `?`** : la validité brute 1,000 est
  un artefact ; en comptant `?` comme un mot faux, elle tombe à 0,782, sous le
  seuil A.
- **Le BPE invente des mots** et boucle à T=0,2 ; A est atteint, B ne l'est pas.
- **La courbe d'échelle est trop courte et trop tôt** : 4 tailles, 3 min, une
  graine. Elle ne permet pas de projeter B.
- **Le corpus ×10 ne bat pas le petit corpus long** à budget égal : 1,6242
  contre 1,7520 sur la grande validation. Le calcul/les époques manquent.
- **Le run de 15 min a été coupé par un redémarrage** de la machine à 10 min ;
  il a été repris depuis le point de contrôle. Les journaux `console.log` et
  `console_resume.log` le montrent.
- **Le GRU a 136 432 paramètres**, soit 9 % de plus que P.U.L.S.E., et il perd
  quand même 0,146 bit. Ce n'est pas un match parfait, mais l'écart est en
  faveur de P.U.L.S.E.

## 8. Verdict par point

1. **Corpus ×10 : réussi.** 14,7 M caractères, 33 livres, 29 auteurs, SHA-256
   par fichier, déduplication exacte, 90/10 par livre.
2. **Tokenisation : partiel.** Trois variantes à 125 k paramètres ; BPE exact
   gagne ; mots meilleur en bpc brut mais non exact à cause de `<unk>`.
3. **Entraînement plus long : partiel.** 15 min maximum au lieu de 3 h ; arrêt
   au temps ou early stopping, reprise, seconde graine (1,6360 contre 1,6242,
   écart 0,012). Le budget de 3 h n'a pas été utilisé.
4. **Ablation : réussi.** Données −0,064, calcul −0,073, architecture +0,146 ;
   les trois comptent.
5. **Niveau : partiel.** A atteint par BPE (0,910 / 0,348) ; B échoue (1/30).
6. **Projection : échoué.** Pas de projection crédible ; courbe non convergée
   et bpc en mots biaisé.

## 9. Reproduire

```bash
# corpus (fichiers déjà dans data/corpus2/raw)
python -m pulse.corpus --root data/corpus2 \
  --manifest data/corpus2/sources.csv --rebuild --stats

# tokenizers + tableaux d'ids
PYTHONPATH=. python experiments/e8_tokens.py

# une variante (exemple BPE, 15 min)
PYTHONPATH=. python experiments/e8_langue.py --stage train \
  --variant bpe --minutes 15 --seed 0 --run bpe_s0

# références
PYTHONPATH=. python experiments/e8_langue.py --stage refs

# ablation, échantillons, échelle
PYTHONPATH=. python experiments/e8_analyze.py --stage ablation
PYTHONPATH=. python experiments/e8_analyze.py --stage samples --run bpe_s0
PYTHONPATH=. python experiments/e8_analyze.py --stage scale --best-run word_s0
```

`max_seconds` borne une session ; un run interrompu reprend avec
`--resume`. Le journal par pas est `results/e8_runs/<run>/steps.csv`.

## 10. Fichiers

- `results/e8_langue.csv` : un résumé par run (paramètres, pas, temps, jetons,
  caractères, bpc d'évaluation (128 lots), bpc complet, bits par jeton, arrêt).
- `results/e8_ablations.csv` : les quatre cellules et les trois effets.
- `results/e8_echelle.csv` : les quatre tailles et leur bpc.
- `results/e8_projection.csv` : le chiffre apparent, à ne pas utiliser.
- `results/e8_refs.csv` : uniforme, 3-gramme, uniformes de jetons.
- `results/e8_segments.csv` : 8 segments par tokenisation.
- `results/e8_samples.csv` : métriques par échantillon BPE, dont `no_fault`.
- `results/echantillons2/` : échantillons bruts et verdicts B.
- `data/corpus2/meta.json`, `checksums.sha256` : sources et SHA-256.
- `tests/test_tokenizer.py` : 8 tests ajoutés (manifeste, déduplication, BPE,
  mots, lots, budget égal, arrêt au temps, première faute avec `?`).
