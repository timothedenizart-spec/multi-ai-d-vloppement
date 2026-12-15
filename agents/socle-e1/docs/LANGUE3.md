# Langue, pièce 3 — BPE avec repli caractère, convergence

Date : 13 décembre 2026. Machine : 2 cœurs CPU, PyTorch 2.15.0+cpu.
Plan daté dans `results/e9_plan.txt`. Le premier run avait déjà démarré quand le
plan a été écrit ; les deux runs ont ensuite suivi ce plan. Tous les chiffres
viennent de commandes exécutées ; les CSV sont dans `results/e9_*`.

## Résumé

Le BPE avec repli caractère est exact, mais il **ne fait pas passer le niveau B**.
La graine 0 atteint **2,0407 bpc** après 60 minutes et 112,1 M caractères vus ;
la graine 1 **2,0491 bpc** (60,6 min). Les 30 échantillons de la
graine 0 donnent **1 phrase correcte sur 30** (seuil 20) ; la graine 1 donne
**0 / 30**. La courbe baisse encore après 10 minutes :
**aucune projection crédible**. Le protocole, le jeu de test et les deux graines
sont complets ; le résultat est **partiel**.

## 1. Protocole annoncé

- Tokenisation : **BPE 4 000**, appris sur `train.txt` seulement.
- Mot absent du vocabulaire d'entraînement : encodé **caractère par caractère**,
  jamais avec `<unk>`.
- Plafond : **60 minutes par graine**, en quatre sessions de 15 minutes avec
  sauvegarde et reprise (`--resume`). Deux graines, 0 et 1, même plafond. La
  graine 1 s'étant arrêtée à 53,5 min par patience, un complément de 7 min avec
  patience désactivée l'a menée au plafond effectif de 60,6 min.
- Patience : 7,5 minutes sans nouveau meilleur bpc dans une session.
- Jeu de test : 24 phrases courtes des livres de validation. Le jeu initial a
  été fixé avant la première évaluation (le premier run avait déjà démarré) ;
  deux fragments ont été retirés après audit, puis le jeu final a été réévalué
  (section 3). Il n'a jamais servi à l'entraînement ni à l'arrêt anticipé.
- Projection : seulement si la courbe est plate sur la dernière fenêtre et si la
  tokenisation n'a pas de biais d'inconnu ; sinon « aucune projection crédible ».

## 2. Tokenisation et mots inconnus

Le vocabulaire de mots vu à l'entraînement compte **55 739 mots**. Le BPE garde
ses 4 000 jetons ; le modèle et le budget ne changent pas (125 104 paramètres).

| mesure | BPE pur (E8) | BPE + repli caractère (E9) |
|---|---:|---:|
| jetons de validation | 414 822 | **430 669** |
| jetons / caractère | 0,281 | **0,292** |
| mots inconnus de validation | — | **2 625 / 268 091 (0,979 %)** |
| caractères dans ces mots | — | **22 092 (1,50 % des caractères)** |
| `<unk>` | 0 | **0** |

Le repli ajoute **15 847 jetons** sur la validation (+3,82 %). Il n'y a aucun
jeton inconnu : un mot hors vocabulaire est une suite de jetons de caractères,
donc le décodage reste exact. Le coût mesuré à budget de 15 minutes est
**+0,078 bit** : 2,0903 bpc pour le repli, contre 2,0122 pour le BPE pur de E8
(même budget de 15 minutes, validation complète). Le repli est donc plus cher,
mais il ne cache plus 11,42 % de caractères derrière un `<unk>`.

## 3. Jeu de test tenu à l'écart

`data/corpus2/test_phrases.csv` : **24 phrases**, 947 caractères évalués
(1 005 bruts), 148 trigrammes de mots ; SHA-256 `9100704ce0a4e213ef0e4d431935ecf5499203e4fa22bb698c39e9b71fdaf694`.
Elles viennent toutes de `val.txt` (livres de validation, découpage 90/10 par
livre) et aucune n'est une sous-chaîne de `train.txt`. L'empreinte est aussi
dans `data/corpus2/test_phrases.sha256`. Couverture de trigrammes
par le train : **90 / 148 = 0,6081**. Les noms propres et les tournures rares
expliquent la couverture partielle.

Le jeu initial, fixé avant la première évaluation, contenait deux fragments
(une phrase finissant par une virgule, un début « fit »). Après l'audit, ces
deux phrases ont été remplacées et le jeu final a été réévalué. Le jeu final
n'est donc pas strictement pré-enregistré ; il n'a jamais servi à
l'entraînement ni à l'arrêt anticipé.

| graine | bpc test | perplexité par caractère | perplexité par jeton | trigrammes couverts |
|---|---:|---:|---:|---:|
| 0 | **2,1184** | **4,342** | **154,18** | **0,6081** (90/148) |
| 1 | **2,1059** | **4,305** | **149,67** | 0,6081 |

La perplexité par caractère est `exp(NLL / caractères)` ; la perplexité par
jeton est `exp(NLL / jetons)`. Les deux sont plus élevées que sur la validation
(2,0407 bpc), ce qui est attendu sur 24 phrases isolées, dont certaines
contiennent des noms propres rares.

## 4. Courbe bpc / calcul

| graine | 1 min | 3 min | 10 min | fin (plafond) | bpc complet fin |
|---|---:|---:|---:|---:|---:|
| 0 | 2,3633 | 2,2138 | 2,1223 | **2,0512** | **2,0407** |
| 1 | 2,4125 | 2,2387 | 2,1386 | **2,0588** | **2,0491** |

Graine 0 : 31 468 544 jetons, 112 114 932 caractères vus, 30 731 pas, arrêt au
plafond de 60,1 minutes. Le gain des 10 dernières minutes est encore de
**0,071 bit** ; la courbe n'est pas plate.

Graine 1 : 27 657 216 jetons, 98 533 484 caractères vus, 27 009 pas, arrêt au
plafond à 60,6 minutes. Le gain des 10 dernières minutes est encore de
**0,080 bit**. Les deux runs sont donc **non convergés** au sens de la règle
annoncée, même s'ils sont proches d'un plateau lent. Les deux graines ont donc
reçu le même budget effectif : 60 minutes d'entraînement, 60,1 et 60,6 minutes
d'horloge en incluant l'évaluation complète de validation.

## 5. Niveau B, vérification à la main

Règle écrite avant lecture (`results/echantillons3/regle_b.txt`) : un échantillon
vaut 1 si, hors invite « il », il contient au moins une phrase ou un segment de
4 mots français ou plus, grammaticalement correct, sans mot inventé, sans
répétition immédiate d'un mot ou d'un trigramme, et avec un sens complet. Les
listes, fragments et boucles ne comptent pas. Seuil B : 20 / 30.

Graine 0 : **1 / 30**. Seul l'échantillon 01 contient un segment correct de
4 mots : « il prit quelque chose ». Les autres sont des suites de mots inventés
(« ager », « enestmets », « s'abandonments ») ou des fragments. Les proxys sont
plus flatteurs que la lecture : validité des mots **0,903**, trigrammes **0,372**,
proxy de phrase **0,533**. Le verdict par échantillon est dans
`results/echantillons3/bpe_oov_niveau_b_30_verdict.txt`.

Graine 1 : **0 / 30**, lue sur les échantillons finaux de 60,6 min, produits
avec la graine d'échantillonnage 101 (graine du run + 100). Aucun échantillon
ne passe la règle ; des fragments de 4 mots sont incomplets, et les mots
inventés dominent (« insjoulation », « impricchotes », « noblessentitude »).
La grille officielle B reste celle de la graine 0 (meilleur bpc de validation) ;
la graine 1 est la réplication.

## 6. Projection

**Aucune projection crédible.** La graine 0 passe de 2,1223 bpc à 10 minutes à
2,0512 à 60 minutes ; la graine 1 passe de 2,1386 à 2,0588 à 60,6 minutes. Le
bpc baisse encore de 0,071 et 0,080 bit : les deux courbes ne sont pas
convergées. La tokenisation n'a pas de biais d'inconnu (aucun `<unk>`), mais la
première condition manque. `results/e9_projection.csv` porte
`status=aucune projection credible` et les deux raisons mesurées. Aucun chiffre
de paramètres ou d'heures pour B n'est donc avancé.

## 7. Verdict

**Partiel.** Le protocole demandé est complet : BPE 4 000, repli caractère
explicite (0 `<unk>`), deux graines au même budget effectif (60,1 et 60,6 min),
jeu de test tenu à
l'écart, courbe à 1/3/10/fin, 30 échantillons jugés à la main. Le niveau B n'est
pas atteint : **1 / 30** pour la graine 0, **0 / 30** pour la graine 1. Le budget
de 60 minutes ne suffit pas, et la courbe n'est pas convergée : il n'y a pas de
projection crédible. Le résultat est donc **partiel**, pas réussi.

## 8. Reproduire

```bash
# 1. jeu de test final (24 phrases de validation, empreinte SHA-256)
PYTHONPATH=. python experiments/e9_testset.py

# 2. tokenizer BPE + repli caractère et tableaux d'ids
PYTHONPATH=. python experiments/e9_langue.py --stage data

# 3. une session de 15 minutes (répéter avec --resume, 4 fois par graine)
PYTHONPATH=. python experiments/e9_langue.py --stage train \
  --seed 0 --minutes 15 --resume --run bpe_oov_s0
# graine 1 : après l'arrêt anticipé, finir au plafond avec
PYTHONPATH=. python experiments/e9_langue.py --stage train \
  --seed 1 --minutes 7 --resume --patience 0.999 --run bpe_oov_s1

# 4. test tenu à l'écart, échantillons, courbe, projection
PYTHONPATH=. python experiments/e9_analyze.py --stage test --run bpe_oov_s0
PYTHONPATH=. python experiments/e9_analyze.py --stage samples --run bpe_oov_s0
PYTHONPATH=. python experiments/e9_analyze.py --stage curve
PYTHONPATH=. python experiments/e9_analyze.py --stage projection
```

## 9. Fichiers

- `data/corpus2/bpe_oov.json`, `tok_bpe_oov.pt` : BPE + vocabulaire connu.
- `data/corpus2/test_phrases.csv`, `test_phrases.sha256` : 24 phrases tenues à
  l'écart et leur empreinte ; le jeu final a remplacé deux fragments après audit.
- `results/e9_runs.csv`, `e9_oov.csv` : sessions (temps cumulé, bpc, arrêt) et
  statistiques de mots inconnus.
- `results/e9_plan.txt` : plafond, patience et règle de projection annoncés.
- `experiments/e9_train_loop.sh`, `results/e9_train.log` : boucle de sessions et
  journal d'exécution.
- `results/e9_courbe.csv` : bpc à 1 / 3 / 10 min et à la fin, deux graines.
- `results/e9_test.csv` (graine 0), `e9_test_bpe_oov_s0.csv`,
  `e9_test_bpe_oov_s1.csv`, `e9_test_summary.csv` : perplexité et trigrammes.
- `results/e9_samples.csv` (graine 0), `e9_samples_bpe_oov_s0.csv`,
  `e9_samples_bpe_oov_s1.csv`, `results/echantillons3/` : 30 échantillons B.
- `results/e9_projection.csv` : statut de la projection.
- `experiments/e9_langue.py`, `e9_testset.py`, `e9_analyze.py`,
  `tests/test_e9.py`.
