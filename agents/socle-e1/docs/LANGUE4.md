# Langue, pièce 4 — BPE 1 024, SGD et courbe complète

Date : 14 décembre 2026. Machine : 2 cœurs CPU, PyTorch 2.15.0+cpu.
Tous les chiffres viennent de commandes exécutées ; les fichiers sont dans
`results/e10_*`. La pièce 4 ne modifie aucun fichier E9.

## Résumé

La recette demandée a été appliquée et la courbe **15 / 30 / 60 / 120 min** a
été mesurée sur **deux graines**. Le meilleur bpc de validation est obtenu à
60 min : **3,6192** (graine 0) et **3,6052** (graine 1). À 120 min, il remonte à
**3,6480** et **3,6332**. Le score B reste **0 / 30** aux huit points mesurés
(2 graines × 4 paliers). E9 faisait **2,0407 bpc** avec le même modèle.
**Aucune projection crédible** n'est possible : B est plat à zéro et le bpc ne
baisse plus. Aucun run de 6 h n'est lancé. Le protocole est complet ; le
résultat est un **échec mesuré de la recette**, pas une courbe inachevée.

## 1. Jeu de test gelé

`data/corpus2/e10_test_phrases.csv` : **40 phrases**, 1 712 caractères bruts
(1 620 caractères notés, le premier caractère de chaque phrase est le contexte),
242 trigrammes de mots, **59 / 242 = 0,2438** couverts par le train.
L'empreinte SHA-256 est
`1153f2ff98ed8f64e2b2c0ebefd2359f1995375073cc822156272049315b5c30`, dans
`data/corpus2/e10_test_phrases.sha256`. `tests/test_e10.py` échoue si le fichier
change ; `experiments/e10_testset.py` refuse aussi de réécrire un jeu dont le
SHA ne correspond plus.

Les 40 phrases ont été écrites pour E10. Aucune n'est une sous-chaîne de
`train.txt` et aucune ne partage un 5-gramme de mots avec le train : la
vérification est faite par le script, pas à l'œil. Le jeu a été gelé avant tout
entraînement E10 (fichier 23:58, premier run 00:51).

Limite : plusieurs phrases utilisent une espace là où le français écrirait une
apostrophe (« l ecole », « l air »). C'est l'alphabet du corpus ; le jeu est
gelé et n'a pas été corrigé, même pour cette faute.

## 2. Recette appliquée

- **Tokenisation** : BPE **1 024** unités, obtenu en gardant les 1 024 premiers
  jetons du BPE E9 (mêmes merges, arrêt plus tôt). Le repli caractère est
  conservé.
- **Corpus** : `data/corpus2`, **13 251 160** caractères d'entraînement et
  **1 474 533** de validation, **33 livres entiers**. Total : 14 725 693
  caractères, dans la fourchette 10–15 M. Limite : c'est le même corpus que E9 ;
  aucun livre nouveau n'était disponible hors ligne, donc le corpus n'a pas
  été agrandi.
- **Modèle** : **125 104 paramètres**, exactement la taille de E9
  (`d_model=10`, `adapter_hidden=4842`, vocabulaire 1 024, sortie liée).
- **Optimiseur** : SGD lr **1,0**, momentum **0,9**, nesterov, clip **1,0**,
  cosinus de 1,0 à **0,1** sur 120 min.
- **Évaluation** : moyenne glissante des poids **EMA 0,999**.
- **Repli caractère** : validation **2 625 / 268 091 mots (0,979 %)**,
  **22 092 caractères**, **0 `<unk>`**.

Le tokenizer 1 024 donne 4 603 786 jetons d'entraînement et 527 089 de
validation (0,347 et 0,357 jeton/caractère). Le jeu de test contient 3 mots
inconnus et 23 caractères en repli.

## 3. Courbe 15 / 30 / 60 / 120 min

Deux graines, quatre paliers, une reprise de checkpoint par palier. Les
paliers sont mesurés après **15, 30, 60 et 120 minutes cumulées** ; chaque
palier ajoute une session (15 min pour 30, 30 min pour 60, 60 min pour 120).
Le palier 120 a été repris une fois après un redémarrage de la machine, au pas
35 500, sans perte de données. Les 120 minutes sont complètes.

| graine | minutes | pas | caractères vus | bpc validation | bpc test | PPL caractère test | B |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 15 | 7 398 | 21 806 265 | 3,625851 | 3,465653 | 11,0475 | 0 / 30 |
| 0 | 30 | 14 170 | 41 765 002 | 3,618775 | 3,461376 | 11,0148 | 0 / 30 |
| 0 | 60 | 25 754 | 75 900 712 | **3,619231** | **3,462143** | **11,0207** | 0 / 30 |
| 0 | 120 | 64 660 | 190 560 030 | 3,647976 | 3,483405 | 11,1843 | 0 / 30 |
| 1 | 15 | 7 440 | 21 935 287 | 3,608546 | 3,413952 | 10,6586 | 0 / 30 |
| 1 | 30 | 14 093 | 41 534 195 | 3,604152 | 3,405027 | 10,5929 | 0 / 30 |
| 1 | 60 | 25 705 | 75 771 604 | **3,605166** | **3,399017** | **10,5489** | 0 / 30 |
| 1 | 120 | 64 717 | 190 766 962 | 3,633220 | 3,414458 | 10,6624 | 0 / 30 |

La couverture de trigrammes du test est 0,2438 pour les huit points ; elle ne
dépend pas du modèle. Le détail des métriques, dont la PPL caractère, est dans
`e10_runs.csv`.

Lecture :

- le gain de validation entre 15 et 60 min est faible : **0,0067 bit** pour la
  graine 0, **0,0034** pour la graine 1 ;
- à 120 min, les deux graines **perdent** : +0,0287 et +0,0281 bit contre
  60 min ;
- le test suit : meilleur à 60 min (3,4621 / 3,3990), puis 3,4834 / 3,4145 à
  120 min ;
- le bpc reste à **3,60–3,65**, contre **2,0407** pour E9. L'écart est d'environ
  **+1,56 bit**, pas un petit écart de bruit.

## 4. Niveau B

Règle écrite dans `results/e10_samples/regle_b.txt` : 4 mots français
grammaticalement corrects, sans mot inventé, sans répétition immédiate, sens
complet ; seuil 20 / 30.

Les 30 échantillons de chaque graine et de chaque palier ont été lus à la main,
soit **240 échantillons**. Les huit grilles donnent **0 / 30**. Les textes sont
des suites de fragments et de mots inventés (« souv », « arrirame »,
« enflenceste », « petuleence ») ; aucun segment de 4 mots ne passe la règle.
Les proxys sont plus flatteurs que la lecture : la validité moyenne des mots
est 0,48–0,51, le taux de trigrammes 0,00–0,06, et le proxy de phrase est nul
partout. Le détail est dans `results/e10_b_scores.csv`.

## 5. Projection

**Aucune projection crédible.** Le score B est **0 / 30 aux deux graines et aux
quatre paliers**. La pente B est exactement zéro ; il n'y a pas de point positif
à extrapoler. Le bpc de validation est plat puis remonte après 60 min. Il n'y a
donc ni « heures pour B = 20 » ni intervalle d'incertitude à publier : un
intervalle autour d'une pente nulle serait fictif.

Le problème n'est pas la durée. Il est dans la recette ou dans la taille du
modèle. `results/e10_projection.csv` et `results/e10_projection.json` portent
`status=aucune projection credible`, avec les pentes et les derniers points.
Aucun run de 6 h n'est justifié.

## 6. Verdict par point

1. **Jeu de test gelé et scellé** : **réussi**. 40 phrases, SHA, test de
   non-modification, contrôle de 5-grammes, zéro modification après gel.
2. **Recette appliquée** : **réussi pour l'application**, **échoue pour le
   résultat**. BPE 1 024, SGD/nesterov/clip, cosinus et EMA 0,999 sont dans le
   code et les checkpoints ; le bpc est bien pire que E9.
3. **Courbe 15/30/60/120, deux graines** : **réussie pour l'exécution**,
   **échouée pour le résultat**. Les huit points sont mesurés, avec test et B ;
   aucun palier n'atteint B, et la courbe se dégrade après 60 min.
4. **Projection sous 6 h** : **échouée**. Aucune projection crédible ; pas de
   run long.
5. **Suite de tests** : **réussie**. Les 177 tests existants passent ; avec les
   2 tests E10, la suite compte **179 tests verts**.

**Verdict global : échec mesuré de la recette E10.** Le protocole demandé est
complet ; le résultat négatif est stable sur deux graines et quatre durées.

## 7. Recommandation

Ne pas lancer 2 h de plus avec cette recette. La prochaine étape doit être une
ablation courte et contrôlée, pas une durée plus longue :

- E9 (BPE 4 000 + AdamW) contre E10 (BPE 1 024 + SGD) à 15 min, même modèle ;
- si le BPE 1 024 est gardé, augmenter la capacité ou changer l'architecture
  avant de toucher au budget ;
- vérifier le taux de mots réels et les trigrammes à chaque palier, pas
  seulement le bpc ;
- si un corpus plus grand est nécessaire, il faut d'abord fournir de nouveaux
  livres hors ligne : le corpus actuel est identique à celui de E9.

## 8. Fichiers

- `data/corpus2/e10_test_phrases.csv`, `e10_test_phrases.sha256` : jeu gelé.
- `data/corpus2/e10_bpe1024.json`, `e10_bpe1024_oov.json`, `e10_tok.pt` :
  tokenisation et tableaux.
- `results/e10_runs.csv` : les huit sessions et les métriques.
- `results/e10_curve.csv`, `e10_test_summary.csv` : courbe validation et test.
- `results/e10_b_scores.csv` : B aux quatre paliers, deux graines.
- `results/e10_projection.csv`, `e10_projection.json` : refus de projection.
- `results/e10_plan.txt`, `e10_data.json` : plan et données.
- `results/e10_test_s0_15.0.csv`, `e10_test_s1_15.0.csv` et les fichiers
  `e10_test_s*_{30,60,120}.0.csv` : détail du test par palier.
- `results/e10_samples/`, `e10_samples_s*_{15,30,60,120}.0.csv` : 30 échantillons
  par graine et par palier.
- `experiments/e10_testset.py`, `e10_data.py`, `e10_langue.py`,
  `e10_analyze.py` ; `tests/test_e10.py`.

## 9. Reproduire

```bash
# 1. jeu gelé : le script vérifie le SHA et refuse de réécrire
PYTHONPATH=. python experiments/e10_testset.py

# 2. tokenisation 1 024 + repli
PYTHONPATH=. python experiments/e10_data.py

# 3. courbe : 15, 30, 60, 120 min, deux graines
for seed in 0 1; do
  for minutes in 15 30 60 120; do
    PYTHONPATH=. python experiments/e10_langue.py --stage train \
      --seed "$seed" --minutes "$minutes" --resume
  done
done

# 4. courbe, résumé de test et projection depuis le module
PYTHONPATH=. python experiments/e10_analyze.py --stage all
```
