# Passe 2 — résultats mesurés (corpus naturel, 4000 pas, 3 graines)

Critères : `docs/CRITERIA_ROUND2.md`, écrits avant tout run de cette passe.
Toutes les valeurs ci-dessous sortent de `python3 -m experiments.analyse_round2`, qui lit
les CSV produits par les runs. Aucun chiffre n'est recopié à la main.

Environnement : Python 3.12.3, PyTorch 2.15.0+cpu, 4 cœurs, 8 Go, `--threads 2`,
un seul run lourd à la fois. Graines 1234 / 2345 / 3456. Tests : **19 sur 19 passent**.

## Corpus (français naturel, domaine public)

Project Gutenberg, 9 livres retenus sur 28 identifiants essayés :

| | |
|---|---|
| livres | Les Misérables I-V (17489-17493), Monte-Cristo I-III (17989-17991), Candide (4650) |
| total | **5 926 705 caractères** |
| train | 4 689 380 caractères (7 livres) |
| val | 659 996 caractères (Les Misérables I) |
| test | 581 329 caractères (Les Misérables II) |
| tokenizer | BPE 512 (256 fusions), entraîné sur train seulement |
| tokens/caractère | 0,4850 (train) / 0,4836 (val) / 0,4880 (test) |

Splits par livre : aucun texte commun entre train, validation et test. Manifeste
(URL, taille, SHA-256) dans `data/corpus/MANIFEST.json` ; reconstruction :
`python3 -m experiments.fetch_corpus --offline`.

## Contrôle bloquant du protocole

`base` obtient **0,6992** sur les deux continuations (seuil exigé : 0,560 ; hasard 0,500).
La tâche porte donc du signal : le protocole est valide et le verdict porte.

## (a) Compréhension — BPC test

| bras | params | graine 1234 | 2345 | 3456 | moyenne | écart entre graines |
|---|---:|---:|---:|---:|---:|---:|
| base | 129 088 | 2,4077 | 2,4046 | 2,4073 | 2,4065 | 0,0031 |
| placebo | 139 992 | 2,3331 | 2,3293 | 2,3396 | **2,3340** | 0,0103 |
| read4 | 139 996 | 2,4195 | 2,3966 | 2,4130 | 2,4097 | 0,0229 |

Δ BPC (placebo − read4), par graine : **−0,0864 / −0,0673 / −0,0734 bit**.
Négatif = read4 est pire. Seuil exigé : +0,05 bit. **0 graine sur 3 satisfait le seuil.**

## (b) Décision — deux continuations, comparaison de vraisemblance (hasard 0,500)

Aucune tête entraînée ; FPR = 1 − exactitude (classes équilibrées).

| bras | graine 1234 | 2345 | 3456 | moyenne | écart entre graines |
|---|---:|---:|---:|---:|---:|
| base | 0,6825 | 0,7025 | 0,7125 | 0,6992 | 0,0300 |
| placebo | 0,7325 | 0,7700 | 0,7375 | **0,7467** | 0,0375 |
| read4 | 0,6875 | 0,6950 | 0,7075 | 0,6967 | 0,0200 |

Δ exactitude (read4 − placebo), par graine : **−4,50 / −7,50 / −3,00 points**.
Seuil exigé : +3,0 points. **0 graine sur 3 satisfait le seuil.**

## Mesure secondaire — rappel différé, 4 candidats (hasard 0,250)

| bras | graine 1234 | 2345 | 3456 | moyenne |
|---|---:|---:|---:|---:|
| base | 0,3367 | 0,4267 | 0,3400 | 0,3678 |
| placebo | 0,3233 | 0,4300 | 0,3500 | 0,3678 |
| read4 | 0,3433 | 0,4600 | 0,3900 | 0,3978 |

Les trois bras dépassent le hasard (mémoire du mot-clé présente). read4 a +3,0 points de
moyenne sur le placebo, mais l'écart entre ses propres graines est de **11,7 points**
(0,3433 à 0,4600) : le gain est plus petit que le bruit entre graines, donc ce n'est
**pas un gain**. Cette mesure n'entre pas dans le critère de rétention ; elle est
rapportée pour information.

## (c) Robustesse — dégradation relative de l'exactitude

Moyenne des 3 graines.

| bras | propre | bruit 15 % | troncature 30 % | contexte court (24) | contexte long (96) |
|---|---:|---:|---:|---:|---:|
| base | 0,6992 | +4,2 % | 0,0 % | 0,0 % | 0,0 % |
| placebo | 0,7467 | +5,7 % | 0,0 % | 0,0 % | 0,0 % |
| read4 | 0,6967 | +4,5 % | 0,0 % | 0,0 % | −0,1 % |

Le bruit coûte 4 à 6 points relatifs à tous les bras ; la troncature du début et le
changement de longueur de contexte ne changent quasiment rien. Aucun avantage liquide.
Note : ces dégradations quasi nulles sont cohérentes avec un modèle qui juge surtout la
fluidité locale des continuations ; la mémoire longue ne pèse pas assez pour départager.

## Coût et stabilité

| bras | params | s/pas (3 graines) | × base | durée du run | pic RSS | grad max | divergence |
|---|---:|---|---:|---:|---:|---:|---|
| base | 129 088 | 0,055 / 0,059 / 0,059 | 1,0× | 242-258 s | 414 Mo | 0,71 / 0,48 / 4,38 | non |
| placebo | 139 992 | 0,076 / 0,077 / 0,071 | 1,3× | 307-333 s | 415 Mo | 0,73 / 0,79 / 0,78 | non |
| read4 | 139 996 | 0,166 / 0,186 / 0,193 | **3,1×** | **706-785 s** | 427 Mo | 0,43 / 0,44 / 0,45 | non |

Le placebo est apparié à 4 paramètres près sur 139 996 (0,003 %). Tous les runs restent
sous le plafond de 20 minutes (le plus long : 785 s = 13,1 min). Aucune divergence, aucun
NaN. Un seul pic de gradient supérieur à 1,0 (base, graine 3456 : 4,38, écrêté à 1,0) ;
les bras liquides sont plus doux (≤ 0,45).

## Verdict par bras, selon le critère écrit

| bras | BPC test | décision (2 continuations) | rappel différé | verdict |
|---|---:|------:|---:|---|
| base | 2,4065 | 0,6992 | 0,3678 | témoin |
| placebo (mêmes params, sans dynamique) | 2,3340 | 0,7467 | 0,3678 | **adversaire de référence** |
| read4 (liquide, lecture) | 2,4097 | 0,6967 | 0,3978 | **REJETÉ** |

**Verdict : REJETÉ.** read4 doit battre le placebo de +0,05 bit et de +3 points sur au
moins 2 graines sur 3. Il perd sur les deux critères sur les 3 graines : −0,076 bit et
−5,0 points en moyenne. Il est même légèrement **en dessous de `base`** (−0,003 bit,
−0,25 point) alors qu'il a 10 908 paramètres de plus.

## Ce que je n'ai pas mesuré

- Un seul corpus (Gutenberg, romans du XIXe siècle), un seul tokenizer (512), une seule
  architecture de liquide (LTC simplifié, 4 unités, 3 pas internes). Une cellule CfC/LTC
  complète, plusieurs couches liquides, ou un état liquide de grande taille ne sont pas
  testés ici.
- 4000 pas sur 4,7 M caractères ≈ 1,4 époque : le modèle n'est pas convergé (perte
  d'entraînement encore instable en fin de run). Un entraînement 10× plus long pourrait
  changer l'ordre.
- Le rappel différé est mesuré sans entraînement spécifique ; une variante entraînée
  n'est pas testée.
- Aucune mesure sur du français parlé, du code, ni des langues autres.
- Aucun réglage d'hyperparamètres par bras (taux d'apprentissage identique) : un liquide
  mieux réglé n'est pas exclu, mais ce n'est pas ce que dit ce protocole.

## Recommandation

**Abandonner la piste « liquide en lecture » sur ce type de modèle.** Le chiffre qui le
justifie : à paramètres égaux (139 996 contre 139 992), le liquide coûte **2,4× le temps
par pas** et rend le modèle **0,076 bit pire** en BPC et **5 points pire** en décision que
le placebo sans dynamique, sur 3 graines sur 3.

Ce qui reste utile, à la place : l'adaptateur sans dynamique (placebo) gagne 0,073 bit et
4,8 points sur le socle pour 1,3× le temps. Si P.U.L.S.E. veut un gain rapide et sûr,
c'est ce chemin, pas le liquide.
