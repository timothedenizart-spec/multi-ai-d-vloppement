# Résultats mesurés — module liquide LNN sur un petit LM

Tous les chiffres de ce fichier viennent de commandes exécutées dans ce dossier
(voir « Commandes » en bas). Aucune comparaison avec des chiffres du projet P.U.L.S.E.
n'est faite : le dossier est parti vide et rien du dépôt n'a été réutilisé.

- Environnement : Python 3.12.3, PyTorch 2.15.0+cpu, 4 cœurs, 8 Go de RAM,
  `torch.set_num_threads(2)`, un seul run lourd à la fois.
- Graines : initialisation et ordre des lots 1234 ; corpus train/val/test 1234/2345/3456 ;
  jeux de décision 22 ; bruit 1000+i. Fixées et notées.
- Budget d'entraînement : **400 pas, lot 16, longueur 96** pour les 6 bras (même budget).
- Tests unitaires : **13 sur 13 passent** (`python3 -m unittest discover -s tests`).

## Modèle

LM : embedding 96 → GRU 160 → tête de sortie, vocabulaire BPE 512 (BPE maison, 256
fusions). Corpus français synthétique : 6000 documents d'entraînement, 500 + 500 pour
validation et test. Liquid cell : 4 ou 16 unités, 3 pas internes par pas de séquence,
constante de temps apprise `tau = softplus(W_t[x;z]) + 0.05`.

## (a) Compréhension — bits par caractère (critère : ≤ base − 0,05 bit)

| bras | paramètres | dont liquide | BPC val | BPC test | Δ test vs base | s/pas | pic RSS (Mo) | grad max | instable |
|------|-----------:|-------------:|--------:|---------:|---------------:|------:|-------------:|---------:|----------|
| base    | 255 424 | 0     | 0,9269 | 0,9210 | —       | 0,065 | 371,5 | 0,58 | non |
| placebo | 283 832 | 0     | 0,8281 | 0,8234 | **−0,0976** | 0,086 | 375,1 | 1,22 | non |
| read4   | 283 804 | 1 980 | 0,9653 | 0,9598 | +0,0388 | 0,228 | 388,9 | 0,58 | non |
| loop4   | 257 884 | 1 980 | 0,9370 | 0,9313 | +0,0103 | 0,247 | 383,2 | 0,57 | non |
| read16  | 292 240 | 8 496 | 0,9573 | 0,9511 | +0,0301 | 0,234 | 391,8 | 0,59 | non |
| loose4  | 259 964 | 1 980 | 0,9210 | 0,9153 | −0,0057 | 0,208 | 384,6 | 0,58 | non |

Lecture : **aucun bras liquide n'atteint le seuil de −0,05 bit** ; trois des quatre
sont *pires* que le socle. Le seul gain net vient du **placebo** (−0,098 bit), c'est-à-dire
de paramètres et d'une non-linéarité ajoutés **sans dynamique** — à budget de paramètres
quasi identique à `read4` (283 832 contre 283 804, soit 0,01 % d'écart). Le gain ne vient
donc pas de la dynamique liquide.

## (b) Décision — détection du mot incohérent (critère : +5 points d'exactitude, FPR ≤ base + 2 pts)

Seuil calibré sur validation pour FPR = 10 % pour chaque bras ; 2000 exemples de test,
50 % incohérents.

| bras | seuil (nats) | exactitude | précision | rappel | FPR |
|------|-------------:|-----------:|----------:|-------:|----:|
| base    | 3,026 | 0,5000 | 0,5000 | 0,1420 | 0,142 |
| placebo | 3,105 | 0,5040 | 0,5141 | 0,1460 | 0,138 |
| read4   | 3,051 | 0,4955 | 0,4833 | 0,1300 | 0,139 |
| loop4   | 3,129 | 0,5000 | 0,5000 | 0,1300 | 0,130 |
| read16  | 2,978 | 0,5000 | 0,5000 | 0,1390 | 0,139 |
| loose4  | 3,036 | 0,5000 | 0,5000 | 0,1400 | 0,140 |

Rappel au niveau du hasard (≈ FPR) pour **tous** les bras : le signal de vraisemblance
du mot sonde ne sépare pas les deux classes. Aucun bras ne gagne 5 points ; le critère
n'est pas atteint. Attention : ce résultat dit aussi que **la mesure de décision ne
discrimine aucune architecture** — ce n'est pas une preuve d'égalité entre elles.

## (c) Robustesse (critère : dégradation relative au moins 30 % plus faible sur 2 familles)

Dégradation relative de l'exactitude, en % ; valeur négative = exactitude *meilleure*
après perturbation. FPR entre parenthèses.

| bras | propre | bruit 15 % | troncature 30 % | contexte court | contexte long |
|------|-------:|-----------:|----------------:|---------------:|--------------:|
| base    | 0,4965 | 0,5050 (−1,7 %) | 0,4965 (0,0 %) | 0,4960 (0,1 %) | 0,4965 (0,0 %) |
| placebo | 0,5040 | 0,5095 (−1,1 %) | 0,5040 (0,0 %) | 0,5025 (0,3 %) | 0,5040 (0,0 %) |
| read4   | 0,4955 | 0,5025 (−1,4 %) | 0,4955 (0,0 %) | 0,4955 (0,0 %) | 0,4955 (0,0 %) |
| loop4   | 0,5000 | 0,5030 (−0,6 %) | 0,5000 (0,0 %) | 0,4990 (0,2 %) | 0,5000 (0,0 %) |
| read16  | 0,5000 | 0,5045 (−0,9 %) | 0,5000 (0,0 %) | 0,5000 (0,0 %) | 0,5000 (0,0 %) |
| loose4  | 0,5000 | 0,5060 (−1,2 %) | 0,5000 (0,0 %) | 0,5000 (0,0 %) | 0,5000 (0,0 %) |

Toutes les dégradations sont nulles ou négatives et les écarts entre bras sont
≤ 0,6 point : **aucune différence de robustesse mesurable**. Le seul effet visible est
une hausse du FPR sous bruit (0,14 → 0,17-0,22, pire pour `placebo`), sur une
exactitude qui reste au hasard. Le critère (30 % de dégradation en moins) n'est pas
atteint.

## Coût et stabilité

| bras | paramètres | s/pas (médiane) | × base | pic RSS | grad max | divergence/NaN |
|------|-----------:|----------------:|-------:|--------:|---------:|----------------|
| base    | 255 424 | 0,065 | 1,0× | 371 Mo | 0,58 | non |
| placebo | 283 832 | 0,086 | 1,3× | 375 Mo | 1,22 | non |
| read4   | 283 804 | 0,228 | **3,5×** | 389 Mo | 0,58 | non |
| loop4   | 257 884 | 0,247 | **3,8×** | 383 Mo | 0,57 | non |
| read16  | 292 240 | 0,234 | 3,6× | 392 Mo | 0,59 | non |
| loose4  | 259 964 | 0,208 | 3,2× | 385 Mo | 0,58 | non |

Le coût vient de la boucle Python sur les pas de séquence (le liquide force une
récurrence non parallélisable). Aucun signe d'instabilité : pertes finies partout,
normes de gradient ≤ 1,22 avant écrêtage, `|z| < 1` garanti par construction (mélange
convexe). L'état interne reste borné sur 200 pas internes avec une entrée ×5 (test).

## Verdict selon les critères écrits dans docs/CRITERIA.md

- (a) compréhension : **non retenu** (meilleur bras liquide : +0,039 bit, il faut −0,05).
- (b) décision : **non retenu** (0,0 à +0,4 point, il faut +5).
- (c) robustesse : **non retenu** (dégradations nulles, écarts ≤ 0,6 point).
- Stabilité : aucun bras instable.

**Verdict : échoue.** Aucun des trois critères n'est atteint. Le module liquide n'apporte
rien de mesurable ici, et il coûte 3,5× le temps par pas.

## Ce que je n'ai pas mesuré

- Perplexité sur du français naturel : le corpus est synthétique ; les BPC absolues ne
  représentent rien hors comparaison entre bras.
- Plus de 400 pas et un seul jeu de graines : la courbe BPC n'est pas convergée
  (val 1,26 → 0,95 entre le pas 133 et 266 pour `base`), un entraînement plus long
  pourrait changer l'ordre des bras.
- Les variantes CfC/LTC complètes (réseau de temps par synapse, forme fermée), les
  empilements de plusieurs cellules liquides, l'état liquide en mémoire longue
  (> 100 pas).
- Tâches de décision plus faciles (2 thèmes) ou plus longues ; la tâche actuelle est au
  hasard pour tous les bras, donc inutilisable pour départager les architectures.
- L'effet de la taille du modèle principal, du vocabulaire BPE et du corpus.
- Inférence sur un vrai flux continu (pas variable, temps réel) : le module est utilisé
  avec `dt` fixe.

## Journal des changements de protocole (avant les runs finaux, seuils inchangés)

1. Tâche de décision d'abord construite avec un mot injecté au milieu de la phrase et
   une tête entraînée. Deux essais : sonde gelée → 56 % en entraînement (hasard) ;
   réentraînement complet → exactement 0,500, perte bloquée à ln 2 pendant 1600 pas,
   même depuis une initialisation neuve. Protocole abandonné.
2. Tâche transformée en décision locale en fin de phrase (le dernier mot appartient-il
   au thème du contexte ?), lexiques rendus disjoints entre thèmes, et **signal de
   décision par vraisemblance** (aucun entraînement supplémentaire), seuil calibré à
   FPR = 10 % par bras. Les seuils du verdict (+5 points, FPR +2) sont inchangés ; le
   seuil de FPR étant égalisé, la clause FPR est satisfaite par construction.
3. Budget final : 400 pas au lieu de 700 prévus, pour rester dans la limite de temps.
