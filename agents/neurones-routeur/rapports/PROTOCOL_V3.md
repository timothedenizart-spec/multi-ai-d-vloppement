# Protocole v3 — routeur sur tâches qui se ressemblent. Écrit AVANT les runs.

Banc inchangé : 12 tâches (T1..T8 de la v1, T9..T12 de la v2). Paires ambiguës :
T11/T12 (mêmes dimensions, sommets à 1,0 contre 0,9, bruit 0,5) et T3/T11 (1,2 contre 1,0).
Aucune conclusion des passages 1 et 2 n'est retouchée.

## 1. Tirage des descripteurs (commun à tous les bras)

Chaque décision de routage porte sur un lot de `n` exemples **non étiquetés** de la tâche
(sauf bras 2, qui reçoit K exemples étiquetés). Les lots sont **régénérés indépendamment**
par un générateur à graine fixe : pas de recouvrement entre entraînement et test.
Entraînement : 32 lots par tâche. Évaluation : 6 lots par tâche. 3 graines (0, 1, 2).

## 2. Bras

### R0 — référence (routeur de la v2)
Descripteur 52 valeurs (moyenne, écart-type, moyenne des |x| par dimension + norme moyenne,
min, max, fraction |x| > 0,3), MLP 52→48→12, lots de 64 exemples. C'est le routeur qui a
donné 0,907 global et 0,542 sur T11/T12.

### R1 — description plus riche (97 valeurs)
1. moyenne par dimension (16)
2. écart-type par dimension (16)
3. moyenne des |x| par dimension (16)
4. histogramme des valeurs, 16 classes sur [-2,5 ; 2,5], normalisé (16)
5. histogramme du jeton dominant (argmax des dimensions) par exemple, 16 classes (16)
6. longueur moyenne (norme L2) des exemples (1)
7. ACP à 8 composantes, ajustée une fois sur toutes les entrées d'entraînement :
   moyenne et écart-type des projections (8 + 8 = 16)

Total : 16×5 + 1 + 16 = 97. Chaque valeur est standardisée (z-score) avec les statistiques
du jeu d'entraînement. Classifieur : MLP 97→64→12, 600 pas Adam, lots de 128 descripteurs.
Testé avec n = 64, 128, 256 et 512 exemples par lot.

### R2 — quelques exemples étiquetés
K exemples **étiquetés** de la tâche. Pour chaque tâche candidate, on stocke la moyenne de
chaque classe (calculée sur son jeu d'entraînement). La requête donne les moyennes des
classes observées ; le score d'une tâche est la distance euclidienne moyenne entre les
moyennes de classes observées et celles de la tâche. On choisit la plus petite distance.
K testés : 1, 5, 10, 50, 200 (les K demandés, plus deux plus grands pour voir le seuil).

### R3 — contrastif (sans exemple de la tâche cible)
Même descripteur 97 valeurs que R1. Encodeur 97→64→16, normalisé L2, entraîné avec une
perte InfoNCE (température 0,07) : les lots de la même tâche s'attirent, ceux des autres
tâches se repoussent. Décision par plus proche voisin parmi les 32 lots d'entraînement de
chaque tâche. Testé avec n = 128 et 512.

## 3. Mesures

- exactitude globale (12 tâches × 6 lots) et sur les paires T11/T12 et T3/T11 ;
- par tâche si utile ;
- coût : paramètres, ms par décision (descripteur + décision), exemples nécessaires ;
- écart entre graines (max − min) pour chaque bras.

## 4. Critère, décidé d'avance

Un bras est **RETENU** si, sur les 3 graines :
1. exactitude sur la paire T11/T12 ≥ 0,90 ;
2. exactitude globale ≥ 0,90 ;
3. écart entre graines (max − min de l'exactitude globale) plus petit que le gain du bras
   sur la référence R0 (globale : exactitude du bras − exactitude R0 ; paire : idem).

Sinon **REJETÉ**. Si aucun bras ne passe, la conclusion est que deux tâches qui ne diffèrent
que par une petite translation ne sont pas séparables avec ces signaux.

## 5. Limites assumées

- Les tâches restent synthétiques ; la séparation dépend de l'amplitude de la translation
  (0,1 et 0,2 ici) et du nombre d'exemples.
- 3 graines, 6 lots de test par tâche : granularité de 1/72 en global, 1/12 par paire.
- Aucune comparaison avec le vrai P.U.L.S.E.
- On ne mesure pas l'effet d'une erreur de routage sur la rétention (déjà fait en v2).
