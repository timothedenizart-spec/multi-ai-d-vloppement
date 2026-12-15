# Critères — TROISIÈME passe (écrits AVANT tout run de cette passe)

Une seule question, courte : le gain du bras `placebo` vient-il de l'**adaptateur** ou
du simple **nombre de paramètres en plus** ?

## Bras

| id | description | params |
|---|---|---:|
| `base` | témoin de la passe 2 (déjà mesuré, mêmes graines) | 129 088 |
| `placebo` | adaptateur MLP sans dynamique (déjà mesuré) | 139 992 |
| `wide` | `base` **élargie** : d_emb 86, d_hidden 91, AUCUN module ajouté | 140 003 |
| `placebo_half` | placebo avec ~la moitié des paramètres ajoutés (MLP 28) | 134 588 |

Tout le reste est identique à la passe 2 : corpus Gutenberg, mêmes splits par livre, BPE
512, 4000 pas, lot 16, longueur 96, taux 2e-3, graines 1234 / 2345 / 3456, mêmes mesures.

## Mesures

BPC test par graine, exactitude de décision (deux continuations) par graine, rappel
différé 4 candidats, secondes par pas, paramètres. **Écarts appariés par graine**, pas
seulement les moyennes.

## Critère (une seule fois, définitif)

L'adaptateur est **RETENU** pour la fusion si `placebo` bat `wide` (paramètres appariés
à 0,008 % près) :

- d'au moins **0,05 bit de BPC test**, **ou** d'au moins **3,0 points d'exactitude de
  décision**,

sur **au moins 2 graines sur 3**.

Sinon : l'adaptateur est **REJETÉ**, et le gain du placebo est un **effet de taille**.
Dans ce cas la fusion n'ajoute aucun module : elle **élargit** le modèle.

Un gain plus petit que l'écart entre graines n'est pas un gain ; il est signalé comme tel.

## Coût

s/pas, panels mémoire, paramètres, gradient max, divergence. Plafond 20 min par run,
40 minutes au total pour cette passe (base et placebo de la passe 2 sont réutilisés, pas
relancés).

## Amendements

(aucun)
