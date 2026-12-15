# Critères — DEUXIÈME passe (écrits AVANT tout run de ce passage)

Le premier passage a rendu « échoue » pour un protocole qui ne pouvait pas trancher
(corpus synthétique, 400 pas, tâche de décision au hasard pour tous les bras). Cette
passe change le protocole, pas l'ambition : une seule question, celle qui décide.

**Question : à budget de paramètres apparié, la dynamique liquide à temps continu
apporte-t-elle un gain sur un petit modèle de langue et sur une tâche de décision
au-dessus du hasard ?**

## Bras (3 seulement)

| id | description |
|----|-------------|
| `base` | LM seul, référence |
| `placebo` | LM + adaptateur sans dynamique, **nombre de paramètres apparié à `read4`** (écart < 0,5 %) |
| `read4` | LM + module liquide 4 unités en LECTURE (le liquide lit l'état caché et pondère la sortie) |

Un seul bras liquide : il porte la question. `loose4`, `loop4`, `read16` ne sont pas
relancés (abandonnés au premier passage pour manque de signal).

## Données

- Corpus français **naturel**, domaine public, Project Gutenberg (API Gutendex,
  `languages=fr`). Au moins 5 millions de caractères, splits par livre : train = tous
  les livres sauf 2, val = 1 livre, test = 1 autre livre. Aucun chevauchement de livre
  entre splits.
- Trois graines : **1234, 2345, 3456**. Mêmes graines pour les trois bras.

## Budget d'entraînement

4000 pas minimum, lot 16, longueur 128, pour chaque bras et chaque graine. Plafond
20 minutes par run. Si un run dépasse, on réduit la taille du modèle, jamais les pas.

## (a) Compréhension — bits par caractère sur test

`BPC = nats_par_token / ln 2 × (tokens/caractère)`.

## (b) Décision — deux continuations, comparaison de vraisemblance (pas de tête entraînée)

Pour chaque exemple : un contexte (texte naturel), une continuation VRAIE (suite réelle
du texte) et une continuation FAUSSE (suite tirée d'un autre livre). Le modèle préfère
la continuation de perte moyenne la plus basse. Exactitude = part des cas où la vraie
continuation gagne. Hasard = 0,500. **Aucune tête entraînée, donc pas de blocage
d'apprentissage.**

Contrôle bloquant : **si `base` ne dépasse pas 0,560 sur ce test, la tâche est
déclarée cassée et on s'arrête là** (aucun verdict sur le liquide).

Deuxième mesure (mémoire longue, option a) : **rappel différé** — un mot-clé est placé
dans le contexte, 50 à 300 tokens plus loin la position suivante doit préférer ce
mot-clé parmi 4 candidats (1 cible + 3 distracteurs de même fréquence approximative).
Hasard = 0,250.

## Critère de rétention (une seule fois, définitif)

Le bras liquide `read4` est **RETENU** s'il bat le `placebo` apparié :

1. d'au moins **0,05 bit de BPC** sur le test, **et**
2. d'au moins **3,0 points** d'exactitude sur la tâche de décision (FPR égalisée : les
   deux classes sont équilibrées par construction, donc FPR = 1 − exactitude ; on
   compare à exactitude égale),

sur **au moins 2 graines sur 3**. Sinon **REJETÉ**, et la piste est arrêtée
définitivement.

Les gains ne comptent que contre le `placebo`, pas contre `base`. Un gain inférieur à
l'écart entre graines (max − min sur les 3 graines) n'est pas un gain : il est reporté
comme tel même si le seuil numérique est franchi.

## Coût

s/pas (médiane), pic RSS, paramètres, norme de gradient maximale, divergence/NaN.
Rapportés pour chaque bras et chaque graine.

## Amendements

(aucun)
