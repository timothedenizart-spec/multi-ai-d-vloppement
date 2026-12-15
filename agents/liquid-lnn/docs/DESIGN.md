# Design du prototype — P.U.L.S.E. : module liquide de décision et de compréhension

## 1. Ce que ce dossier contient

Un prototype autonome et exécutable, écrit en Python + PyTorch CPU, sans aucune
dépendance au reste du dépôt P.U.L.S.E. (dossier de chat vide au départ, aucun fichier
commité dans le dépôt du projet au moment de l'écriture). Rien n'est réutilisé d'une
base absente.

```
pulse_lnn/
  french_lexicon.py  lexiques français (6 thèmes) pour générer corpus et tâche
  corpus.py          générateur de corpus synthétique + générateur de la tâche de décision
  tokenizer.py       BPE maison (octets + fusions), pur Python, déterministe
  liquid.py          cellule liquide à temps continu (LTC simplifié / CfC fermé)
  model.py           petit LM + 5 modes de couplage
  utils.py           graines, RSS, CSV, chrono
tests/test_lnn.py    tests unitaires (unités, stabilité, causalité, formes, gradients)
experiments/train_lm.py   entraînement d'un bras (famille a : bits par caractère)
experiments/decision.py   évaluation décision + robustesse (familles b et c)
docs/CRITERIA.md     seuils écrits AVANT les runs (pré-enregistrement)
docs/DESIGN.md       ce fichier
docs/RESULTS.md      mesures, verdict, limites, recommandations
results/*.csv        un CSV par famille de mesures + compute.csv
```

## 2. Le module liquide (`pulse_lnn/liquid.py`)

État latent `z ∈ R^N`, `N = 4` ou `16`. Par pas de séquence, `n_inner = 3` pas
internes d'intégration. À chaque pas interne, avec `x` l'entrée courante (concaténée à
`z`) :

```
tau    = softplus(W_t [x ; z] + b_t) + tau_min      constante de temps apprise, dépend de l'entrée
gate   = sigmoid(W_g [x ; z] + b_g)                 porte d'entrée
target = tanh(W_h [x ; z] + b_h)                    cible instantanée
z      <- z + (dt / (tau + dt)) * (gate * target - z)
```

Propriétés importantes, toutes testées :

- **Stabilité** : `alpha = dt/(tau+dt) ∈ (0,1)`, donc le pas est un mélange convexe
  entre `z` et une valeur dans `(-1,1)` → `|z| < 1` toujours, pas d'explosion interne
  possible. C'est une garantie analytique, pas une espérance.
- **Constante de temps dépendante de l'entrée** : `tau` est une sortie du réseau, donc
  le module peut intégrer lentement (mémoire longue) ou vite (oubli) selon le token.
  Testé : deux entrées différentes donnent des `tau` différents.
- **Causalité** : à l'instant `t`, le module ne voit que `x_{<=t}`. Testé : modifier les
  tokens `>= T/2` ne change aucune sortie `< T/2`, pour les 5 modes et les 2 tailles.

Différence avec un vrai CfC/LTC : pas de réseau de temps par synapse, une seule
constante de temps par unité, intégration Euler explicite (pas de forme fermée). C'est
un LTC **simplifié**, suffisant pour mesurer l'apport de la dynamique à temps continu,
mais ce n'est pas l'implémentation de référence de Hasani et al. Ce point limite la
portée des conclusions (voir docs/RESULTS.md, section limites).

## 3. Couplage au réseau principal (`pulse_lnn/model.py`)

Réseau principal identique dans tous les bras : `embedding(96)` → `GRUCell(96→160)` →
tête `Linear(160→V)`. Vocabulaire BPE 512 tokens.

| bras | couplage | ce que le liquide fait |
|------|----------|------------------------|
| `base` | aucun | — |
| `placebo` | aucun état | `logits = W_out(h + MLP(h))`, MLP de paramètres appariés au liquide, **sans dynamique ni état** |
| `read4` | **lecture** | `g = sigmoid(W_r [h_t ; z_t])`, `logits = W_out(h_t * g)` : pondération de la sortie |
| `loop4` | **boucle** | `e_{t+1} = emb(x_{t+1}) + W_back z_t` : la sortie du liquide rentre dans l'entrée du pas suivant |
| `read16` | lecture, 16 unités | courbe de taille |
| `loose4` | lâche | `logits = W_out2([h_t ; z_t])`, concaténation simple, témoin |

Le bras `placebo` est le contrôle clé : il isole « plus de paramètres / plus de
non-linéarité » de « dynamique à temps continu avec état ». Sans lui, un gain de
`read4` ne prouverait rien.

## 4. Données

- **Corpus** : français **synthétique** généré par gabarits (`pulse_lnn/corpus.py`),
  6 thèmes (cuisine, météo, sport, économie, santé, technique), 30 noms / 12 verbes /
  10 adjectifs / 4 lieux par thème. Chaque document reste dans un seul thème → une
  dépendance à longue portée existe (retrouver le thème), mais les mots de contenu
  restent imprévisibles (entropie réelle → la BPC ne sature pas à zéro).
  Graines : train 1234 (6000 docs), validation 2345 (500), test 3456 (500).
  Ce n'est **pas** un corpus naturel : la perplexité absolue n'a aucun sens ici, seules
  les comparaisons entre bras, à données identiques, sont interprétables.
- **Tâche de décision** : une phrase de contexte (thème T), puis une phrase-sonde dont
  le dernier mot appartient, ou non, au thème du contexte (« mot incohérent
  injecté »). 1000 exemples de validation + 2000 de test (graine 22), 50 % positif.
  Signal de décision : **perte moyenne (nats) du modèle sur les tokens du mot sonde**,
  aucun entraînement supplémentaire ; seuil calibré sur la validation pour FPR = 10 %
  par bras. Les deux variantes avec une tête entraînée (sonde gelée, puis
  réentraînement complet) restaient au hasard : voir docs/RESULTS.md, journal.

## 5. Mesures

- BPC = `nats_par_token / ln 2 × (tokens/caractère)`, ratio tokens/caractère mesuré sur
  le corpus entier. Concerne la famille (a).
- Décision : exactitude, précision, FPR sur 2000 exemples (famille b).
- Robustesse : bruit 15 % de tokens, troncature 30 % de la fin, contexte court/long
  (terciles de longueur). Dégradation relative en % de l'exactitude propre (famille c).
- Coût : paramètres, secondes par pas (médiane de la seconde moitié stable), pic RSS
  (`VmHWM`), norme de gradient maximale (avant écrêtage à 1.0), drapeau d'instabilité.

Les seuils et leur combinaison en verdict sont dans `docs/CRITERIA.md`, écrits avant
tout run.
