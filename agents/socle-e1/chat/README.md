# P.U.L.S.E. — interface de chat

Une interface locale pour parler aux deux modèles P.U.L.S.E. entraînés dans ce
dépôt. Pas de service externe, pas de clé API, pas de GPU : un serveur HTTP de la
bibliothèque standard et PyTorch CPU.

**P.U.L.S.E. n'est pas un modèle de langage.** Il ne comprend pas le sens des
phrases, n'a pas de mémoire de la conversation et n'a aucune connaissance du
monde. L'interface ne cache pas cette limite : chaque réponse du modèle vient
d'un vrai passage dans le réseau, et la fiche du modèle affiche les chiffres
mesurés. Les messages d'aide et les erreurs sont produits par l'interface, et
le disent.

## Lancer

```bash
OMP_NUM_THREADS=1 .venv/bin/python -m chat.server --port 3000
```

Ouvrir <http://localhost:3000>. Le serveur répond tout de suite ; les poids se
chargent en arrière-plan. S'ils manquent, ils s'entraînent une fois (93 s mesurées
sur ce CPU) puis restent dans `data/chat/`. Ensuite, le démarrage prend moins
d'une seconde.

Pour reconstruire les poids volontairement :

```bash
OMP_NUM_THREADS=1 .venv/bin/python -m chat.brain --force --out results
```

## Comment lui parler

| message | ce qui se passe |
|---|---|
| `Répète BONJOUR` | la tête de copie recopie les 16 symboles, un par un, en génération libre |
| `Bonjour` | même chose : tout message inconnu est répété |
| `Chaîne 1 2 3 puis A` | le modèle `compose` applique trois règles fixes à la lettre A |
| `Aide` | fiche de capacités, produite par l'interface (pas par le modèle) |

Le texte est ramené à 16 symboles : `A-Z` et l'espace. Les accents sont retirés,
les chiffres et la ponctuation aussi. Un texte plus long est coupé, et
l'interface le signale.

Chaque réponse du modèle affiche la compétence utilisée, la probabilité des
symboles choisis, la latence et un bouton **voir la trace**. Une réponse de copie
montre ses 16 pas de génération ; une chaîne montre son unique pas. La trace
donne la probabilité de chaque symbole.

## Chiffres mesurés

Commande : `OMP_NUM_THREADS=1 .venv/bin/python -m chat.brain --out results`
(93,4 s au total, CPU, 1 thread). CSV : `results/chat_eval.csv`.

| modèle | pas | paramètres | mesure | valeur |
|---|---|---|---|---|
| copie | 400 | 106 037 | génération libre, 1 024 symboles tenus à l'écart | 1,000 |
| copie | 400 | 106 037 | 32 textes tirés au hasard, comparaison exacte | 1,000 |
| chaîne de 3 | 600 | 103 372 | 128 chaînes tenues à l'écart | 0,758 |

Latence observée sur la même machine : 69 à 73 ms pour une réponse de copie
(16 passages dans le modèle), 2 à 4 ms pour une chaîne. Ce sont des mesures
locales, pas une promesse de vitesse.

La copie reprend la configuration de E1 : longueur fixe 33, tête de copie
positionnelle de fenêtre 40, perte auxiliaire 0,5. Le modèle de chaîne utilise la
décision finale du design : un seul pas de raffinement (`n_steps=1`).

## Limites, sans détour

- Ce n'est pas un chatbot. Aucune phrase n'est comprise ni générée librement.
- La copie est limitée à 16 lettres. Les accents sont repliés (`é` → `E`), les
  chiffres et la ponctuation sont supprimés.
- La tête de copie a appris une distance fixe (16) parce que toutes les séquences
  d'entraînement ont la même longueur. La copie à longueur variable n'est pas
  testée, hors du format « 16 symboles » de cette interface.
- La chaîne connaît exactement trois règles, choisies parmi trois permutations
  fixes. Son exactitude tenue à l'écart est de 75,8 % : environ une réponse sur
  quatre est fausse. La probabilité affichée n'est pas une garantie : 19 réponses
  fausses sur les 702 entrées possibles sont données avec p ≥ 0,85.
- Sur ces 702 entrées de chaîne, 49 (7,0 %) donnent un symbole hors A–Z : 23 fois
  l'espace, 26 fois le symbole 31. 41 de ces 49 réponses sont la bonne réponse du
  banc. L'interface affiche alors « espace » ou « symbole 31 » avec un
  avertissement, jamais une bulle vide.
- Aucune conversation n'est sauvegardée. Le modèle n'a pas d'état entre deux
  messages.
- Les nombres affichés dans l'interface viennent du fichier de poids et du CSV,
  pas d'une estimation.

## Fichiers

| fichier | rôle |
|---|---|
| `chat/brain.py` | codec texte ↔ symboles, routage, entraînement, génération |
| `chat/server.py` | serveur HTTP local et API (`/api/status`, `/api/chat`) |
| `chat/web/` | page, styles et script de l'interface |
| `data/chat/*.pt` | poids entraînés (copie et chaîne) |
| `results/chat_eval.csv` | mesures de l'entraînement de l'interface |
| `tests/test_chat.py` | codec, routage, formes de génération |

## Tests

```bash
OMP_NUM_THREADS=1 .venv/bin/python -m pytest tests/test_chat.py -q
```
