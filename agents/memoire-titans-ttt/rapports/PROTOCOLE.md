# P.U.L.S.E. — mémoire Titans + Test-Time Training (TTT)
## Protocole et critères — écris AVANT tout run

Date de rédaction : 2026-12-14. Ce fichier est rédigé avant l'exécution des benchmarks.
Les chiffres des sections résultats (`docs/RESULTATS.md`, `results/*.csv`) sont produits
uniquement par les scripts de `bench/`.

### 0. Périmètre honnête

Ce dépôt part de zéro : aucun code du projet P.U.L.S.E. n'est disponible ici.
Tout ce qui suit est un prototype autonome, entraîné et mesuré sur cette machine.
Aucune comparaison n'est faite avec des chiffres du projet que je ne peux pas recalculer.

### 1. Matériel et logiciel

- CPU uniquement, PyTorch CPU, Python 3.12, 4 cœurs, ~7 Go de RAM.
- Un seul run lourd à la fois. Plafond ~20 min par run, horloge totale ≤ 120 min.
- Graine globale : **1337** (`torch.manual_seed`, `random.seed`, `numpy` si utilisé).
  Toute autre graine est notée dans le CSV correspondant.

### 2. Corpus et tokenisation

- Textes français du domaine public (Project Gutenberg), nettoyés (en-têtes/pieds retirés),
  concaténés, découpés en **92 / 4 / 4** (train / val / test) par blocs contigus.
- **BPE** entraîné sur le train uniquement (300 fusions, mots + ponctuation), vocabulaire ~410.
- Longueur de contexte fixe : **128 tokens**. Batch 16 pour la langue.
- Métrique langue : **bits par caractère** (bpc) = nats/token ÷ caractères/token ÷ ln 2.
  Les tokens spéciaux ne comptent pas dans le dénominateur de caractères.

### 3. Bras comparés (4 minimum)

| bras | backbone | mémoire Titans | TTT |
|---|---|---|---|
| `base` | GRU 1 couche | non | non |
| `titans` | idem | oui | non |
| `ttt` | idem | non | oui |
| `both` | idem | oui | oui |

Même embedding (64), même GRU (128), même tête, même budget de pas, même batch,
même graine, même ordre de données. Le nombre de paramètres de chaque bras est mesuré
et publié : l'écart attendu est de quelques pour cent, il n'est pas masqué.

Variantes Titans comparées (famille a) : `none` (pas de momentum), `momentum` (μ=0.9),
`gate` (porte d'oubli apprise, sigmoïde par dimension de valeur).

### 4. Mesures

#### a) Rappel associatif synthétique (`bench/assoc.py`)

Épisode : 8 paires (clé → valeur) présentées une fois, puis du bruit, puis 8 requêtes.
Distance `d` = nombre de pas (tokens) entre la dernière paire et la première requête.
Entraînement : d ∈ [8, 40]. Évaluation : **d = 10, 100, 1000** (hors distribution pour
100 et 1000 : c'est exactement le point de la mémoire à long terme).
L'état (hidden GRU, matrice M, poids rapides TTT) est **transporté** d'un bloc à l'autre.
Précision = exactitude argmax sur les positions de réponse (8 requêtes × 32 épisodes).

**Critère écrit :**
- `titans` (meilleure variante) ≥ `base` + **15 points** à d=100, et
  ≥ `base` + **25 points** à d=1000. → famille a **réussie**.
- Régression admise : aucune arm ne perd plus de 5 points à d=10 face au `base`.

#### b) Langue (`bench/lang.py`)

bpc sur validation et test, 400 pas d'entraînement par bras, budget de pas identique.
Rappel de contexte long sur texte naturel (sans entraînement supplémentaire) :
positions où le token courant est **déjà apparu** à une distance donnée, mesurées par
tranches : 1–16, 17–49, **50–120**, > 120 pas. On rapporte l'exactitude par tranche
(exclut les tokens vus dans les 8 derniers pas).

**Critère écrit :**
- Pas de dégradation : bpc(val) ≤ bpc(base) + **0.02**.
- Gain de rappel long : +**3 points** d'exactitude sur la tranche 50–120 pour au moins
  un bras mémoire. → famille b **réussie** si les deux conditions tiennent.

#### c) Rétention / oubli catastrophique (`bench/retention.py`)

Deux tâches apprises l'une après l'autre, mêmes hyperparamètres :
- tâche A = modelage de langue français (250 pas),
- tâche B = rappel associatif synthétique (250 pas, distribution très différente).
Mesures : bpc(A) juste après A, puis après B → **chute** = bpc_après − bpc_avant ;
exactitude sur B.

**Critère écrit :**
- `rétention réussie` pour un bras si : chute(A) ≤ chute(base) − **0.02 bpc**
  (réduction d'au moins 30 % de l'oubli si l'oubli du base est ≥ 0.07),
  **ou** chute(A) ≤ chute(base) et exactitude_B ≥ base − 2 points.
  → famille c **réussie** si au moins un bras mémoire satisfait ce critère.

### 5. Coût

Secondes par pas d'entraînement (médiane sur 30 pas, après 5 pas de chauffe),
pic RSS du processus (`ru_maxrss`), nombre de paramètres entraînables. Un CSV par bras.

### 6. Verdict global (règle écrite d'avance)

- **réussi** : familles (a) ET (b) réussies, ET (c) réussie.
- **partiel** : une seule de (a)/(b) réussie, ET (c) réussie ou non dégradée
  (chute ≤ base + 0.02) ; ou (a)+(b) réussies mais (c) dégradée.
- **échoue** : (a) et (b) échouent, ou la mémoire dégrade le bpc de plus de 0.02
  sans gain de rappel long.

### 7. Tests unitaires obligatoires

- la mémoire Titans se met bien à jour (écriture → lecture), la décroissance réduit la trace,
  le momentum change la trajectoire ;
- le TTT ne lit jamais le futur (perturber les tokens ≥ p ne change pas les sorties < p) ;
- formes de tenseurs correctes, gradient qui atteint tous les paramètres,
  indépendance entre éléments du batch.

Le nombre de tests qui passent est reporté dans `docs/RESULTATS.md`.

### 8. Addendum du 2026-12-14 (écrit avant la dernière série de runs)

Deux ajustements, sans toucher aux seuils des critères :

1. **Budget de pas** : langue 600 pas (au lieu de 400), rappel associatif
   1200 pas. À 400 pas les bras étaient sous-entraînés et les écarts noyés
   dans le bruit d'initialisation. Le budget reste **identique entre les bras**,
   ce qui est la condition qui compte pour la comparaison.
2. **Perte d'étayage supprimée** dans le rappel associatif : la variante
   « prédire la valeur juste après la clé » n'est pas apprenable (valeurs
   tirées au hasard), elle n'apportait que du bruit. La perte ne porte que sur
   les positions de requête, comme écrit en section 4a.
3. Les 8 paires × 48 valeurs de la section 4a sont conservées telles quelles.

Les seuils (15 / 25 points, 0,02 bpc, 3 points de rappel, 0,02 bpc de chute)
sont inchangés et ont été fixés avant tout run.
