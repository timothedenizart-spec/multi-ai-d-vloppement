# Passe 2 — protocole (corpus naturel, 4000 pas, 3 graines)

Seuils : `docs/CRITERIA_ROUND2.md` (écrits avant tout run de cette passe).

## Corpus : français naturel, domaine public

- Source : **Project Gutenberg**, textes français du domaine public, téléchargés par
  `experiments/fetch_corpus.py` (curl vers `https://www.gutenberg.org/cache/epub/{id}/pg{id}.txt`).
  L'API Gutendex est protégée par un contrôle anti-robot, donc la liste des identifiants
  est fixée dans le script et chaque fichier est **vérifié** (taille > 150 000 caractères
  et présence de marqueurs français) avant d'être gardé.
- 9 livres retenus sur 28 identifiants essayés : Les Misérables tomes I-V (17489-17493),
  Le Comte de Monte-Cristo I-III (17989-17991), Candide (4650).
- Nettoyage : en-tête et pied de page Gutenberg retirés (`*** START/END OF ...`).
- Splits **par livre**, aucun chevauchement :
  - `val` = premier livre (17489, Les Misérables I) — 0,66 M caractères
  - `test` = deuxième livre (17490, Les Misérables II) — 0,58 M caractères
  - `train` = les 7 autres — 4,69 M caractères
  - total : **5 926 705 caractères** (≥ 5 M exigés)
- Reproductibilité : `data/corpus/MANIFEST.json` contient pour chaque livre l'URL, la
  taille et le SHA-256 du fichier brut. `python3 -m experiments.fetch_corpus --offline`
  reconstruit les splits depuis les fichiers déjà présents.
- Tokenizer : BPE maison, 256 fusions, vocabulaire 512, entraîné sur `train` seulement.
  Ratio tokens/caractère mesuré : 0,4850 (train), 0,4836 (val), 0,4880 (test).

## Modèle (réduit pour tenir le plafond de 20 min par run)

| composant | passe 1 | passe 2 |
|---|---|---|
| embedding | 96 | **64** |
| GRU | 160 | **96** |
| longueur de séquence | 96 | 96 |
| vocabulaire | 512 | 512 |
| pas | 400 | **4000** |

Paramètres : `base` 129 088 ; `placebo` 139 992 ; `read4` 139 996. Le placebo est
apparié automatiquement au nombre de paramètres de `read4` (écart 4 paramètres, soit
0,003 %) : même budget, MLP sans état ni constante de temps.

## Tâche de décision (refaite)

Aucune tête n'est entraînée — seulement des comparaisons de vraisemblance, donc aucun
risque de blocage à l'apprentissage.

1. **Deux continuations** : contexte de 48 tokens, continuation vraie (suite réelle) et
   fausse (même position dans une autre fenêtre du livre de validation), 16 tokens
   chacune. Exactitude = part des cas où la vraie continuation a la perte moyenne par
   token la plus basse. Hasard = 0,500.
2. **Rappel différé** : le token en tête de fenêtre sert de mot-clé, puis à une distance
   de 50 à 300 tokens le modèle doit préférer ce mot-clé parmi 4 candidats (la cible +
   3 tokens fréquents du corpus, ordre mélangé). Exactitude sur 300 exemples. Hasard = 0,250.

Robustesse : mesure (1) refaite avec bruit 15 % sur les tokens du contexte, troncature
du début 30 %, contexte court (24 tokens) et contexte long (96 tokens).

## Ce qui a changé depuis la passe 1, et pourquoi

- Corpus synthétique → naturel : une BPC sur du texte généré par gabarits ne dit rien
  du langage réel.
- 400 → 4000 pas : la perte baissait encore au pas 400.
- Tête de décision → comparaison de vraisemblance : la tête restait à 0,500.
- 6 bras → 3 bras (base, placebo, read4) : seul le couple `read4` / `placebo` tranche.
- 1 graine → 3 graines : un gain plus petit que l'écart entre graines n'est pas un gain.
