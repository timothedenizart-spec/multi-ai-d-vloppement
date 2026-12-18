# Brief agent A — couches manquantes (detection d'ignorance, requete Wikipedia, selection de page)

Branche : `freebuff/wiki-couches` — dossier `agents/wiki-couches/`.
Statut : code ecrit dans `src/ignorance.py`, `src/wiki_api.py`, tests dans `tests/test_wiki_couches.py`.
Aucun chiffre publie tant que rien n'a tourne sur le vrai modele.

## Ce qu'il possede

- `src/ignorance.py` : **couche « je ne sais pas »**.
  - `confidence_features(logits)` calcule moyenne de -log p(top1), entropie, max prob.
  - `IgnoranceGate.decide(features)` repond `answer` (il sait) ou `search` (il ne sait pas) selon un seuil.
  - `IgnoranceGate.calibrate(known, unknown)` fixe le seuil sur exemples etiquetes.
  - `rate_errors(gate, labeled)` mesure : `false_trigger_rate` (il savait mais cherche) et
    `missed_rate` (il ne savait pas mais repond).
- `src/wiki_api.py` : **couche requete + selection de page**.
  - `build_query(question)` : mots-cles (sans mots vides FR/EN), 8 termes max.
  - `WikipediaClient(cache_dir, lang)` : cache d'abord, sinon API MediaWiki
    (`action=query&list=search`) et resume REST (`/api/rest_v1/page/summary/...`).
    Chaque entree garde URL, date (`fetched_at`), `sha256` du texte, taille.
  - `rank_and_select(question, results, summary_fn, exclude_titles)` : classe les candidats par
    recouvrement mots-cles (0,6 titre + 0,4 resume), saute deja vues, journalise score et raison.

## Travail attendu de l'agent A

1. Verifier `build_query` et la selection sur de vrais retours Wikipedia (fr et en), sans gros calcul.
2. Construire un petit jeu etiquete « le modele sait / ne sait pas » (question + reponse de
   reference venant des pages) pour calibrer le seuil ; le plan n'en fournit pas : a creer.
3. Mesurer temps d'une requete (cache vs reseau), d'une selection ; journal clair.
4. Ne modifier ni `src/loop.py` ni `src/train_page.py` sans accord avec l'agent B.

## Interdits

- Pas de poids, pas de pages Wikipedia entieres dans le commit (extrait court seulement).
- Pas de chiffres inventes ; pas de lancement d'entrainement lourd (un seul a la fois sur le PC).
- Garde 5,80 Go, 1 thread, Python 3.12 CPU.
