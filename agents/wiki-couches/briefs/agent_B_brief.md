# Brief agent B — boucle 5 pages x 200 passes, rollback, retention, generation

Branche : `freebuff/wiki-couches` — dossier `agents/wiki-couches/`.
Statut : code ecrit dans `src/train_page.py`, `src/loop.py`, `src/run_wiki.py`.
Aucun run lourd n'a ete lance.

## Ce qu'il possede

- `src/train_page.py` :
  - `passages_from_ids(ids, 128)` : decoupe la page en passages de 128 jetons BPE.
  - `train_on_passages(model, passages, epochs=200, lr=1e-4)` : **convention fixee : « 200 fois » =
    200 epoques sur les passages de la page** (une epoque = un passage sur chaque passage,
    ordre melange, AdamW, clip 1,0). Le nombre de passages est mesure et journalise.
  - `evaluate_passages` : perte avant/apres la page.
  - `save_state` / `restore_state` : sauvegarde versionnee + rollback verifie identique au bit
    (sha256 de l'etat).
- `src/loop.py` :
  - `run_cycle` : question -> reponse directe + confiance -> si `search` -> requete -> recherche ->
    selection de pages nouvelles une a une -> 200 epoques par page -> retention avant/apres ->
    generation finale.
  - S'arrete proprement (`blocked_not_enough_pages`, `blocked_wikipedia_unreachable`) si moins de
    5 pages differentes sont trouvees ou si l'API est injoignable sans cache.
  - Journal JSONL par cycle et reprise (etat sauvegarde apres chaque page).
- `src/run_wiki.py` : point d'entree ; preflight bloquant (questions de test, poids v6) ; ecrit
  `wiki-work/wiki_blocked.json` et sort en code 3 si un prerequis manque.

## Travail attendu de l'agent B

1. Fournir / valider le jeu de questions de test (`wiki-work/questions.csv`, colonne `question`).
2. Mesurer : temps par requete, par selection, par page (200 epoques), par cycle complet 5 pages ;
   pic RSS ; retention avant/apres sur val_full, test40, test large, test externe.
3. Comparer reponse sans Wikipedia (modele seul) vs avec la boucle ; effet de chaque page
   (perte avant/apres) ; verifier 5 pages exactement, sans doublon.
4. Tester le rollback sur un cas degrade (etat restaure identique au bit).
5. Executer avec `python src/run_wiki.py --questions <chemin> --seeds 0` (--epochs 200 --pages 5
   par defaut ; graines 0,1,2 si on compare des architectures).

## Interdits

- Pas de poids ni de corpus brut dans le commit ; pas de chiffres sans commande executee.
- Un seul entrainement lourd a la fois ; garde 5,80 Go ; 1 thread.
