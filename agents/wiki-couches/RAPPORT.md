# Wikipedia a la demande — etat du chantier (en preparation)

Date : 18 decembre 2026. Branche : `freebuff/wiki-couches` (creee depuis
`origin/freebuff/axone-couche`, commit `ce25a71`). Dossier : `agents/wiki-couches/`.

**Aucun entrainement lourd n'a ete lance et aucun chiffre n'est encore mesure.**
Ce rapport decrit ce qui est code, ce qui est teste (tests unitaires sans reseau)
et ce qui manque avant le premier run.

## 1. Ce qui est code

| fichier | contenu |
|---|---|
| `src/ignorance.py` | couche « je ne sais pas » : confiance (moyenne -log p(top1), entropie, max prob), seuil, calibration, taux de declenchement a tort et taux d'oubli |
| `src/wiki_api.py` | requete (mots-cles sans mots vides), client API MediaWiki fr (recherche + resume REST), cache local avec URL, date, sha256, selection de la meilleure page (score 0,6 titre + 0,4 resume) |
| `src/train_page.py` | decoupage en passages de 128 jetons BPE, 200 epoques par page, perte avant/apres, versionnage + rollback verifie au bit (sha256 de l'etat) |
| `src/loop.py` | cycle complet : question -> reponse directe + confiance -> si « je ne sais pas » -> recherche -> 5 pages nouvelles maximum, 200 epoques chacune -> retention avant/apres -> generation finale ; journal JSONL et reprise |
| `src/run_wiki.py` | point d'entree avec preflight bloquant (fichier de questions, poids v6, aucun autre entrainement actif) |
| `src/common.py`, `src/model_v6.py` | chemins, chargement du tokenizer, du corpus, des poids v6 (d) (socle + pont MLP dense 384), evaluation des bancs |
| `src/../vendor/socle_e1/pulse/` | socle P.U.L.S.E. copie de `freebuff/axone-couche` |
| `tests/test_wiki_couches.py` | 6 tests unitaires sans reseau et sans calcul lourd |
| `chain_wikipedia.py`, `launch_chain_wikipedia_detached.ps1` | second script d'attente detache : attend la fin complete de la chaine AXONE puis lance Wikipedia |
| `briefs/agent_A_brief.md`, `briefs/agent_B_brief.md`, `briefs/agent_C_brief.md` | briefs des agents A, B, C du plan |

## 2. Choix fixes et documentes

- **« 200 fois » = 200 epoques sur les passages de la page** (une epoque = un pas de gradient
  par passage de 128 jetons, ordre melange, AdamW lr 1e-4, clip 1,0). Le nombre de passages
  depend de la longueur de la page et est journalise.
- **Cache Wikipedia** : d'abord le cache local, sinon l'API. Chaque entree garde l'URL, la date
  et le sha256 du texte ; seul le resume (extrait court) est stocke, pas la page entiere.
- **5 pages differentes** : la selection exclut les titres deja vus ; si moins de 5 pages
  nouvelles sont trouvees, le cycle s'arrete en statut `blocked_not_enough_pages` au lieu de
  repeter une page.
- **Garde-fous** : etat sauvegarde avant la boucle (`state_before.pt`), une version apres chaque
  page (`page_<k>.pt`), rollback verifie identique au bit, retention sur val_full, test40,
  test large, test externe avant et apres les 5 pages.

## 3. Ce qui manque avant de lancer (preuves a fournir par Timotee)

1. **Jeu de questions de test** : le plan exige des questions dont la reponse se trouve dans les
   pages recuperees (pour mesurer exactitude / bpc avant-apres Wikipedia), mais aucun jeu n'est
   fourni dans le depot. Attendu : `wiki-work/questions.csv`, colonne `question`.
   Le script `run_wiki.py` et le script d'attente refusent de lancer sans ce fichier et
   ecrivent un etat `blocked_missing_prerequisites`.
2. **Jeu etiquete « sait / ne sait pas »** pour calibrer le seuil de la couche « je ne sais pas » :
   a construire a partir des questions et des reponses de reference (agent A).
3. **Ordre du plan** : Wikipedia vient apres AXONE like/dislike + distillation + verification
   (`agents/axone-boucle`, `distillation-feedback`, `verif-raffinage`), qui n'existent pas
   encore dans le depot. La chaine lancee ici ne fait que les ablations de la couche AXONE
   (`axone_noroute`, `axone_noexp`, `axone_nomain`, `axone_ng2`, `axone_noroutenoexp`).

## 4. Tests executes

Voir `mesures/tests.json` (resultat de `python tests/test_wiki_couches.py`).

## 5. Reste a faire

- Agent A : valider requete et selection sur de vrais retours Wikipedia, calibrer le seuil.
- Agent B : fournir les questions de test, lancer les cycles, mesurer temps, pic RSS, retention,
  perte par page, generation avant/apres.
- Agent C : verification independante a l'aveugle sur une branche `freebuff/wiki-verif`.
- Push : rien n'a ete pousse.
