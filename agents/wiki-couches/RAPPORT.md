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
| `src/build_prereqs.py` | construit `questions.csv` (24 questions verifiees via l'API) et `sait_pas_sait.csv` (etiquettes mesurees sur le modele v6) |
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

## 3. Prerequis construits (18 decembre)

- **`wiki-work/questions.csv`** : 24 questions francaises verifiees via l'API Wikipedia fr.
  Colonnes : `question`, `expected_answer`, `page_title`, `page_url`, `page_sha256`,
  `fetched_at`, `expected_in_page`, `from_cache`, `chars_extract`. Chaque reponse attendue
  est verifiee presente dans le resume de la page (extrait court, pas la page entiere).
  Copie dans `assets/wiki_prereqs/questions.csv`.
- **`wiki-work/sait_pas_sait.csv`** : **48 lignes equilibrees (24 `sait`, 24 `ne_sait_pas`)**, etiquetees par une mesure reelle du modele v6 (d) graine 0
  (generation gloutonne, 1 thread, 20 s au total) :
  - 24 questions Wikipedia -> 0 `sait`, 24 `ne_sait_pas` (le petit modele ne repond a
    aucune des 24 questions ; ses reponses sont journalisees dans `model_answer`) ;
  - 24 exemples `sait` mesures depuis le corpus d'entrainement (debut de phrase de
    `val.txt` / `train.txt`, mot suivant attendu retrouve dans la generation gloutonne ;
    colonne `source` = `corpus_val` ou `corpus_train`).
  Copie dans `assets/wiki_prereqs/sait_pas_sait.csv`.
- Generateur : `src/build_prereqs.py` (relance reproductible, cache dans `wiki-work/cache/`).

Reste non fourni par le plan : rien de bloquant pour `run_wiki.py` (questions presentes).
L'ordre du plan est respecte : Wikipedia attend la chaine AXONE (`chain_axone`), et la boucle
AXONE complete est preparee dans `agents/axone-boucle/` (branche `freebuff/axone-boucle`).

## 4. Tests executes

Voir `mesures/tests.json` (resultat de `python tests/test_wiki_couches.py`).

## 5. Reste a faire

- Agent A : valider requete et selection sur de vrais retours Wikipedia, calibrer le seuil.
- Agent B : fournir les questions de test, lancer les cycles, mesurer temps, pic RSS, retention,
  perte par page, generation avant/apres.
- Agent C : verification independante a l'aveugle sur une branche `freebuff/wiki-verif`.
- Push : rien n'a ete pousse.


## 6. Diagnostic et correction (20 decembre 2026, branche `freebuff/wiki-couches`)

### 6.1 Cause des 23 `answered_without_wiki` (mesuree)

- Portail d'ignorance : dans `run_20261220_031012`, q002 a q024 ont
  `mean_neg_logprob` 0,233 a 0,244, sous le seuil 1,5, donc decision `answer`
  sans recherche (1 seul appel de recherche dans tout le run, pour q001).
- Modele v6 frais sur les 24 questions normalisees (32 jetons, `src/diag_gate.py`,
  `mesures/diag_gate_fresh.json`) : 1,956 a 1,965, 24/24 `search`.
  Cause : le modele etait charge une fois par graine et l'entrainement de q001
  n'etait jamais defait ; les questions suivantes voyaient un modele surappris
  et tres confiant.
- Defaut secondaire : `passages_from_ids` jetait tout passage plus court que 128
  jetons. Sur q001, 5 resumes recus, 1 retenu, 4 jetes (103, 46, 69, 23 jetons).

### 6.2 Cause de la degradation du bpc sur q001 (mesuree)

Memes donnees (page « Capitale de la France », 488 jetons, 4 passages), graine 0
(`mesures/arms_q001.json`) :

| bras | perte page | val_bpc_full | test_ext_bpc |
|---|---|---|---|
| sans apprentissage | 4,9928 -> 4,9928 | 1,9095 -> 1,9095 | 1,8955 -> 1,8955 |
| lr 1e-5 | 4,9928 -> 3,0240 | 1,9095 -> 1,8897 | 1,8955 -> 1,8782 |
| lr 3e-5 | 4,9928 -> 1,3457 | 1,9095 -> 1,9808 | 1,8955 -> 1,9680 |
| lr 1e-4 | 4,9928 -> 0,1641 | 1,9095 -> 2,3759 | 1,8955 -> 2,3500 |

Cause : lr trop fort (surapprentissage), pas la sequence ni l'encodage
(le texte decode est identique au texte normalise ; sans apprentissage, aucun
changement).

### 6.3 Corrections (couche Wikipedia et normalisation seulement)

- `src/loop.py` : lr par defaut 1e-5 ; restauration de l'etat de reference en
  fin de cycle ; on termine avec les pages trouvees si au moins 1.
- `src/train_page.py` : dernier passage conserve (au moins 3 jetons).
- `src/wiki_api.py` : nouvelles tentatives sur 429/5xx et reponse non JSON ;
  repli sur une requete plus courte si 0 resultat ; pas de cache vide.
- `src/run_wiki.py` : la garde « autre entrainement lourd » ignore son propre
  shell (parents) ; `--dry-run` ; normalisation des questions.
- `src/common.py` : `normaliser_texte` (alphabet du socle : a-z, espace,
  `'.,!?` + retour ligne, chiffres en mots, accents retires).
- `tests/test_wiki_couches.py` : test des passages mis a jour.

### 6.4 Relance des 24 questions (`run_20261220_after`, lr 1e-5, 200 epoques, 5 pages)

| indicateur | avant (`run_20261220_031012`) | apres (`run_20261220_after`) |
|---|---|---|
| questions `completed` | 1 / 24 | 24 / 24 |
| `answered_without_wiki` | 23 / 24 | 0 / 24 |
| pages retenues | 1 (q001), 4 jetees | 120 (5 par question), 0 jetee |
| val_bpc_full moyen | 1,9095 -> 2,2850 (q001 seul) | 1,9095 -> 1,9118 |
| test_ext_bpc moyen | 1,8955 -> 2,2610 (q001 seul) | 1,8955 -> 1,8994 |
| test40_bpc moyen | non mesure hors q001 | 2,1563 -> 2,1461 |
| test_large_bpc moyen | non mesure hors q001 | 1,9269 -> 1,9238 |

Details par question dans `mesures/run_20261220_after_bilan.json`. Pire cas :
q003, val +0,0251 et test_ext +0,0310. Verdict : reussi pour la couche
Wikipedia (24/24 terminees, 5/5 pages retenues), partiel pour la retention
(bpc moyen legerement degrade). La generation finale reste du texte generique.
Le socle et ses poids n'ont pas ete modifies.


## 7. Vraie boucle : le modele choisit la page (20 decembre 2026)

Fichiers : `src/boucle_modele.py`, `tests/test_boucle_modele.py` (5/5 tests OK).
Run reel `boucle_20261220_q001`, question 1 (« Quelle est la capitale de la
France ? »), graine 0, 1 thread. Regle : 5 pages differentes, chacune apprise
200 epoques sur ses passages (seq 128, lr 1e-5), mesure d'oubli apres chaque
page, etat sauvegarde avant la boucle, rollback verifie bit a bit, generation a
la fin. Le classement de page utilise pour ce run la perte moyenne par jeton
du modele sur la page (perte seule).

### 7.1 Resultats mesures

- statut `completed`, 438 s au total, pic RSS 0,736 Go, rollback bit a bit OK.
- 5 pages distinctes choisies par le modele, dans l'ordre : Liste des pays ayant
  plusieurs capitales, Le Capital, Peine de mort en France, Capitale de la
  France, Liste des capitales du monde.

| page | passages | epochs | pas | temps page | perte page avant -> apres | val_bpc_full apres | test_ext_bpc apres |
|---|---:|---:|---:|---:|---|---:|---:|
| 1 Liste des pays ayant plusieurs capitales | 1 | 200 | 200 | 68,0 s | 3,8425 -> 2,5201 | 1,9116 | 1,8966 |
| 2 Le Capital | 1 | 200 | 200 | 70,1 s | 4,5397 -> 3,0269 | 1,9085 | 1,8928 |
| 3 Peine de mort en France | 1 | 200 | 200 | 76,3 s | 4,7175 -> 3,4758 | 1,9014 | 1,8862 |
| 4 Capitale de la France | 4 | 200 | 800 | 161,5 s | 4,7205 -> 2,8184 | 1,8949 | 1,8827 |
| 5 Liste des capitales du monde | 1 | 200 | 200 | 61,0 s | 5,0000 -> 2,4305 | 1,8954 | 1,8827 |

- Depart : val_bpc_full 1,9095, test40 2,1563, test_large 1,9269, test_ext 1,8955.
- Fin de boucle (apres la 5e page) : val_bpc_full 1,8954, test40 2,1223,
  test_large 1,9064, test_ext 1,8827.
- Reponse generee : `"\nc'est ce que je ne sais pas de la ville, et la veille, et la veille, et la veille"`.

### 7.2 Verdict

**Partiel.** La mecanique reussit : 5/5 pages distinctes choisies par le modele,
200 epoques par page, rollback verifie, oubli mesure apres chaque page, temps et
RSS reels. Mais le choix par la perte seule recompense les pages courtes faciles
(« Liste des pays… » avant « Capitale de la France ») et la reponse generee reste
fausse. Un seul essai (q001) a ete mesure.


## 8. Score combine perte + correspondance et garde memoire dynamique (20 decembre 2026)

### 8.1 Ce qui change

- Choix de page : `score_combine = correspondance - 0,05 * perte_modele`, ou
  `perte_modele` est la perte moyenne par jeton du modele sur la page (nats) et
  `correspondance` la part des mots utiles de la question (normalises, sans mots
  vides) retrouves dans le titre ou le resume. Les deux termes et les deux
  classements (perte seule, combine) sont journalises a chaque tour.
- Garde memoire dynamique (memes constantes que moteur-ram) :
  `garde = min(RAM totale - 3,0 Go, RAM disponible - 1,5 Go, 12,0 Go)`, bridable
  par plan. La valeur retenue est ecrite dans `plan.json`, `summary.json`,
  `result.json` et `trace.jsonl`.

### 8.2 Run `boucle_20261220_combine`, questions q001 a q005, graine 0

Depart commun : val_bpc_full 1,9095, test_ext_bpc 1,8955. 1 thread, 200 epoques
par page, lr 1e-5. Tous : `completed`, 5 pages distinctes, rollback bit a bit OK.

| q | pages choisies (rang combine / rang perte seule) | temps | pic RSS | guard_bytes | val_bpc_full fin | test_ext_bpc fin | reponse generee |
|---|---|---|---:|---:|---:|---:|---:|---|
| q001 | Capitale de la France (1/4), Liste des pays… (1/1), Peine de mort… (1/2), Le Capital (1/1), Liste des capitales… (1/1) | 513 s | 1,135 Go | 10 568 999 168 | 1,8966 | 1,8830 | « c'est ce que je ne sais pas de la ville, et la veille… » |
| q002 | Niger (fleuve) (1/2), Danube (1/2), Mississippi (fleuve) (1/2), Paris (1/1), Tibre (1/1) | 675 s | 1,135 Go | 8 082 743 552 | 1,9105 | 1,9010 | « non, et il se jeta, et le mississippi… » |
| q003 | Mercure (planète) (1/2), Planète (1/3), Vénus (planète) (1/1), Système solaire (1/1), BepiColombo (1/1) | 814 s | 1,138 Go | 4 044 128 512 | 1,9348 | 1,9267 | « monsieur, et la masse de laquelle… » |
| q004 | REV Ocean (1/4), Océan Pacifique (1/1), Océan (1/1), Liste des mers et océans (1/1), Frank Ocean (1/1) | 712 s | 1,141 Go | 9 056 796 928 | 1,9253 | 1,9105 | « monsieur, et il ne s'agit pas de la terre… » |
| q005 | La Joconde (copie du Prado) (1/1), La Joconde (1/1), Base Joconde (1/1), La Joconde nue (1/1), Paul Cézanne (1/1) | 657 s | 1,139 Go | 8 738 365 696 | 1,9240 | 1,9148 | « cleante / cleliantssentir de la ville… » |

Garde : source `dynamic` pour les 5, aucune coupure par la garde
(`killed_by_guard` false), pics RSS par page entre 1,116 et 1,223 Go.
Bras de controle q001 (perte seule, `boucle_20261220_q001`) : 438 s, 0,736 Go,
val 1,8954, test_ext 1,8827, mais « Capitale de la France » 4e page. Avec le
score combine elle passe 1ere (val apres p1 1,8897, test_ext 1,8782).

### 8.3 Verdict

**Partiel.** Le score combine atteint le but sur q001 (Capitale de la France
1ere) et q003 (Mercure 1ere). Il reste naif : la correspondance fait remonter
des pages qui contiennent les mots de la question sans etre la bonne reponse
(Niger (fleuve) avant Paris sur q002, REV Ocean avant Ocean Pacifique sur q004,
La Joconde (copie du Prado) avant La Joconde sur q005). Retention : q001
s'ameliore, q002 a q005 se degradent legerement. Les 5 reponses generees sont
fausses.


## 9. Nouvelle regle de choix de page (porte + tri) et run `boucle_20261220_regle`

Regle dans `src/boucle_modele.py` (`--score regle`, defaut) :

- **Entite cle** (`entite_cle`) : 1) nom propre = mot capitalise de la question brute
  hors premier mot et mots vides (France, Paris, Soleil, Joconde...) ; 2) sinon mot
  utile de la question le plus present dans les titres candidats (groupe nominal
  principal, ex. `ocean` pour q004) ; a egalite, dernier mot utile. Aucune reponse
  attendue n'entre dans ce calcul.
- **Porte** (`porte_entite`) : l'entite cle doit etre en tete du titre (hors article),
  ou dans la premiere phrase du resume. Sont eliminees : page ou l'entite est absente,
  titre dont la tete est un autre mot hors question (`REV Ocean`, `Frank Ocean`,
  `Peine de mort en France`, `Base Joconde`), titre qui qualifie l'entite par une
  parenthese hors question (`La Joconde (copie du musee du Prado)`). Si aucune page ne
  passe la porte, repli explicite journalise sur le classement combine
  (`repli_sans_porte=True`).
- **Tri** : correspondance decroissante (mots de la question dans titre + resume),
  puis perte moyenne du modele sur la page (plus basse = mieux) uniquement a
  correspondance egale.
- **Journal** : chaque entree de page porte `classement_perte_seule`,
  `classement_combine`, `classement_regle`, `elimines` (titre + raison),
  `entite_cle`, `methode_entite_cle`, `repli_sans_porte`, `raison_choix`.
- **Non-triche** : `grep -in "expected|reponse_attendue" src/boucle_modele.py` = 0
  occurrence ; test `test_aucune_reponse_attendue_dans_le_code` OK.

### Critere mesurable (dry-run sur cache reel, 2026-12-20)

| q | entite cle | classement regle | elimines notables | critere |
|---|---|---|---|---|
| q001 | france (nom propre) | Capitale de la France | Peine de mort en France (tete), Le Capital, 2 listes | OK (1er) |
| q002 | paris (nom propre) | Paris | Niger (fleuve), Danube, Mississippi (fleuve), Tibre | OK (Paris devant Niger) |
| q003 | soleil (nom propre) | Mercure (planete), Planete, Venus, Systeme solaire | BepiColombo | OK (1er) |
| q004 | ocean (groupe nominal, 4 titres/5) | Ocean, Ocean Pacifique, Liste des mers et oceans | REV Ocean (tete 'rev'), Frank Ocean (tete 'frank') | OK (Ocean Pacifique 2e, REV elimine) |
| q005 | joconde (nom propre) | La Joconde, La Joconde nue | La Joconde (copie du Prado) (parenthese hors question), Base Joconde (tete), Paul Cezanne | OK (1re devant copie) |

Limite franche : sur q004 la page choisie est `Ocean` (perte 4,5855) devant
`Ocean Pacifique` (4,8068), a correspondance egale 0,333 ; le critere
« Ocean Pacifique devant REV Ocean » est respecte mais le modele ne choisit pas
encore la page Pacifique en premier.

Tests : `python tests/test_boucle_modele.py` = 13/13 OK.

### Run `boucle_20261220_regle` (q006 a q024, meme protocole)

Lance en detache le 2026-12-20 17:56 (`wiki-work/logs/boucle_regle_detached.out.log`),
1 thread, 200 epoques x 5 pages, lr 1e-5, seq 128, garde dynamique, reprise par
checkpoint. Le lanceur attend qu'aucun autre entrainement lourd ne tourne avant
chaque question ; il a attendu le `phase1_train.py` de l'autre chantier avant q010.

Questions terminees au moment de ce rapport (resultats reels dans
`wiki-work/runs/boucle_20261220_regle/seed0/`) :

| q | statut | duree | pic RSS | garde (o) | pages choisies | test_ext bpc apres pages | reponse generee |
|---|---|---|---|---|---|---|---|
| q006 | completed | 522 s | 1,136 Go | 7 950 369 024 | Madrid, Port-d'Espagne, Le Capital, Capital, Liste des capitales du monde | 1,8974 -> 1,8945 -> 1,8918 -> 1,8822 -> 1,8797 | « c'est a dire, et je ne sais pas de la fenetre, et la ville... » |
| q007 | completed | 553 s | 1,121 Go | 7 576 244 480 | Capitale du Japon, Kyoto, Le Capital, Capital, Liste des capitales du monde | 1,8967 -> 1,8908 -> 1,8902 -> 1,8847 -> 1,8842 | « c'est a dire, et je ne sais pas de la ville, et la ville... » |
| q008 | completed | 695 s | 1,144 Go | 7 590 265 088 | Revolution francaise, Revolution francaise de 1848, Commune de Paris (Revolution francaise), Terreur (Revolution francaise), Revolution permanente (parti politique) | 1,8862 -> 1,8887 -> 1,9000 -> 1,9088 -> 1,9159 | « c'est ce que je ne sais pas de la lettre, et la languee... » |
| q009 | completed | 796 s | 1,132 Go | 6 472 339 712 | Element chimique, Nom des elements chimiques, Liste des elements chimiques, B, S | 1,8885 -> 1,9058 -> 1,9104 -> 1,9121 -> 1,9145 | « non, et, et, et, et, et, et... » |

Constat franc :

- Toutes les reponses generees sont fausses (le socle v6 de 605 538 parametres
  repond « je ne sais pas / c'est a dire... » ; la couche ne le corrige pas).
- La porte ne suffit pas a elle seule : une fois la seule page qui passe la porte
  deja vue, aucun autre candidat ne passe et le repli combine choisit des pages
  hors sujet (`Le Capital`, `B`, `S`...). q009 n'a aucune page gagnante : la cle
  `chimique` est refusee comme tete de `Element chimique`, et la requete de
  recherche perd le mot `or` (stopword) donc la page `Or` n'est meme pas candidate.
- Les criteres mesurables q001-q005 sont respectes au dry-run ; le run reel de
  q006-q024 continue en tache de fond (reprise automatique sur `result.json`).
