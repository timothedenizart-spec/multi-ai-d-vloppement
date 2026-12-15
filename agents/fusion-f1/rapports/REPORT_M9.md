# M9 — Replication de la normalisation dans le modele joint

Graine 1 et 2 neuves, temoin joint **relance** sur les memes graines (pas repris de M8).
Langue : 1 800 pas, bpc validation et test, top-1. B rappel : 1 800 pas, exactitude sur 400 exemples
(graine 4242). Cout de la brique : +96 parametres (79 737 -> 79 833).

Critere ecrit d'avance : retenu si la bpc **test** baisse sur 3 graines sur 3, ou sur 2 graines sur 3
avec un ecart moyen superieur a 0,05.

Commande : `python3 -m pulse.m9`, log `runs/m9.log`, donnees `runs/m9.json`.

## 1. Langue, par graine

| graine | bras | bpc validation | bpc test | top-1 test | ecart bpc test | secondes |
|---|---|---|---|---|---|---|
| 1 | joint | 2,1827 | 2,5078 | 0,3477 | — | 204,0 |
| 1 | joint + norme | **2,0513** | **2,3592** | **0,3680** | **-0,1486** | 182,7 |
| 2 | joint | 2,2012 | 2,5202 | 0,3453 | — | 177,2 |
| 2 | joint + norme | **2,0651** | **2,3552** | **0,3723** | **-0,1650** | 180,2 |
| 0 | joint | 2,1969 | 2,5415 | 0,3400 | — | 159,5 |
| 0 | joint + norme | **2,0531** | **2,3498** | **0,3705** | **-0,1917** | 164,5 |

Moyennes des trois graines : bpc test 2,5232 -> 2,3547, soit **-0,1685** ; bpc validation
2,1936 -> 2,0565, soit **-0,1371** ; top-1 test 0,3443 -> 0,3703, soit **+0,026**.

La baisse est grande et de meme signe sur les trois graines : -0,192 / -0,149 / -0,165 de bpc test,
moyenne -0,1685, tres au-dessus du seuil de 0,05. La baisse touche aussi la validation (3/3).

## 2. B rappel, par graine

| graine | joint | joint + norme | ecart |
|---|---|---|---|
| 0 (M8) | 0,5125 | 0,5275 | +0,0150 |
| 1 | 0,4975 | 0,4875 | -0,0100 |
| 2 | 0,5100 | **0,0575** | **-0,4525** |
| moyenne | 0,507 | 0,358 | **-0,149** |

Sur B rappel, la normalisation **n'est pas un gain** : elle gagne sur la graine 0, perd un peu sur la
graine 1, et **s'effondre a la chance sur la graine 2** (0,0575 contre une chance de 0,0625 : le
modele n'apprend rien du tout sur cette graine). Ce n'est pas une perte marginale, c'est un echec
d'apprentissage.

## 3. Verdict

- **Langue : retenue.** La bpc test baisse sur **3 graines sur 3** (-0,192 / -0,149 / -0,165),
  moyenne **-0,1685**, avec un top-1 test qui monte de 0,3443 a 0,3703 (+0,026). Le critere est
  rempli par sa premiere branche, sans avoir besoin de la seconde (ecart moyen > 0,05).
  Le gain n'est pas un artefact de graine, et il n'est pas propre a la validation : c'est la bpc
  test qui baisse, sur les trois graines.
- **B rappel : non retenue.** 1 gain, 1 perte faible, 1 effondrement a la chance (0,0575). Moyenne
  -0,149. La brique **fragilise** l'apprentissage des taches sequentielles sur certaines graines.

**Conclusion pour l'architecture finale** : la normalisation avant la lecture est une brique a
retenir **pour la langue**, avec +96 parametres et un gain reproductible de 0,15 bpc de test ; elle
ne doit pas etre generalisee telle quelle aux taches a reponse courte sans un garde-fou, parce
qu'elle peut bloquer l'apprentissage (graine 2 de B rappel, 0,0575 = chance).

## 4. Ce que je n'ai pas mesure

- Trois graines seulement. Le curriculum a 8 taches avec la normalisation n'est pas mesure, et
  l'effet sur D, E, G, H est inconnu.
- Les ecarts par graine sur B ne sont pas expliques (pas de courbe de perte, pas de sonde).
- Pourquoi la graine 2 de B s'effondre : pas d'analyse (pas de courbe de perte, pas de sonde).
  C'est un fait mesure, pas une explication.
- Aucun autre emplacement de la normalisation (apres la tete, avant l'etat, par dimension) : une
  seule forme testee, la LayerNorm entre l'etat et la lecture liee.
