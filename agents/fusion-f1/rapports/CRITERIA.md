# CRITERES ECRITS AVANT LES RUNS — P.U.L.S.E. fusion

Tous les chiffres ci-dessous viennent des commandes de `pulse/` et des logs `runs/*.json`.
3 graines partout : 0, 1, 2. Ecarts apparies donnes graine par graine.

## Regles de mesure communes

- Corpus langue : 3 textes Gutenberg francais, ~1,7 M caracteres, split 90/5/5 par lignes,
  BPE appris sur le train seul, vocabulaire 1024 merges + alphabet.
- Unite de cout : bpc = bits par caractere (cross-entropy des tokens BPE / longueur en caracteres
  du texte couvert). Meme corpus, meme split, meme budget de pas pour toutes les cellules d'un bras.
- Score de tache = exactitude du token de reponse sur l'ensemble de sonde (non vu), 0 a 1.
- Retention d'une tache = son score mesure APRES l'entrainement des taches suivantes.
- Prix mesures chez moi : parametres (somme exacte), secondes par pas (moyenne sur les pas de train),
  memoire = octets du tampon de rejeu + etat memoire alloue (calcule, pas estime).
- Un seul run a la fois. Plafond 20 min par run.

## Etape 1 — socle + adaptateur

Bras : `base` (socle seul) et `adapter` (socle + MLP sans etat 96->56->96). 3 graines, meme budget.
- Critere de succes : gain de l'adaptateur >= 0,05 bpc sur la validation, et signe positif sur 3/3 graines.
- Si le critere echoue : arret de l'etape d'integration et rapport de l'echec.

## Etape 2 — + Titans + rejeu

Suite de 3 taches : A langue -> B rappel associatif -> C comptage.
- Rappel a d=1000 : sonde de rappel associatif avec 1000 paires, 200 requetes.
  Critere : memoire Titans > socle seul d'au moins 15 points.
- Oubli de la 1re tache : bpc de A apres B et C, moins bpc de A a la fin de sa propre phase.
  Critere : oubli < 0,15 bpc avec rejeu (et on mesure sans rejeu pour le contraste).
- Critere de succes de l'etape : les deux criteres tiennent sur 3/3 graines.

## Etape 3 — + croissance, etiquettes, phase 2, routeur (suite de 8 taches)

- Critere : retention moyenne des 8 taches > 0,94, et aucune tache sous 0,85, 3/3 graines.
- Sous-mesures : nombre de neurones ajoutes, part des poids modifies en phase 2,
  exactitude du routeur a 256 et 1024 exemples non etiquetes.
- Verdict partiel si la moyenne tient mais qu'une tache tombe sous 0,85.

## Etape 4 — QUESTION CROISEE (etiquettes seules / rejeu seul / les deux)

Suite de 3 taches, mesure sur la tache INTERMEDIAIRE (B), 3 graines, 3 bras.
- Critere principal : etiquettes seules RETENUES comme substitut du rejeu si
  |retention_B(etiquettes seules) - retention_B(les deux)| <= 0,02
  ET cout en secondes par pas inferieur a celui des deux ensemble.
- Critere secondaire : on rapporte aussi la retention de A et de C pour les 3 bras.

## Etape 5 — modele fusionne complet contre socle nu

Meme budget, 3 graines. Mesures : bpc val et test, top-1 par position (4 positions),
teacher exact 4/4 sur 200 segments tenus a l'ecart, grille B, retention des 3 taches,
secondes par pas, parametres, memoire.
- Critere de succes : le fusionne doit battre le socle nu sur au moins 2 des 3 mesures
  (bpc val, top-1 4 positions, retention) sur 3/3 graines, sinon verdict partiel/echoue.
- Limite a mesurer explicitement : teacher exact sur segments tenus a l'ecart, socle nu ET fusionne.
