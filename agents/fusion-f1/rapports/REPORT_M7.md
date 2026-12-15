# M7 — Les trois differences entre la sonde (1,000) et la tete re-injectee (0,495)

F parite, graine 0, sonde 400 exemples (graine 4242). Reference : sonde hors modele 48 -> 32 -> 2
sorties, 1 500 pas Adam lr 0,02, sur etat mis en cache => **1,000** (M5).
Commandes : `python3 -m pulse.m7` (bras A-D), `python3 -m pulse.m7b` (bras E-H),
donnees `runs/m7.json` et `runs/m7b.json`.

## Les quatre bras demandes

| bras | reglage | exactitude tete | parametres de tete |
|---|---|---|---|
| A | **2 sorties**, 900 pas, lr 1e-2, socle gele apres 900 | 0,495 | 1 634 |
| B | **1 500 pas, lr 0,02**, 2 sorties, socle gele apres 900 | 0,495 | 1 634 |
| C | **socle gele apres 1 800 pas**, 1 500 pas, lr 0,02 | 0,495 | 1 634 |
| D | controle : 1 141 sorties, 1 500 pas, lr 0,02 | 0,495 | 41 201 |

Aucune des trois differences ne change quoi que ce soit : **0,495 partout**, exactement le score de
la lecture jointe. Ce resultat identique m'a mis sur la piste : une valeur qui ne bouge pas d'un
millieme quand trois conditions changent n'est pas un effet de ces conditions.

## La quatrieme difference, trouvee et testee

La sonde de M5 standardisait ses entrees (moyenne et ecart-type par dimension, calcules sur les
etats d'entrainement). Ma tete ne le faisait pas. Meme tete a 2 sorties, tout le reste identique :

| bras | reglage | exactitude tete | parametres |
|---|---|---|---|
| E | 1 800 pas de socle, 1 500 pas de tete, lr 0,02, **standardise** | **1,000** | 1 634 |
| F | 1 800 pas de socle, 900 pas de tete, lr 1e-2, **standardise** | **1,000** | 1 634 |
| G | 900 pas de socle, 1 500 pas de tete, lr 0,02, **standardise** | **1,000** | 1 634 |
| H | controle : 1 800 pas de socle, 1 500 pas, lr 0,02, **non standardise** | 0,495 | 1 634 |

Les trois bras standardises atteignent 1,000 avec **1 634 parametres**, et le controle non
standardise retombe a 0,495. La seule difference entre E et H est la normalisation des entrees.

## La phrase qui tranche

**La sonde a 1,000 n'etait pas un artefact de protocole : l'information etait vraiment exploitable,
et la tete etait mal reglee sur un seul point, la normalisation de ses entrees.** Ni la dimension de
sortie (1 141 ou 2), ni le nombre de pas (900 ou 1 500), ni le moment du gel (900 ou 1 800) ne
changent le resultat ; la standardisation, elle, fait passer de 0,495 a 1,000.

## Consequence sur la piece M6, a dire sans arrondir

Le verdict negatif de M6 sur le decouplage (B -0,010, C -0,1225, langue -0,0029 et +0,083 bpc) a ete
obtenu avec des tetes **non standardisees**. Vues les mesures ci-dessus, ce reglage est
vraisemblablement la cause de l'echec, mais **je ne l'ai pas re-teste** : le decouplage n'est donc
ni retenu ni definitivement rejete, il est a refaire avec une normalisation entre l'etat et la tete.

Ce que la mesure ajoute a l'architecture finale, en une ligne : **la lecture doit etre normalisee
avant d'etre entrainee**. Un etat recurrent brut est mal conditionne pour une petite tete ; c'est
un detail de 1 634 parametres qui vaut +50 points sur cette tache, et il manquait dans toutes mes
mesures precedentes.

## Ce que je n'ai pas mesure

- Aucune graine autre que 0, sur aucune des deux series.
- La tete a 1 141 sorties **standardisee** : non testee (le controle D est non standardise).
- Le decouplage sur B, C et la langue refait avec des tetes standardisees : non fait, c'est la suite.
- La normalisation dans le modele joint (une couche de normalisation avant la sortie liee) : non
  testee, alors que c'est probablement la version la plus utile pour l'architecture.
