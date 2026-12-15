# M8 — Decouplage avec tetes standardisees, et normalisation dans le modele joint

Graine 0, sonde 400 exemples (graine 4242). Temoin joint = chiffres de M6 (meme graine, meme
budget 1 800 pas). Commandes : `python3 -m pulse.m8`, log `runs/m8.log`, donnees `runs/m8.json`.

## 1. Decouplage avec tete standardisee (900 pas joints + 900 pas de tete)

| tache | joint (temoin M6) | decouple sans std (M6) | decouple **avec std** | ecart vs joint | parametres | secondes |
|---|---|---|---|---|---|---|
| B rappel | 0,5125 | 0,5025 | **0,5200** | **+0,0075** | 120 674 | 10,9 |
| C comptage | 0,6500 | 0,5275 | **0,5875** | **-0,0625** | 120 674 | 9,3 |
| langue (top-1) | 0,3779 | 0,3750 | 0,3756 | -0,0023 | 120 674 | 146,3 |
| langue (bpc) | 2,1969 | 2,2798 | 2,2672 | +0,070 (pire) | | |

La standardisation **ameliore nettement le decouplage** (B +0,0175 et C +0,0600 contre la version
non standardisee de M6) : le verdict negatif de M6 venait bien du reglage de la tete, comme la
mesure M7 le laissait penser. Mais meme corrige, le decouplage **ne gagne pas** : +0,0075 sur B
(dans le bruit d'une graine), -0,0625 sur C, -0,0023 de top-1 et +0,070 de bpc sur la langue.
Il coute +40 937 parametres (+51 %) dans tous les cas.

**Verdict : decouplage non retenu, meme avec tetes standardisees.** Il perd sur deux taches sur
trois, et son seul gain est trop petit pour compter avec une seule graine.

## 2. Normalisation dans le modele joint (une seule couche, entrainee avec le reste)

Une couche LayerNorm entre l'etat cache et la lecture liee : logits = LN(H) W2^T E^T.
Rien n'est gele, rien n'est separe. Cout : **+96 parametres** (2 x 48).

| tache | joint (temoin) | joint + normalisation | ecart | parametres | secondes |
|---|---|---|---|---|---|
| B rappel | 0,5125 | **0,5275** | **+0,0150** | 79 833 | 14,4 |
| C comptage | 0,6500 | 0,6425 | -0,0075 | 79 833 | 14,9 |
| langue (top-1) | 0,3779 | **0,4123** | **+0,0344** | 79 833 | 167,8 |
| langue (bpc) | 2,1969 | **2,0531** | **-0,1438 (meilleur)** | | |

**Verdict : retenue.** Elle gagne sur deux taches sur trois (B +0,015, langue +0,034 et -0,144 bpc),
perd 0,0075 sur C, et coute 96 parametres, soit +0,12 % du modele. Le cout en temps est dans le
bruit (14,4 s contre 12,3 s pour B, mesure unique).

A noter : **2,053 bpc de validation** est le meilleur chiffre de toute la soiree, sous les 2,133 du
brief d'origine et sous mes 2,197 de la meme architecture sans la couche.

## 3. Ce que ces deux mesures disent ensemble

- La normalisation de la lecture est le bon levier : elle paie dans le modele joint (+0,015, +0,034,
  -0,144 bpc) et elle est la seule chose qui ait jamais fait passer une tete de 0,495 a 1,000.
- Le decouplage (deux phases, socle gele) reste inutile : la normalisation lui redonne vie, mais pas
  assez pour battre l'entrainement joint. Ce qui compte n'est pas de separer l'entrainement, c'est
  de normaliser l'entree de la lecture.
- Le cout est presque nul : 96 parametres, aucune phase supplementaire, aucune copie de modele.

## 4. Ce que je n'ai pas mesure

- Une seule graine partout. L'ecart de +0,015 sur B est du niveau du bruit entre graines observe
  ailleurs (0,0165 d'ecart-type sur cette tache) : je ne le tiens pas pour acquis. Le gain sur la
  langue (+0,034 de top-1, -0,144 bpc) est plus solide, mais non replique.
- Le temoin joint est repris de M6 (meme graine et meme budget) et non relance ici.
- La normalisation avec d'autres formes (sans parametres appris, ou normalisation par dimension
  comme la sonde) : non testee ; ici c'est une LayerNorm classique avec gain et biais.
- L'effet sur les 4 autres taches (D, E, G, H) et sur le curriculum a 8 taches : non mesure.
- La combinaison normalisation + croissance + etiquettes de la fusion : non testee.
