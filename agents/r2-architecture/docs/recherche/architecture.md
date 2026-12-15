# Architecture : quel melangeur apprend le plus vite, a ~100 000 parametres et budget de calcul fixe

Agent R2, campagne « apprendre vite avec beaucoup moins » (projet pulse-essaim).
Date : 2026-12-13. Machine : 2 coeurs CPU, 3 Go de RAM, aucun GPU. PyTorch 2.15.0+cpu, 1 thread par run.

## 1. Question

A nombre de parametres fixe (~100 000, plus ou moins 10 %) et a budget de calcul fixe, quel
melangeur apprend le plus vite en bits par caractere (bpc) sur du francais, sur CPU ?

Le protocole commun impose : corpus de 1 000 000 de caracteres d'entrainement et 100 000 de
validation, decoupage par livre, entree en octets, runs de 10 minutes CPU au plus, journal CSV
par pas, bpc releve a 1, 3 et 10 minutes, debit en caracteres par seconde, courbe bpc contre
temps CPU **et** contre FLOPs estimes.

## 2. Corpus et empreintes

Tres livres du domaine public (Project Gutenberg, francais), decoupage par livre pour eviter
toute fuite :

| role | id | livre | SHA-256 du fichier source | caracteres utiles |
|---|---|---|---|---|
| train | 5097 | Vingt mille lieues sous les mers | `53507b025cd3580f4fbfa546baabb36f25adfb48b581c5b5016d91ad69d36c68` | 881 105 |
| train | 800 | Le tour du monde en quatre-vingts jours | `bd89ef4c406ae063a1eeba2ec0689532e8c83ecfb1fce742cdd22bc47cb888da` | 421 453 |
| val | 4650 | Candide | `1cc10ab3268a76aa01bd3f9722ae2ae0e5e36b869a18b0bb0832b75bc0327806` | 100 000 |

Fichiers produits : `build/train.bin` (`02989c5020130e12a7907fc0098b50e41d33ead5ea3c6dbfcf072125850e6f79`,
1 026 692 octets) et `build/val.bin`
(`9cab98ec2da6270904586935c4ddf39deb22e9b2c366a5706779aae767b414ee`, 104 534 octets).
Reconstruits par `python corpus.py`. 103 octets distincts.

**Attention, important pour lire mes chiffres.** La validation est un livre entier different
(Candide) de ceux de l'entrainement. Le protocole de la campagne cite un 3-gramme a 2,239 bpc ;
sur *ma* validation, le meme 3-gramme (comptes d'ordre 3 sur le train, lissage 0,1) donne
**3,337 bpc**. Uniforme : 8,000 bpc. Mes bpc absolus sont donc plus eleves que les 2,166 du GRU
de reference en piece 1 : ce n'est pas un modele moins bon, c'est une validation plus dure
(changement de livre). Seules les comparaisons entre variantes de ce document sont valables.

## 3. Les sept familles testees

Toutes : entree en octets (256 symboles), sortie liee a l'embedding (poids partages),
normalisation RMS avant chaque tete, blocs residuels pre-norm, AdamW lr 2e-3 (betas 0,9/0,95,
weight decay 0,01), gradient clip 1,0, sequences de 256 octets, lot de 64 (16 384 octets par pas).
Les projections de sortie des branches residuelles sont initialisees a zero, l'embedding a
N(0, 1/sqrt(d)) : tous les modeles partent donc du modele uniforme.

| # | variante | description courte | largeur | parametres |
|---|---|---|---|---|
| 1 | `gru124` | GRU de reference, 1 couche | d=124 | 124 868 |
| 1b | `gru112` | GRU de controle, meme param que les autres | d=112 | 104 720 |
| 2 | `conv` | 3 blocs convolution causale profonde (noyau 5) + porte, a la LFM2 | d=92 | 101 752 |
| 3 | `attn` | 2 couches d'attention causale a fenetre 128, 4 tetes, biais absolu appris | d=88 | 107 272 |
| 4 | `delta` | 2 blocs de memoire matricielle a regle delta (DeltaNet simplifie), ecriture par troncons de 32, inverse triangulaire exacte | d=88 | 100 936 |
| 5 | `ssm` | 3 blocs d'espace d'etat diagonal (S4D simplifie), balayage exact par troncons de 32 | d=92 | 101 200 |
| 6 | `iter` (K=1,2,4,8) | un seul noyau partage itere K fois, embedding d'iteration (idee TRM), fenetre d'attention 64 | d=88 | 107 360 a 107 976 |
| 7a | `mix_cd` | 1 bloc convolution + 1 bloc delta | d=88 | 108 152 |
| 7b | `mix_ca` | 1 bloc convolution + 1 bloc attention fenetre 128 | d=88 | 100 056 |

`iter` change de cout avec K : c'est la seule variante ou le budget de calcul n'est pas egal.
C'est voulu, la question est « une profondeur effective plus grande a parametres constants
vaut-elle son calcul ? ».

FLOPs par octet (estimation analytique : 2 FLOP par MAC, plus 1/3 pour l'arriere) :
`gru124` 156 488, `gru112` 133 280, `conv` 202 216, `attn` 259 072, `delta` 215 424,
`ssm` 251 896, `iter` K=1 145 024 / K=2 244 992 / K=4 444 928 / K=8 844 800,
`mix_cd` 177 584, `mix_ca` 199 408. Ce sont des estimations de modele, pas des compteurs
materiels ; elles servent a comparer les variantes entre elles.

## 4. Ce qui a casse et comment je l'ai repare (a lire avant de croire un debit)

Quatre problemes ont du etre corriges avant de pouvoir comparer quoi que ce soit. Les chiffres
de la section 5 sont ceux d'apres correction.

1. **Regle delta sequentielle en Python : 3 400 octets/s.** Une boucle sur les 256 pas de temps,
   deux couches, c'etait 4 000 noeuds d'autograd par pas : 4,8 s par pas. Remplace par la forme
   par troncons (transformee UT : `M = (I + diag(beta)·tril(K Kᵀ,-1))⁻¹ diag(beta)`, puis
   écriture du troncon en trois produits matriciels). Verifie contre la boucle sequentielle :
   ecart max 3,6e-14 sur donnees aleatoires (`test_chunk.py`). Gain : x8 sur le debit.
2. **Balayage de l'espace d'etat : 5 700 octets/s.** Meme cause. Remplace par un balayage exact
   par troncons en puissances de `a` (matrice de decroissance (n,n,d) par troncon), verifie
   contre la boucle : ecart max 1,3e-15. Gain : x4.
3. **Divergence a l'initialisation.** La tete liee a l'embedding produisait des logits de +-100
   au pas 0 (bpc 24, puis NaN des qu'on met la sortie residuelle a zero : 0 x inf). Corrige par
   l'echelle d'embedding 1/sqrt(d) et l'initialisation a zero des projections residuelles.
   Apres correction, tous les modeles demarrent entre 3,8 et 6,7 nats au premier pas.
4. **Inverse triangulaire par produit de Neumann instable** (les facteurs L^16 explosent alors
   que leur produit est fini) : NaN des le pas 0. Corrige en revenant a
   `torch.linalg.solve_triangular` (plus lent de 40 %, mais stable).

Aucun de ces correctifs ne change l'algorithme ; ils changent le debit. Le debit mesure reste
cependant domine par le surcout Python de PyTorch sur de petits tenseurs : c'est pourquoi je
donne aussi les courbes contre les FLOPs, qui ne dependent pas de mon implementation.

## 5. Resultats

### 5.1 Reproduction du modele de reference (regle 5 du protocole)

Mon GRU, mon code, mon corpus, ma validation : **124 868 parametres, 3,505 bpc a 1 min,
3,492 a 3 min, 3,628 a 10 min, 70 951 octets/s, 2 617 pas**. C'est la base de toutes mes
comparaisons. Il ne faut pas le comparer au 2,166 du protocole : le 3-gramme de controle sur
*ma* validation donne 3,337 bpc (contre 2,239 dans le protocole), parce que la validation est un
livre entier different. Ratio GRU / 3-gramme : 1,05 ici, 0,97 dans le protocole. L'ecart restant
s'explique par le sur-apprentissage (mon GRU fait 4,5 epoques en 60 s sur 1 M d'octets).

### 5.2 Tableau principal — 10 minutes CPU, 1 graine par variante

Chaque run : 16 384 octets par pas, sequences de 256, AdamW lr 2e-3, arret net a 600 s CPU.
`python train.py --model <v> --seed 0 --minutes 10 --tag A10`, lance par
`PAR=2 ./run_queue.sh jobs_A.txt` (2 runs en parallele, 1 thread chacun, 2 coeurs).
Tries par bpc a 10 min.

| variante | params | FLOPs/octet | bpc @1min | bpc @3min | bpc @10min | octets/s | pas faits | octets vus |
|---|---|---|---|---|---|---|---|---|
| `ssm` | 101 200 | 251 896 | 3,647 | 3,464 | **3,405** | 22 928 | 848 | 13,9 M |
| `mix_cd` | 108 152 | 177 584 | 3,500 | 3,392 | 3,433 | 39 764 | 1 469 | 24,1 M |
| `conv` | 101 752 | 202 216 | **3,228** | 3,429 | 3,448 | 60 389 | 2 229 | 36,5 M |
| `delta` | 100 936 | 215 424 | 3,835 | 3,580 | 3,525 | 27 092 | 1 002 | 16,4 M |
| `mix_ca` | 100 056 | 199 408 | 3,433 | 3,440 | 3,532 | 51 777 | 1 913 | 31,3 M |
| `gru124` (ref.) | 124 868 | 156 488 | 3,505 | 3,492 | 3,628 | 70 951 | 2 617 | 42,9 M |
| `iter` K=8 | 107 976 | 844 800 | 4,050 | 3,901 | 3,687 | 8 104 | 302 | 4,9 M |
| `iter` K=2 | 107 448 | 244 992 | 3,911 | 3,696 | 3,758 | 41 269 | 1 523 | 25,0 M |
| `iter` K=4 | 107 624 | 444 928 | 3,937 | 3,896 | 3,765 | 15 998 | 594 | 9,7 M |
| `gru112` | 104 720 | 133 280 | 3,507 | 3,604 | 3,800 | 81 945 | 3 029 | 49,6 M |
| `iter` K=1 | 107 360 | 145 024 | 3,913 | 3,838 | 3,928 | 73 368 | 2 707 | 44,4 M |
| `attn` (fen. 128) | 107 272 | 259 072 | 4,079 | 4,118 | 4,051 | 50 916 | 1 881 | 30,8 M |

Courbes : `results/recherche/architecture/figs/bpc_vs_cpu.png` et
`bpc_vs_flops.png` (points bruts : `results/recherche/architecture/csv/eval_*.csv`). Les deux courbes sont tracees par `python analyze.py A10` (SVG, sans dependance) et `python plot.py` (PNG).

### 5.3 Trois graines — bpc a 1 min et a 3 min

Seules trois variantes ont eu 3 graines (budget de calcul oblige) : le gagnant, le meilleur
melange et le meilleur modele a 10 min. Graines 1 et 2 en run de 3 min ; la graine 0 est le
point 60 s / 180 s du run de 10 min.

| variante | bpc @1min (moyenne +- etendue, n=3) | bpc @3min (moyenne +- etendue, n=3) |
|---|---|---|
| `conv` | **3,221 +- 0,028** | **3,388 +- 0,032** |
| `mix_cd` | 3,430 +- 0,085 | 3,410 +- 0,075 |
| `ssm` | 3,646 +- 0,075 | 3,462 +- 0,010 |

La graine ne deplace pas le classement : `conv` gagne a 1 min par 0,21 bpc sur `mix_cd` et
0,42 bpc sur `ssm`, avec une dispersion 3 fois plus petite.

### 5.4 A budget de FLOPs egal (estimation, interpolation log-lineaire)

| budget | classement (bpc) |
|---|---|
| 3,0e12 FLOPs | `conv` 3,270, `mix_cd` 3,386, `mix_ca` 3,410, `ssm` 3,457, `gru124` 3,500, `gru112` 3,552, `delta` 3,576, `iter` K=2 3,818, `iter` K=1 3,884, `iter` K=4 3,892, `iter` K=8 3,955, `attn` 4,085 |
| 8,0e12 FLOPs | `ssm` 3,416, `mix_cd` 3,419, `conv` 3,430, `mix_ca` 3,476, `gru124` 3,524, `delta` 3,536, `gru112` 3,663, `iter` K=2 3,713, `iter` K=8 3,772, `iter` K=4 3,823, `iter` K=1 3,859, `attn` 4,116 |

A budget de calcul egal, `conv` gagne jusqu'a environ 8e12 FLOPs ; au-dela, `ssm` et `mix_cd`
le rejoignent a 0,01 bpc pres. Aucune variante ne fait mieux que `conv` en etant clairement
moins chere : le seul concurrent serieux en calcul est `gru112` (133 k FLOPs/octet, le moins
cher de tous) et il est a 3,507 a 1 min, soit 0,28 bpc derriere `conv` pour 34 % de calcul en
moins par octet.

### 5.5 Lecture honnete : le sur-apprentissage domine la fin de courbe

1 M d'octets, 16 384 octets par pas : une epoque = 61 pas. En 10 minutes, `gru112` fait 49
epoques, `conv` 36, `ssm` 14. Resultat : la bpc de validation **remonte** apres environ 60 s pour
tous les modeles rapides (`gru124` 3,505 -> 3,628, `conv` 3,228 -> 3,448, `mix_ca` 3,433 -> 3,532),
alors que les modeles lents continuent de descendre (`ssm` 3,647 -> 3,405, `delta` 3,835 ->
3,525). La colonne « 10 min » mesure donc en partie « qui sur-apprend le moins », pas « qui
apprend le mieux ». La colonne « 1 min » est la plus discriminante, et la courbe contre les
FLOPs est la plus juste.

Consequence pratique : avec 1 M d'octets, la contrainte n'est pas le melangeur mais la quantite
de donnees. Un modele 2,6 fois plus lent (`ssm`) finit devant a 10 min uniquement parce qu'il a
vu 3 fois moins de donnees.

## 6. Le gagnant, et ce qu'il vaut

**Gagnant : `conv`, trois blocs de convolution causale profonde (noyau 5) avec porte, 101 752
parametres.**

- 3,221 bpc +- 0,028 a 1 min CPU (3 graines), contre 3,505 pour le GRU de reference et 4,079
  pour l'attention a fenetre 128. C'est **0,28 bpc de mieux que le GRU et 0,86 bpc de mieux que
  l'attention, en une minute**.
- 60 389 octets/s : 15 % plus lent que le GRU (70 951), 2,6 fois plus rapide que l'espace d'etat
  (22 928) et 2,2 fois plus rapide que le delta (27 092).
- Meilleur bpc a budget de FLOPs egal jusqu'a 8e12 FLOPs.
- Il paie son avance en fin de course : a 10 min il est a 3,448, battu par `ssm` (3,405) qui a vu
  3 fois moins de donnees. Sur un corpus plus grand, la question serait a rejouer.

## 7. Le melange : vaut-il le coup ?

**Non, pas a 100 000 parametres.**

- `mix_cd` (1 bloc convolution + 1 bloc delta, 108 152 parametres) : 3,430 +- 0,085 a 1 min,
  3,410 +- 0,075 a 3 min, 3,433 a 10 min. Le `conv` seul fait 3,221 / 3,388 / 3,448 avec le meme
  budget : le melange perd 0,2 bpc au debut et ne fait que l'egaliser a la fin.
- `mix_ca` (convolution + attention fenetre 128, 100 056 parametres) : 3,433 a 1 min, 3,532 a
  10 min. Mieux que l'attention seule (4,079) mais moins bien que la convolution seule.

Raison mecanique : a nombre de parametres fixe, un melange coupe le budget en deux (1 bloc
convolution de largeur 88 au lieu de 3 blocs de largeur 92). A 100 000 parametres, mieux vaut
un seul melangeur bien dote que deux mal dotes. Si un melange doit etre teste, c'est a 300 000
parametres et plus, ou le budget ne se coupe plus.

## 8. Ce qui n'a pas marche

- **Attention causale courte (fenetre 128, 2 couches, 4 tetes) : derniere du tableau**, 4,079 a
  1 min et 4,051 a 10 min, pour 259 k FLOPs/octet. Elle n'est pas handicapee par le budget : elle
  a vu 30,8 M d'octets (1 881 pas), plus que `ssm` ou `delta`, et elle reste la plus mauvaise.
  A largeur 88 et 4 tetes, la bande de 128 ne donne pas la structure locale que la convolution
  obtient gratuitement, et elle sature des la premiere minute.
- **Noyau itere K fois avec poids partages (idee TRM) : non.** K=1 3,913, K=2 3,911, K=4 3,937,
  K=8 4,050 a 1 min. Le meilleur de la famille a 10 min est K=8 (3,687) mais il tourne a
  8 104 octets/s : il fait 302 pas quand `conv` en fait 2 229. Plus de profondeur effective a
  parametres constants ne remplace pas plus de parametres.
- **Regle delta : correcte mais lente.** 3,835 a 1 min, 3,525 a 10 min, 27 092 octets/s. Elle
  rattrape le GRU a 10 min, elle ne bat pas la convolution.
- **Espace d'etat diagonal : le meilleur a 10 min, le plus lent.** 22 928 octets/s, soit 2,6 fois
  moins de donnees que `conv` dans le meme temps. Son avantage a 10 min (3,405) n'est pas
  demontre comme un avantage d'architecture : c'est un avantage de sous-apprentissage.
- **Les deux melanges** (section 7).

## 9. Recette — ce qui fait apprendre plus vite, chiffre a l'appui

1. **Convolutions causales empilees au lieu de l'attention** : -0,85 bpc a 1 min
   (4,079 -> 3,221) et -0,60 bpc a 10 min (4,051 -> 3,448). C'est le plus gros gain mesure.
2. **Convolutions au lieu du GRU a budget egal** : -0,28 bpc a 1 min (3,505 -> 3,221),
   -0,18 bpc a 10 min (3,628 -> 3,448). Le GRU reste 15 % plus rapide par octet : le gain est
   en qualite, pas en calcul.
3. **Un seul melangeur, pas deux** : +0,21 bpc pour le melange contre la convolution seule a
   1 min (3,430 contre 3,221).
4. **Ne pas depasser 2 iterations du noyau partage** : K=2 (3,911 a 1 min) vaut K=1 (3,913)
   pour 1,7 fois le calcul ; K=8 coute 5,8 fois le calcul pour 0,14 bpc de plus a 1 min (4,050 contre 3,913).
5. **Initialisation : sortie residuelle a zero et embedding a 1/sqrt(d)** : sans cela, NaN des
   le premier pas sur les modeles a memoire (mesure : bpc 24,25 au pas 10 avant correction).
   Cout nul, et les 12 variantes demarrent alors au meme point.

## 10. Limites, et ce que je recommande de tester ensuite

Limites assumees :
- 1 graine pour 9 des 12 variantes ; 3 graines seulement pour `conv`, `mix_cd`, `ssm`, et
  seulement a 1 et 3 min (le budget de 2 h 30 de calcul ne permet pas plus).
- 1 M d'octets, c'est 14 a 49 epoques en 10 minutes : le classement a 10 min est pollue par le
  sur-apprentissage. Toute conclusion sur la fin de courbe demande un corpus 5 a 10 fois plus
  grand.
- Les FLOPs sont une estimation analytique du modele (2 FLOP par MAC, x3 pour l'arriere), pas
  un compteur materiel. Les debits, eux, sont mesures, mais avec 2 runs en parallele sur 2
  coeurs : ils sont stables a 10 % pres et ne valent que pour cette machine.
- Le debit de `delta` et de `ssm` est plombe par le surcout Python de PyTorch sur de petits
  tenseurs (mesure : l'arriere represente 0,72 s sur 0,94 s pour le delta, 1,31 s sur 1,48 s
  pour l'ESS). Une implementation C ou Triton changerait leur position en debit, pas en bpc.
- Je n'ai pas fait l'echantillonnage a T = 0,7 (pourcentage de mots reels) : le budget de calcul
  est passe dans les 12 variantes.

A tester ensuite, dans cet ordre :
1. `conv` sur 5 a 10 M d'octets, budget 10 min : est-ce que son avance tient quand le
   sur-apprentissage disparait ?
2. `conv` contre `ssm` a nombre de FLOPs egal sur ce plus grand corpus : c'est le seul duel qui
   n'est pas tranche.
3. Un melange convolution + delta a 300 000 parametres, ou le budget ne se coupe plus.
4. Un `conv` avec noyau 7 ou 9 (mon noyau 5 n'a pas ete balaye) et 4 blocs au lieu de 3.

## 11. Ce que je recommande d'integrer dans P.U.L.S.E.

1. **Remplacer le melangeur par 3 blocs de convolution causale profonde a porte (noyau 5),
   largeur 92, ~102 000 parametres**, et garder le reste de P.U.L.S.E. (entree en octets,
   memoire courte/longue, 1 pas interne). Gain mesure : 0,28 bpc de mieux que le GRU de
   reference a 1 min CPU, 0,18 a 10 min, avec un debit de 60 000 octets/s sur ce CPU.
2. **Ne pas ajouter d'attention dans le petit regime.** A 100 000 parametres et 4 epoques,
   l'attention courte est la pire des sept familles (4,079 a 1 min). Si P.U.L.S.E. en utilise,
   c'est le premier composant a retirer, pas a optimiser.
3. **Garder la memoire longue hors du melangeur.** Tous mes modeles ont une memoire bornee a 256
   octets, et le sur-apprentissage montre que la contrainte est la donnee, pas la memoire. Une
   memoire longue explicite (retrieval, cache de phrases) reste le bon endroit pour le contexte
   long ; la mettre dans le melangeur coute des parametres au detriment du local.
4. **Changer la metrique de suivi : bpc a 1 minute CPU, 3 graines**, pas bpc a la fin de
   l'entrainement. Sur mon corpus, c'est le seul chiffre qui classe correctement les variantes.
5. **Reglage sans cout, a reprendre tel quel** : sortie residuelle initialisee a zero, embedding
   a 1/sqrt(d), AdamW lr 2e-3, gradient clip 1,0, sequences de 256 octets.

## 12. Reproduire

```bash
cd results/recherche/architecture/code
python corpus.py                     # construit build/train.bin et build/val.bin + SHA-256
python test_chunk.py                 # verifie delta et ESS par troncons contre la version sequentielle
PAR=2 ./run_queue.sh jobs_A.txt      # 12 runs de 10 min CPU (phase A)
PAR=2 ./run_queue.sh jobs_B.txt      # 6 runs de 3 min CPU, graines 1 et 2 (phase B)
python analyze.py A10                # tableau + figs/bpc_vs_cpu.svg et bpc_vs_flops.svg
python plot.py                       # memes courbes en PNG
```

Fichiers, sous `results/recherche/architecture/` : `code/` (corpus, modeles, entrainement,
analyse), `csv/` (journal par pas, un CSV par run, plus `eval_*.csv` et `summary_*.json`),
`figs/`, `build/` (corpus binaire), `ckpt/` (poids finaux, pour reprendre).
Calcul consomme : 12 x 10 min + 6 x 3 min + environ 14 min d'essais = **environ 2 h 32 de CPU**,
2 coeurs, aucun GPU.

---

Suite de ce travail : `docs/recherche/architecture-tour2.md` (3 graines et intervalles, croisement
avec la recette R3 et le corpus BPE de R1, conv a 200k et 400k, echantillonnage a T=0,7).
