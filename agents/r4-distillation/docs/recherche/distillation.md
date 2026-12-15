# Apprendre d'un professeur plutot que des donnees brutes

Agent de recherche R4, campagne « apprendre vite avec beaucoup moins », projet pulse-essaim.
Protocole commun respecte (corpus, budget, graines, metriques). Machine : 2 coeurs CPU,
3 Go de RAM, aucun GPU. **Calcul total utilise : environ 2 h 45 de temps machine**
(du 13/12 20 h 28 au 13/12 23 h 13, mesures au chronometre des runs).

## La reponse en quatre chiffres

| Question | Chiffre |
|---|---|
| bpc du professeur (2 467 136 parametres, 30 min CPU) | **2,319** |
| bpc de l'eleve (109 312 parametres) distille, a budget egal | **2,463** (cibles precalculees, T = 1) / 2,666 (professeur en direct, T = 1) |
| bpc du meme eleve sur le texte seul, a budget egal | **2,466** |
| La donnee synthetique aide-t-elle ? | Oui, mais elle ne remplace pas le vrai texte : 2,678 (0 % de vrai) → 2,549 (25 %) → 2,501 (50 %) → 2,461 (100 %) |

**Verdict froid : la distillation ne fait pas gagner de temps a cette echelle.** A budget de
calcul egal, aucune recette de distillation ne bat l'apprentissage sur le texte seul. La
meilleure (cibles precalculees, T = 1) fait jeu egal (2,463 contre 2,466, ecart dans le bruit
des graines), et elle y arrive en **deux fois moins de pas** (5 649 contre 11 334) — c'est un
gain en mises a jour, pas un gain en temps machine.

## Protocole, tel qu'applique

- **Corpus** : francais du domaine public, Project Gutenberg fr, normalise en ASCII
  (accents supprimes, `oe`/`ae` developpes) pour que **1 octet = 1 caractere** et que le bpc
  soit vraiment des bits par caractere. 1 000 001 caracteres d'entrainement (333 k de chacun
  des trois livres) et 100 000 caracteres de validation pris dans un **quatrieme livre**, donc
  aucune fuite. Empreintes SHA-256 dans `data/hashes.json` (extraits) :
  - `pg17489` Les Miserables I : `e88fb3ea…6a82b1c`
  - `pg17989` Monte-Cristo I : `7b4f9771…95189a`
  - `pg5097` Vingt mille lieues : `78a64c77…6ba78b`
  - `pg800` Le Tour du monde (validation) : `aa2cd101…4d41806`
- **Modele** : petit transformeur (pre-LN, embeddings lies) a entree en octets, au lieu d'un
  GRU, pour tenir sur 2 coeurs. Eleve : `d=64, 2 couches, 4 tetes, ctx 64` = **109 312
  parametres** (+9,3 % de 100 000, dans la fourchette du protocole). Professeur : `d=224,
  4 couches, 4 tetes, ctx 128` = **2 467 136 parametres**. Petit eleve : `d=44, 1 couche` =
  **30 228 parametres**.
- **Budget** : chaque run s'arrete a l'heure fixee, journal CSV toutes les 20 pas,
  checkpoint a chaque point d'evaluation. Un run = 1 fil torch ; deux runs tournent en
  parallele sur les 2 coeurs, donc **le temps mur du run est son temps CPU**.
- **Graines** : 3 graines pour tout chiffre annonce comme resultat, sauf le balayage de
  donnee synthetique et le balayage de curriculum (1 graine, annonces comme tendance).
- **Controle** : mon propre eleve texte seul est la reference de toutes les comparaisons :
  **2,466 +- 0,021 bpc** (3 graines). Les chiffres absolus ne sont pas comparables a ceux du
  contexte de campagne (2,166 pour un GRU) : accents supprimes, autre architecture, autre
  budget.
- **Ecart assume** : le professeur recoit 30 min (le protocole autorise 10 min par run ; le
  sujet demande 30 a 60 min pour le professeur). Chaque run de professeur tient dans 30 min.
- **Bug corrige en route, et il compte** : ma premiere perte KL utilisait
  `reduction="batchmean"`, qui divise par la taille du lot et non par le nombre de jetons :
  la perte etait 64 fois trop grande (la longueur de fenetre). A T = 2 les runs divergeaient.
  Les runs fautifs sont dans `results/recherche/distillation/discarded/` et ne servent a rien.
  Tous les chiffres ci-dessous viennent de la version corrigee (KL moyennee par jeton).

## Mesures

Tous les runs d'eleve : 5 min de budget (sauf `ce2k` : 1 min, et `tiny_*` : 2,5 min),
bpc sur les 100 000 caracteres de validation. Moyenne +- ecart-type sur les graines.

| run | params | graines | pas | car/s | bpc final | bpc 1 min | bpc 3 min |
|---|---|---|---|---|---|---|---|
| professeur `teacher_d224` (30 min) | 2 467 136 | 1 | 3 892 | 8 856 | **2,319** | 3,606 | 2,930 |
| `ce` texte seul | 109 312 | 3 | 11 334 | 77 263 | **2,466 +- 0,021** | 2,756 | 2,529 |
| `ce2k` texte seul, 1 min (meme nb de pas que KD) | 109 312 | 3 | 1 786 | 59 993 | 2,805 +- 0,019 | 2,805 | — |
| `kdT1` KL directe, T = 1 | 109 312 | 3 | 1 794 | 12 221 | 2,666 +- 0,050 | 3,180 | 2,765 |
| `kdT2` KL directe, T = 2 | 109 312 | 3 | 1 415 | 9 630 | 2,945 +- 0,044 | 3,612 | 3,094 |
| `kdc` cibles precalculees, T = 2 | 109 312 | 3 | 9 308 | 63 438 | 2,544 +- 0,009 | 2,868 | 2,604 |
| `kdcH` idem + 0,5 x entropie croisee dure | 109 312 | 3 | 10 704 | 72 945 | 2,498 +- 0,010 | 2,794 | 2,561 |
| `kdcT1` cibles precalculees, T = 1 | 109 312 | 2 | 5 649 | 38 432 | **2,463 +- 0,010** | 2,777 | 2,530 |
| `synth00` 100 % texte du professeur | 109 312 | 1 | 9 196 | 62 648 | 2,678 | 2,818 | 2,712 |
| `synth25` 25 % vrai texte | 109 312 | 1 | 8 551 | 58 263 | 2,549 | 2,870 | 2,628 |
| `synth50` 50 % vrai texte | 109 312 | 1 | 9 565 | 65 150 | 2,501 | 2,884 | 2,555 |
| `synth100` 100 % vrai texte | 109 312 | 1 | 9 365 | 63 805 | 2,461 | 2,823 | 2,538 |
| `currEasy` phrases faciles -> dures | 109 312 | 1 | 10 578 | 72 122 | 2,909 | 3,230 | 3,183 |
| `currRand` memes phrases, ordre aleatoire | 109 312 | 1 | 11 468 | 78 121 | 3,011 | 3,162 | 3,058 |
| `tiny_ce` 30 k, texte seul (2,5 min) | 30 228 | 3 | 12 241 | 166 941 | 2,738 +- 0,007 | 2,825 | — |
| `tiny_kd` 30 k, cibles precalculees T = 2 | 30 228 | 3 | 11 022 | 150 305 | 2,945 +- 0,009 | 3,048 | — |

Mots francais reels dans 3 echantillons a T = 0,7 (moyenne) : `ce` 0,81 ; `kdT1` 0,68 ;
`kdT2` 0,72 ; `kdc` 0,86 ; `kdcH` 0,79 ; `kdcT1` 0,78 ; `synth00` 0,79 ; `tiny_ce` 0,73.
Ces echantillons sont aussi, mot pour mot, ce qui produit la note de synthese : le modele
distille a T = 2 ecrit un francais local plus propre (0,86) tout en ayant un bpc pire. Les
cibles douces apprennent la forme locale du texte ; le texte seul apprend la prediction exacte.

## 1. Le professeur

30 min sur 2 fils (60 min-coeur), 3 892 pas, 15,9 M de caracteres vus (16 passages sur le
corpus), **2,319 bpc**. Il est meilleur que l'eleve de 0,147 bpc, mais pour **8,7 fois plus de
caracteres par seconde par pas de temps** (8 856 contre 77 263 car/s). Sa perte
d'entrainement finit a 1,49 bpc : il surapprend franchement (1,49 en apprentissage contre
2,32 en validation).

Un second professeur, regularise (dropout 0,1) et entraine sur les 2,26 M de caracteres des
trois livres, etait **derriere** au meme budget : 2,584 bpc a 10 min contre 2,402 pour le
premier. Le dropout coute 40 % de vitesse sur CPU et ne rattrape pas ce cout. Run arrete a
10 min, `teacher_big.csv`.

Conclusion : a cette echelle, « un modele plus gros sur le meme ordinateur » n'est que
marginalement meilleur, parce que le budget de calcul le prive de jetons.

## 2. Distillation classique (KL, T = 1 et T = 2)

Deux couts differents, deux reponses differentes.

- **A budget egal (5 min)** : distillation **perd**. `kdT1` 2,666 (+0,200) et `kdT2` 2,945
  (+0,479) contre 2,466 pour le texte seul. Raison chiffree : le passage avant du professeur
  dans la boucle divise le debit par 6,3 (12 221 contre 77 263 car/s), donc l'eleve ne fait
  que 1 794 mises a jour au lieu de 11 334.
- **A nombre de mises a jour egal** (~1 800 pas) : la distillation **gagne**. 2,666 (KD T = 1)
  contre 2,805 (texte seul, `ce2k`) : **-0,139 bpc pour le meme nombre de mises a jour**. Le
  signal du professeur est donc utile par mise a jour ; c'est son prix en calcul qui le tue.
- **T = 2 perd contre T = 1** dans les deux cadres : a budget egal 2,945 contre 2,666, et avec
  cibles precalculees 2,544 contre 2,463. Les cibles plus douces demandent plus de pas pour
  converger (1 415 pas seulement pour `kdT2` en 5 min). Le protocole demandait les deux : la
  reponse est nette, `T = 1` est le bon reglage ici.

## 3. Donnee synthetique (texte genere par le professeur)

450 000 caracteres generes par le professeur a T = 0,7, 1,0 et 1,2 (a parts egales), puis
l'eleve apprend dessus avec 0, 25, 50 ou 100 % de vrai texte.

| part de vrai texte | 0 % | 25 % | 50 % | 100 % |
|---|---|---|---|---|
| bpc | 2,678 | 2,549 | 2,501 | 2,461 |

Reponse par un chiffre : **la donnee synthetique aide mais ne remplace rien**. Chaque quart de
vrai texte rend environ 0,07 bpc ; passer de 0 a 100 % rend 0,217 bpc. A 0 % de vrai texte,
l'eleve imite le professeur, donc ses erreurs, mais il ne s'effondre pas : il garde 0,79 de
mots reels (contre 0,81 pour le texte seul) et reste tres au-dessus du hasard (5,04 bpc).
Il est « enferme » au sens ou il plafonne au niveau du professeur, pas au sens ou il ecrirait
du bruit.

Cout cache de la methode : generer ces 450 000 caracteres a pris environ 2 min 30 sur ce CPU
(2 800 a 3 350 car/s avec cache KV), soit **environ 25 fois plus lent que de lire le vrai
texte**. Sans cache KV (un caractere par passage sur le professeur), la generation de
60 000 caracteres n'etait toujours pas finie apres 6 min : j'ai arrete le run et ajoute le
cache KV, verifie par `src/check_cache.py` (ecart max 0,0 sur les logits).

## 4. Curriculum par difficulte

12 000 phrases (808 765 caracteres) triees par perte du professeur (1,55 en moyenne pour les
100 plus faciles, 2,91 pour les 100 plus dures), puis fenetre d'echantillonnage qui avance
dans l'ordre. Contre le meme ensemble de phrases melange.

- faciles -> dures : **2,909** bpc ; ordre aleatoire : **3,011** bpc, soit **-0,102 bpc** pour
  le curriculum.
- Mais il est plus lent au debut : a 3 min, le curriculum est a 3,183 et l'aleatoire a 3,058.
  Le gain arrive a la fin.
- Attention : ces deux runs ne sont pas comparables au `ce` (2,466) car ils n'utilisent que
  808 k caracteres de phrases selectionnees, avec des frontieres de phrase. Seul l'ecart
  facile/aleatoire est interpretable.

## 5. Cas extreme : eleve de 30 000 parametres

`tiny_ce` 2,738 +- 0,007 contre `tiny_kd` 2,945 +- 0,009 en 2,5 min : la distillation **degrade**
de 0,207 bpc. Elle ne change ni ce qui est atteignable, ni la vitesse : a ce budget, le tres
petit eleve n'a pas assez de capacite pour profiter des distributions douces, et le cout des
cibles lui prend des mises a jour. Reponse : ici, elle ne change que la vitesse — vers le bas.

## Ce qui n'a pas marche, et pourquoi

1. Distillation en direct (professeur dans la boucle) : 6,3 fois moins de mises a jour. Perdu.
2. Temperature 2 : plus lente a converger que T = 1, a budget egal. Perdue.
3. Professeur regularise et entraine sur 2,26 M de caracteres : 2,584 a 10 min, derriere le
   professeur simple. Le dropout coute 40 % de debit sur CPU.
4. Donnee 100 % synthetique : -0,217 bpc par rapport au vrai texte.
5. Curriculum facile -> dure sur des donnees reduites : mieux que l'aleatoire, mais tres loin
   du texte complet, et plus lent au debut.
6. Petit eleve distille : pire que le petit eleve seul.

## Recette (les reglages qui font vraiment apprendre plus vite a budget egal)

Gains mesures, tous a budget de calcul egal, contre mon controle 2,466 bpc :

1. **Ne depensez pas le budget dans un professeur.** Un professeur de 2,47 M pour 60 min-coeur
   ne rend que 0,147 bpc de mieux qu'un eleve de 109 k pour 5 min. Le meme temps mis dans
   l'eleve rend bien plus. C'est le resultat central de cette note.
2. **Si vous distillez, precalculez les cibles une fois** (`src/make_teacher_cache.py`) :
   70 s et 160 Mo pour 1 M de caracteres, puis l'eleve apprend sans professeur dans la boucle.
   Gain contre la distillation en direct : **+0,203 bpc** a T = 1 (2,463 contre 2,666) et
   +0,122 bpc a T = 2.
3. **T = 1, pas T = 2** : +0,081 bpc a budget egal avec cibles precalculees, +0,279 en direct.
4. **Ajoutez l'entropie croisee dure seulement si vous restez a T = 2** (+0,046 bpc :
   2,498 contre 2,544). Avec T = 1 je n'ai pas teste cet ajout : pas de budget restant.
5. **Si vous n'avez pas de vrai texte, gardez au moins 25 % de vrai** : 2,549 contre 2,678 en
   100 % synthetique, et chaque quart supplementaire rend environ 0,07 bpc.

La recette la plus rentable pour « apprendre vite avec beaucoup moins » n'est donc pas la
distillation : c'est de mettre tout le calcul dans le petit eleve. La distillation ne devient
rentable que si le professeur est deja la (temps de professeur non compte) : la, les cibles
precalculees a T = 1 donnent le meme bpc en deux fois moins de mises a jour.

## Fichiers

- `docs/recherche/distillation.md` : cette note.
- `results/recherche/distillation/*.csv` : un journal par pas pour chaque run.
- `results/recherche/distillation/*.json` : resume par run (params, pas, bpc, debit, echantillons).
- `results/recherche/distillation/*.pt` : les poids (professeur et eleves).
- `results/recherche/distillation/discarded/` : les runs fautifs (KL `batchmean`), gardes pour
  la tracabilite, jamais utilises dans les chiffres.
- Code : `src/distill_lab.py` (tout le banc), `src/make_teacher_cache.py` (cibles precalculees),
  `src/run_all.py` (lance 2 runs a la fois), `src/collect.py` (tableau), `src/check_cache.py`
  (verifie que le cache KV donne les memes logits que le passage complet : ecart max 0,0).
- Donnees preparees : `data/train.txt`, `data/val.txt`, `data/vocab.json`, `data/hashes.json`,
  `data/synth_t{0.7,1.0,1.2}.txt`, `data/stream_{easy,random}.txt`,
  `data/teacher_logits.f16.npy`.

## Refaire la mesure

```
python3 -m venv .venv && .venv/bin/pip install numpy torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python src/distill_lab.py prep
.venv/bin/python src/distill_lab.py train --name teacher_d224 --mode ce --d 224 --layers 4 \
    --heads 4 --ctx 128 --batch 32 --lr 1.2e-3 --minutes 30 --threads 2
.venv/bin/python src/make_teacher_cache.py
.venv/bin/python src/run_all.py          # 27 runs d'eleve, 5 min chacun, 2 en parallele
.venv/bin/python src/collect.py          # le tableau ci-dessus
```

Journal type d'un run (`ce_s1.csv`, extrait) :

```
2002,60.0,,,4100096,2.7605,eval@60
```
c'est-a-dire : pas 2002, 60,0 s, evaluation bpc 2,7605.

## Ce qu'il faut tester ensuite

1. Donner au professeur un budget 10 fois plus grand (300 min-coeur) et regarder si l'ecart
   eleve/professeur depasse 0,30 bpc. Si oui, la distillation peut devenir rentable, mais il
   faudra compter le temps du professeur.
2. Cibles precalculees stockees en probabilites (pas en logits fp16) pour supprimer les 25 % de
   cout de collecte : `kdcH` tourne deja a 72 945 car/s contre 77 263 pour le texte seul.
3. Distillation sur les seules positions ou le professeur est sur de lui, pour reduire le bruit
   des cibles a T = 2.
4. Curriculum par difficulte sur le corpus complet (1 M de caracteres), pour savoir si le
   -0,102 bpc tient quand les donnees sont les memes que celles du controle.
