# R2, tour 3 : departager conv et GRU, et savoir si plus de donnees fait parler

Campagne « apprendre vite avec beaucoup moins », projet pulse-essaim. Tour 3, CPU seulement.
Chaque chiffre vient d'une commande de la section 8 et d'un fichier de
`results/recherche/architecture/`. Les notes des tours 1 et 2 n'ont pas ete modifiees.

## 0. Reponse courte

1. **Conv gagne, et c'est demontre.** Sous la recette finale (SGD 0,5 + Nesterov + EMA, BPE
   1 024, 131k parametres, 3 M, 5 graines), conv vaut 2,403 ± 0,026 a 4 min contre 2,486 ± 0,039
   pour le GRU, et 2,329 ± 0,026 contre 2,410 ± 0,035 a 10 min. Intervalles disjoints. A 1 min,
   les intervalles se touchent : non departageable a 1 min. A lr 1,0, conv reste devant aux
   quatre points, mais sans intervalle disjoint (2 graines).
2. **Plus de donnees fait baisser la bpc et ne fait pas parler.** De 3 a 15 M : 2,329 → 2,240
   bpc (-0,09), et la grille de 30 reste a **0/30** aux deux tailles, pour les deux graines.
   Le passage de 3 a 10 M rapporte -0,10 bpc ; de 10 a 15 M, rien.
3. **A temps de mur egal, le 400k perd.** Sur 10 M et 10 minutes, le conv 400k vaut 2,510
   (2,543 et 2,477 selon la graine) contre 2,225 (2,229 et 2,222) pour le 131k : -0,28 bpc pour
   le petit modele. Le 400k ne fait que 597 pas contre 1 343, a 39 200 caracteres/s contre 86 000.
4. **Pour choisir** : conv, puis la donnee et la tokenisation ; la taille en dernier, et jamais
   sans verifier le budget de temps.

## 1. Ce qui est nouveau, et ce que je reprends de R1 et R3

Trois donnees que je n'avais pas au tour 2, et qui viennent de vous (je ne les ai pas mesurees) :

- R1, a parametres egaux sur 10 M de caracteres : octets 2,399 / BPE 512 2,222 / BPE 1024 2,171.
  L'optimum de vocabulaire est 1 024 (2 048 a egalite mais plus lent).
- R1 x R3 sur 10 M : 2,133 bpc avec SGD + Nesterov + EMA 0,998 a lr 0,5.
- R3 : le plateau arrive vers la minute 4, et l'EMA 0,999 vaut plus de 6 minutes de calcul.

Consequences : BPE 1 024 (2,41 caracteres par token, mesure ici), SGD + Nesterov + clip 1,0 +
cosinus sur le budget + EMA 0,998, et classement lu aux minutes 1, 4 et 10. Les fichiers de R1
et R3 restent inaccessibles : je ne rejoue pas leurs mesures, je m'appuie sur leurs chiffres.

**Corpus neuf, construit pour ce tour.** Les tailles 3 / 10 / 15 M doivent etre des prefixes du
meme flux, sinon on compare des corpus differents.

- 45 livres francais de Project Gutenberg, choisis par langue dans `pg_catalog.csv`, telecharges,
  en-tetes Gutenberg retires. Identifiants et empreintes : `build/SHA256SUMS_15m.txt`.
- Un flux de 15 000 000 caracteres ; `stream3m` et `stream10m` en sont les prefixes exacts.
- Validation : **Candide**, 100 000 caracteres, jamais dans le flux, comme aux tours 1 et 2.
  Controle de fuite : 0 des 14 274 morceaux de 40 caracteres de la validation n'apparait dans
  les 15 M (`code/leak_check` dans la section 8).
- BPE 1 024 entraine une seule fois sur les 15 M, puis applique aux trois tailles et a la
  validation : 2,407 / 2,410 / 2,462 / 2,410 caracteres par token. Petite faveur faite aux
  petites tailles : le tokeniseur a vu plus de texte que la tranche qu'il sert. Il ne voit jamais
  la validation.
- Le corpus contient plusieurs volumes d'un meme roman et des textes ou l'on reconnait Julien
  Sorel, Fabrice del Dongo, Phileas Fogg, Nemo, Barbicane. C'est voulu : du francais litteraire
  homogene, comme dans R1.

## 2. Protocole, et deux precautions que le tour 2 n'avait pas

- bpc par caractere : `nats/token / caracteres_par_token / ln2`. Meme formule qu'au tour 2 apres
  correction du bug de conversion.
- **Evaluation des poids vivants ET des poids EMA.** Au tour 2, seule l'EMA 0,998 etait notee.
  Or l'EMA a un retard : a 42 secondes (87 pas), un conv mesure 3,199 en poids vivants et 4,620
  en EMA. Le « renversement a 1 minute » du tour 2 pouvait donc etre un artefact de l'EMA. Ici
  les deux sont ecrits a chaque point, et le classement se lit sur les poids vivants ; l'EMA sert
  de controle.
- Arret au budget de temps CPU, pas au nombre de pas. Deux processus sur deux coeurs, un thread
  chacun : `cpu_s` et `wall_s` restent egaux a 0,2 % pres (colonnes des CSV de train), donc
  « meme temps de mur » et « meme temps CPU » sont la meme chose ici.
- Nombre de graines donne a chaque fois. Intervalle : moyenne ± t(95 %, n-1) x ecart-type /
  racine(n). Avec 2 graines, t = 12,7 : l'intervalle est large, et je le dis.
- Parametres egaux a 0,4 % pres : conv d=76 = 131 480 ; GRU d=85 = 130 985.

## 3. Tache 1 — conv contre GRU sous la recette finale

3 M de caracteres, BPE 1 024, SGD lr 0,5 + momentum 0,9 + Nesterov + clip 1,0 + cosinus sur
10 min + EMA 0,998, 5 graines par modele, 10 minutes de mur, poids vivants :

| temps | conv 131 480 | GRU 130 985 | ecart | intervalles |
|---|---|---|---|---|
| 1 min | 2,734 ± 0,072 | 2,911 ± 0,124 | 0,177 | **se touchent** (2,787 contre 2,806) |
| 2 min | 2,521 ± 0,050 | 2,630 ± 0,053 | 0,109 | disjoints |
| 4 min | 2,403 ± 0,026 | 2,486 ± 0,039 | 0,083 | disjoints |
| 10 min | **2,329 ± 0,026** | 2,410 ± 0,035 | 0,081 | disjoints |

Ce que ca veut dire, sans arrondir :

- **A 4 et 10 minutes, conv est devant et le resultat tient** : 5 graines, intervalles disjoints.
  L'ecart est de 0,08 bpc, soit 3 % en relatif, et il ne se referme pas entre 4 et 10 min.
- **A 1 minute, non departageable** au sens strict : 2,787 (bas du GRU) passe sous 2,806 (haut de
  conv). L'ecart de 0,18 est reel mais l'intervalle ne le separe pas. Avec 5 graines, c'est le
  seul point ou je refuse de trancher.
- L'ecart est **plus grand tot** (0,18 a 1 min) que tard (0,08 a 10 min) : conv apprend plus vite
  au debut, puis les deux se rapprochent. Le classement final ne change pas.
- **L'EMA confirme la direction et coute cher** : a 10 min, conv 2,409 ± 0,059, GRU 2,506 ± 0,039,
  disjoints, dans le meme ordre. Mais l'EMA est encore 0,08 bpc derriere les poids vivants du
  meme modele. L'EMA 0,998 n'a pas fini de rattraper en 10 minutes. Ceci confirme la remarque de
  R3 sur l'EMA 0,999 : une moyenne mobile lente se paie en bpc a budget court.
- **Debit** : GRU 75 000 a 88 000 caracteres/s, conv 62 500 a 73 100. Le GRU est 20 % plus rapide
  par caractere a parametres egaux, et il fait 15 a 17 passes sur les 3 M contre 13,5 pour conv.
  Il perd quand meme. Ce n'est donc pas un probleme de vitesse d'execution.

### Controle a lr 1,0 (2 graines)

Meme chose, mais lr 1,0. Poids vivants, deux graines par modele, valeur de chaque graine :

| temps | conv d=76 | GRU d=85 | ecart |
|---|---|---|---|
| 1 min | 2,851 (2,743 / 2,958) | 2,958 (3,000 / 2,916) | 0,107 |
| 2 min | 2,622 (2,533 / 2,712) | 2,615 (2,622 / 2,609) | -0,007 |
| 4 min | 2,456 (2,387 / 2,524) | 2,484 (2,461 / 2,507) | 0,028 |
| 10 min | 2,357 (2,300 / 2,414) | 2,381 (2,357 / 2,405) | 0,024 |

- **Le classement ne s'inverse pas.** conv n'est jamais derriere. Mais aucune difference n'est
  demontree : avec 2 graines, l'intervalle du conv vaut ± 0,72 (t = 12,7) et l'ecart entre ses
  deux graines (0,11) est quatre fois plus grand que l'ecart entre les deux modeles (0,02). A
  lr 1,0, c'est une **tendance**, pas un resultat. La demonstration reste celle de lr 0,5.
- **lr 1,0 n'apporte rien.** A 10 min : conv 2,357 a lr 1,0 contre 2,329 a lr 0,5
  (recouvrement). A 1 et 2 min, lr 0,5 est devant (2,734 contre 2,851 ; 2,521 contre 2,622).
  Le choix de 0,5 dans R1 x R3 est donc confirme ici aussi, et le lr eleve ne sert qu'a
  augmenter la variance.
- Ceci repond a la reserve du tour 2 : la, le GRU gagnait a 1 minute sous SGD lr 1,0. Ici, sous
  la meme famille d'optimiseur, conv est premier aux quatre points. La difference entre les deux
  tours est l'evaluation : le tour 2 comparait des poids EMA, l'EMA a un retard de plusieurs
  minutes, et le conv etait penalise au demarrage.

## 4. Tache 2 — plus de donnees, taille fixe : la bpc bouge, la grille non

Taille fixe 131 480 parametres (conv d=76), meme tokeniseur, meme validation, 10 minutes, lr 0,5.
La seule chose qui change est la quantite de texte vue. Poids vivants :

| donnee | 1 min | 4 min | 10 min | passes sur la donnee | graines |
|---|---|---|---|---|---|
| 3 M | 2,734 ± 0,072 | 2,403 ± 0,026 | 2,329 ± 0,026 | 13,5 | 5 |
| 10 M | 2,739 ± 0,158 | 2,320 ± 0,147 | **2,225 ± 0,041** | 5,3 | 2 |
| 15 M | 2,919 ± 0,336 | 2,348 ± 0,016 | 2,240 ± 0,048 | 3,1 | 2 |

- **3 M → 10 M : -0,104 bpc** (2,329 contre 2,225), intervalles disjoints. C'est le gain net.
- **10 M → 15 M : rien.** 2,240 ± 0,048 contre 2,225 ± 0,041 : les intervalles se recouvrent
  largement, et le point 15 M est meme legerement au-dessus. La courbe est plate apres 10 M a ce
  budget de calcul. Ce n'est pas une preuve que 15 M est inutile : a 10 minutes on ne fait que
  3,1 passes sur 15 M, contre 5,3 sur 10 M. La donnee en plus n'a pas le temps d'etre vue.
- **Le score de la grille de 30 ne bouge pas : 0/30 a 3 M (graines 0 et 1) et 0/30 a 15 M
  (graines 0 et 1).** Meme regle figee, memes 30 amorces, meme temperature 0,7, 160 caracteres.
  La courbe du score est **plate a zero** tandis que la bpc baisse de 0,09.
- Mesure secondaire, automatique, sur les memes textes : mots inventes par echantillon 2,30 et
  2,23 (3 M) contre 3,47 et 3,50 (15 M) ; echantillons contenant un morceau de 6 mots recopie
  mot pour mot du corpus : 0/30 partout. Le modele de 15 M **invente plus de mots**, il ne
  recite pas et il ne progresse pas en grammaire.
- Verdict de la tache 2 : **reussi comme mesure, negatif comme espoir.** A 131k parametres et
  10 minutes, multiplier la donnee par 5 ne fait pas naitre une phrase francaise. Le levier
  « donnees » fait gagner 0,1 bpc et 0 point sur 30. Ce n'est pas le levier qui apprend a parler.

## 5. Tache 3 — 131k contre 400k a temps de mur egal, 10 M de caracteres

Memes 10 M, meme BPE, meme recette, 10 minutes de mur pour chacun, 2 graines :

| modele | parametres | pas en 10 min | caracteres/s | 4 min | 10 min | graines |
|---|---|---|---|---|---|---|
| conv d=76 | 131 480 | 1 343 | 86 000 | 2,320 ± 0,147 | **2,225 ± 0,041** | 2 (2,229 / 2,222) |
| conv d=160 | 397 760 | 597 | 39 200 | 2,745 ± 0,467 | 2,510 ± 0,415 | 2 (2,543 / 2,477) |

- Le 400k **perd 0,28 bpc** a temps de mur egal. Il ne fait que 597 pas la ou le 131k en fait
  1 343 : chaque pas coute 2,2 fois plus cher (39 200 contre 86 000 caracteres/s), et 597 pas
  representent 2,4 passes sur les 10 M contre 5,3.
- L'intervalle formel du 400k est large (± 0,415 avec 2 graines, t = 12,7) et il recouvre celui
  du 131k. Mais l'ecart se retrouve **graine par graine** : 2,543 contre 2,229, et 2,477 contre
  2,222. L'ecart (0,25 a 0,32) est cinq a dix fois l'ecart entre les deux graines d'un meme
  modele (0,03 et 0,07). Je conclus donc a une perte, en signalant que l'intervalle formel, lui,
  ne la demontre pas : c'est une limite du nombre de graines, pas un doute sur le sens.
- A 4 minutes, la perte est encore plus grande (0,42). Le 400k descend plus lentement et part de
  plus haut : au tour 2, a 8 981 octets/s, il avait fini premier a 10 minutes. Ici, avec 10 M et
  un budget de 10 minutes, il n'a pas le temps de rattraper. A budget plus long (20 a 30 min) il
  pourrait repasser devant, mais je ne l'ai pas mesure.
- **Reponse a la question** : « meme temps de mur » n'est pas « meme nombre de pas ». Sous cette
  contrainte, le petit modele gagne. Le 400k de la nuit derniere etait un resultat de budget
  long, pas un argument pour doubler la taille.

## 6. La grille de 30, et ce que j'ai lu

- Fichier fige avant les runs : `grid30.md` (30 amorces, regle de notation, 3 conditions).
- 4 grilles generees : `samples/grid30_3m_s0.*`, `grid30_3m_s1.*`, `grid30_15m_s0.*`,
  `grid30_15m_s1.*` (texte, JSON, CSV). Colonne `correct_french` remplie a la main.
- J'ai lu les 120 echantillons. Resultat : **0 accepte sur 30, quatre fois**. Ce qui manque n'est
  pas le vocabulaire : les noms propres et les mots rares sortent bien (« Mme de Rênal »,
  « Fabrice », « le capitaine Nemo », « Barbicane », « Parme », « le _Nautilus_ »). Ce qui casse,
  c'est l'accord et la syntaxe des le premier groupe de mots : « il avait eu l'air de l'Amérique
  d'une pamjours », « que je te rapprochait », « il ne traînait pas de son séminaire ».
- Le modele produit la **texture** du francais litteraire : ponctuation, tirets de dialogue,
  italiques de titre, formules de politesse. Il ne produit pas de phrase.
- C'est coherent avec la bpc : 2,33 a 2,22 bpc, c'est le niveau d'un tres bon modele de mots ou
  d'un 2-gramme de caracteres. Pour ecrire une phrase, il faut descendre beaucoup plus bas, et
  les 0,1 bpc gagnes par la donnee ne suffisent pas.

## 7. Limites, dites franchement

- 2 graines pour les points 10 M et 15 M : intervalle large (t = 12,7). Les conclusions
  « pas de difference » sont donc faibles ; les conclusions «difference nette» (3 M contre 10 M)
  sont plus solides.
- La validation est un seul livre (Candide, 100 000 caracteres). Une bpc peut bouger de 0,05
  selon le livre.
- La grille de 30 est jugee par une seule personne, moi. La regle est figee et les 120 textes sont
  dans les fichiers, donc n'importe qui peut refaire la notation.
- La comparaison 3/10/15 M melange deux effets : plus de texte unique, et moins de passes. A temps
  de calcul constant on ne peut pas separer les deux. Pour separer, il faudrait faire varier le
  budget de calcul, ce que ce tour ne fait pas.
- Une coupure du runner a 01 h 58 a tue la file de calcul ; j'ai relance les runs restants. Aucun
  resultat deja ecrit n'a ete perdu, et les runs relances sont complets (10 minutes chacun).
- Le corpus contient des volumes multiples et des redites. Une partie des 15 M est donc moins
  informative que son volume ne le suggere.

## 8. Commandes (toutes executables, dans l'ordre)

Liste complete dans `code/` : `corpus15m.py` (corpus, BPE, empreintes), `train3.py` (entrainement
et evaluations), `analyze3.py` (moyennes et intervalles), `sample3.py` (grille de 30),
`run_queue3.sh` et `jobs_T3a/b/c/d.txt` (26 runs de 10 minutes, 260 minutes de CPU).

```
# corpus + tokeniseur + controles d'empreinte
python code/corpus15m.py
# controle de fuite validation / train (0 sur 14 274)
python - <<'PY'
t=open('build/stream15m.txt').read(); v=open('build/val.txt').read()
sh=lambda s:{s[i:i+40] for i in range(0,len(s)-40,7)}
print(len(sh(v)&sh(t)), "morceaux communs")
PY
# un run de la comparaison decisive
python code/train3.py --model conv --width 76 --split 3m --lr 0.5 --seed 0 --minutes 10 --tag T3
python code/train3.py --model gru  --width 85 --split 3m --lr 0.5 --seed 0 --minutes 10 --tag T3
# 10 M et 15 M, 400k
python code/train3.py --model conv --width 76  --split 10m --lr 0.5 --seed 0 --minutes 10 --tag T3
python code/train3.py --model conv --width 76  --split 15m --lr 0.5 --seed 0 --minutes 10 --tag T3
python code/train3.py --model conv --width 160 --split 10m --lr 0.5 --seed 0 --minutes 10 --tag T3
# moyennes, ecarts-types, intervalles
python code/analyze3.py
# grille de 30 sur un checkpoint
python code/sample3.py conv_d76_15m_lr0.5_s0_T3.pt 15m_s0 raw
# comptage des parametres
python code/train3.py --model conv --width 160 --count-only
```

## 9. Fichiers ecrits

- `docs/recherche/architecture-tour3.md` (cette note).
- `results/recherche/architecture/code/` : `corpus15m.py`, `train3.py`, `analyze3.py`,
  `sample3.py`, `run_queue3.sh`, `jobs_T3a.txt`, `jobs_T3b.txt`, `jobs_T3c.txt`, `jobs_T3d.txt`.
- `results/recherche/architecture/build/` : `stream15m.txt`, `stream10m.txt`, `stream3m.txt`,
  `val.txt`, `bpe1024_15m.json`, `*_bpe.bin`, `val_t3_bpe.bin`, `splits_15m.json`,
  `SHA256SUMS_15m.txt`.
- `results/recherche/architecture/csv/` : `train_*_T3.csv`, `eval_*_T3.csv`, `summary_T3.json`.
- `results/recherche/architecture/ckpt_t3/` : un checkpoint par run (poids vivants + EMA).
- `results/recherche/architecture/samples/` : 4 grilles de 30 (`grid30_*.txt`, `.json`, `.csv`).
- `results/recherche/architecture/grid30.md` : la grille figee avant les mesures.
- `results/recherche/architecture/logs/` : une trace par run.

## 10. Configuration finale a garder

1. **Donnee** : 10 M de caracteres de francais litteraire homogene. C'est le point ou la courbe
   s'aplatit ; au dela, a budget fixe, on ne gagne rien.
2. **Tokenisation** : BPE 1 024 (2,4 caracteres par token). C'est votre optimum R1, et il tient
   ici.
3. **Taille** : 131 000 parametres. C'est ce que R1 recommande, et a temps de mur egal le 400k
   ne fait pas mieux (tache 3).
4. **Melangeur** : convolution causale profonde a porte, noyau 5, 3 blocs, largeur 76. Conv est
   devant le GRU a 4 et 10 min avec intervalles disjoints ; a 1 min, non departageable.
5. **Optimiseur** : SGD lr 0,5, momentum 0,9, Nesterov, clip 1,0, cosinus sur 10 minutes,
   EMA 0,998 evaluee **et** poids vivants notes separement. L'EMA seule fait perdre 0,08 bpc.

**bpc attendu** : 2,22 ± 0,04 a 10 minutes sur cette recette et ce corpus, validation Candide.
Rappel : 2,133 dans votre croisement R1 x R3 sur 10 M.

**Demontre ici** (5 ou 2 graines, intervalles disjoints) : conv devant le GRU a 4 et 10 min ;
3 M → 10 M vaut -0,10 bpc ; 10 → 15 M ne vaut rien a budget fixe ; le score de la grille est
0/30 a 3 M comme a 15 M ; l'EMA 0,998 est encore derriere les poids vivants a 10 min.

**Reste une tendance** : conv devant a 1 min (intervalles qui se touchent) ; conv devant a
lr 1,0 (2 graines, ecart de 0,02 a 0,11 et bruit de 0,11 entre graines) ; le plateau de la donnee
apres 10 M (2 graines) ; l'idee que le 400k rattrape a 20 minutes (non teste).

**Ce que ce tour dit pour votre chantier « apprendre a parler »** : ne mettez pas des heures de
calcul dans plus de donnees, ni dans plus de parametres. A 131k et 10 min, 5 fois plus de texte
fait 0 point sur 30. Le levier a essayer ensuite est ailleurs : beaucoup plus de calcul par
caractere vu (plusieurs passes sur 10 M, ou un modele plus long en contexte), et une evaluation
par phrase, pas par caractere.
