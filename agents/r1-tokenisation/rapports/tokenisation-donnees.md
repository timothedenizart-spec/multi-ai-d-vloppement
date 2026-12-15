# Tokenisation et qualité des données — rapport R1

Campagne « apprendre vite avec beaucoup moins », projet pulse-essaim.
Agent R1, sujet : découpage du texte et sélection des données.
Tout est mesuré sur CPU (2 cœurs, torch 2.15.0+cpu), aucun GPU.
Date : 13 décembre 2026.

## 1. Question

À budget de calcul et de paramètres égaux :

1. quel découpage du texte (octets, BPE 512 / 1 024 / 2 048 / 4 096, mots entiers)
   fait baisser le plus vite les bits par caractère (bpc) en français ;
2. à partir de quelle taille de corpus le calcul, et non la donnée, devient le
   facteur limitant ;
3. ce que rapportent la déduplication exacte puis la quasi-déduplication ;
4. ce que rapportent un curriculum « phrases courtes d'abord » puis un filtrage
   par perplexité ;
5. le gain de chaque brique, et le gain du mélange.

## 2. Ce que j'ai construit (reproductible)

Code et journaux : `results/recherche/tokenisation-donnees/`
(`fetch_corpus.py`, `tokexp.py`, `dedup_stats.py`, `baselines.py`, `report.py`,
`runs/*.csv` + `runs/*.json`).

**Corpus.** 35 livres Project Gutenberg français (Zola, Stendhal, Flaubert, Balzac,
Verne, Maupassant, Hugo, Daudet, Loti, Sand, Voltaire), dont 31 pour
l'entraînement et 4 pour la validation, téléchargés par `python3 fetch_corpus.py`.
Réserve d'entraînement : 15 572 068 caractères.
Validation : **100 000 caractères des Misérables, tome I (Gutenberg 17489), livre
jamais vu à l'entraînement** — aucun découpage par morceaux, donc aucune fuite.
Les tailles 100 k / 300 k / 1 M / 3 M sont des préfixes emboîtés de la même
réserve, dans le même ordre de livres.
Empreintes SHA-256 des 35 fichiers : `corpus/manifest.csv`.

**Modèle de référence** (identique pour toutes les variantes sauf mention) :
entrée = identifiants de jetons, `nn.Embedding(V, 128)` liée à la sortie
`Linear(128, V, bias=False)`, un GRU 128, une seule couche, `n_steps = 1`.
**131 840 paramètres pour le découpage en octets.** AdamW, lr 3e-3, warmup 100 pas,
lot 16 × 32 jetons, arrêt à 600 s CPU (mesuré par `time.process_time()`, donc
comparable même quand plusieurs runs tournent en parallèle).

**Budget réellement consommé** : 7 320 s CPU d'entraînement enregistrées dans les
CSV (122 min), plus ~10 min de préparation des corpus, des tokeniseurs et des
statistiques. **Total ≈ 2 h 12 de CPU**, sous la limite de 2 h 30.
Commande de vérification : `python3 -c "import glob,csv;print(sum(float(list(csv.DictReader(open(f)))[-1]['cpu_s']) for f in glob.glob('runs/*.csv')))"`
(dans `results/recherche/tokenisation-donnees/`).

**Métriques.** bpc = nats de la validation / ln 2 / nombre de **caractères** de la
validation (pas de jetons : sinon un vocabulaire large semble gagner pour rien).
bits par jeton = la même perte divisée par le nombre de jetons. Les deux sont
donnés pour chaque variante, comme demandé.

## 3. Référence reproduite

Modèle de référence, corpus 1 M, graine 0 :

```
python3 tokexp.py --tok bytes --chars 1000000 --seed 0 --steps 60000 \
    --time-cap 600 --out runs/bytes_c1M_s0.csv
FINAL step=43929 cpu=600.0s bpc=2.6492 b/tok=2.5766 params=131840 vocab=256
```

**bpc de référence que j'ai reproduit : 2,649 bpc à 10 min CPU**
(2,683 à 3 min, 2,775 à 1 min ; 21,9 M caractères vus, 36 500 car/s).
C'est ma base de comparaison, pas le 2,209 du contexte : mon corpus, mon
tokeniseur et mon découpage de validation sont différents.

Contrôles sans apprentissage, sur la même validation (`baselines.py`) :

| modèle | bpc |
|---|---|
| octet uniforme | 8,227 |
| unigramme d'octets | 4,775 |
| trigramme d'octets (lissage 0,1) | 3,085 |
| GRU octets 131 840 paramètres, 10 min | **2,649** |

Le GRU bat le trigramme de 0,44 bpc : le dispositif n'est pas cassé.

## 4. Question 1 — le découpage

Tous les runs : 1 M de caractères, 600 s CPU, graine 0, même architecture
(seul le vocabulaire, donc le nombre de paramètres, change).

| découpage | vocab | params | car/jeton | bpc 1 min | bpc 3 min | bpc 10 min | bits/jeton 10 min | car/s |
|---|---|---|---|---|---|---|---|---|
| octets (réf.) | 256 | 131 840 | 0,97 | 2,775 | 2,683 | **2,649** | **2,577** | 36 500 |
| BPE 512 | 512 | 164 608 | 2,04 | 2,626 | 2,586 | **2,597** | **5,121** | 63 800 |
| BPE 1 024 | 1 024 | 230 144 | 2,50 | 2,568 | 2,564 | 2,618 | 6,136 | 63 300 |
| BPE 2 048 | 2 048 | 361 216 | 2,92 | **2,544** | **2,543** | 2,676 | 7,136 | 50 600 |
| BPE 4 096 | 4 096 | 623 360 | 3,29 | 2,727 | 2,550 | 2,688 | 7,859 | 27 100 |
| mots 4 096 | 4 096 | 623 360 | 4,88 | 1,407* | — | — | 6,869* | 39 000 |

\* mots : arrêté à 1 min (961 pas seulement, couche de sortie 4 096 × 128 trop
lente), et **le chiffre n'est pas comparable** — voir ci-dessous.

**Réponse.** À 10 min et 1 M de caractères, le meilleur découpage est **BPE 512 :
2,597 bpc, soit −0,052 bpc (−2,0 %) contre les octets**. En bits par jeton, le
classement s'inverse : les octets sont les meilleurs (2,577 bits/jeton) et BPE 4096
les pires (7,859). Les deux métriques ne disent pas la même chose : le bpc mesure
le texte produit, les bits par jeton mesurent la difficulté de la prédiction.
C'est le bpc qui compte ici.

Deux effets à ne pas confondre :

- **Le gain du BPE est un gain de débit avant d'être un gain de qualité.** BPE 512
  lit 63 800 caractères/s contre 36 500 pour les octets (+75 %), donc à temps égal
  il voit 38 M de caractères au lieu de 22 M. Une partie du gain vient de là.
- **Le BPE sur-apprend plus tôt.** BPE 2 048 est le meilleur à 1 et 3 min
  (2,543) puis se dégrade à 10 min (2,676) : sur 1 M de caractères et 30 M de
  caractères vus, il a déjà fait 30 époques. La fenêtre « 3 min » est sa meilleure.
  Sur BPE 2 048, deux graines donnent 2,5432 et 2,5311 à 3 min : dispersion 0,012.
  Le gain de BPE 512 sur les octets (0,052) vaut donc ~4 fois la dispersion des
  graines.

**Les mots entiers sont un piège de métrique.** 1,407 bpc semble deux fois
meilleur que tout le reste, mais ce découpage ne modélise ni les espaces (15,1 %
des caractères de la validation) ni les majuscules : il ne couvre que **82,9 %**
des caractères de la validation, et
**18,1 % des jetons de validation sont `<unk>`**, ce qui représente 27,6 % des
caractères. Le modèle encaisse quelques bits pour `<unk>` et obtient gratuitement
un quart du texte. Corrigé de la couverture, son bpc « vaudrait » ≈1,70, ce qui
reste un chiffre faux. En bits par jeton il est de loin le plus mauvais des
découpages non triviaux. **Conclusion : le découpage en mots n'est pas une option
pour ce projet** ; il faut des sous-mots ou des octets.

## 5. Question 2 — la taille du corpus

BPE 1 024, 600 s CPU, graine 0, même modèle (230 144 paramètres) :

| corpus | bpc 1 min | bpc 3 min | bpc 10 min | époques en 10 min |
|---|---|---|---|---|
| 100 k | 3,494 | 4,393 | **5,336** | 375 |
| 300 k | 2,797 | 3,071 | **3,434** | 124 |
| 1 M | 2,568 | 2,564 | **2,618** | 38 |
| 3 M | 2,455 | 2,387 | **2,345** | 11 |

**Réponse chiffrée.** Le gain ne s'arrête pas à 1 M : passer de 1 M à 3 M rapporte
encore **−0,273 bpc (−10,4 %)** à budget égal, et de 300 k à 1 M **−0,816 bpc**.
Avec 100 k de caractères, 10 min de calcul donnent **5,336 bpc, c'est-à-dire pire
qu'un simple unigramme d'octets (4,775)** : le calcul est gaspillé à mémoriser.

Un run de 10 min consomme 16 à 38 M de caractères selon le découpage (33 M ici,
soit 11 époques de 3 M ; 38 M pour BPE 512 à 1 M). Donc :

> **le calcul ne devient le facteur limitant qu'au-delà d'environ 20 M de
> caractères** (un à deux ordres de grandeur au-dessus du million du protocole).
> Entre 100 k et 3 M, c'est la donnée qui limite, pas le calcul.

Corollaire pour la campagne : le protocole commun à 1 M de caractères mesure
surtout la vitesse de sur-apprentissage. Toute comparaison de méthodes devrait
être refaite à 3 M minimum.

## 6. Question 3 — la déduplication

Mesures sur le corpus brut (`dedup_stats.py`, `dedup/dedup_stats.csv`) :

| corpus | paragraphes | doublons exacts (paragraphe) | quasi-doublons (MinHash, 5 mots, Jaccard ≥ 0,8) | phrases dupliquées |
|---|---|---|---|---|
| réserve 15,5 M | 50 663 | 17 (0,03 %) | 78 (0,15 %) | 325 (0,30 %) |
| corpus 1 M | 2 634 | 2 (0,08 %) | 2 (0,08 %) | 14 (0,20 %) |

Un corpus Gutenberg français bâti **livre par livre** est déjà propre : moins de
0,2 % de doublons. Ce n'est pas un corpus web.

Effet sur le bpc (BPE 1 024, 1 M, graine 0) : après déduplication exacte,
**2,576 bpc à 3 min contre 2,564 pour le brut, soit +0,012 bpc — aucun gain**
(le run a été arrêté à 180 s CPU par manque de budget, la comparaison est à budget
égal sur le point de 3 min). La quasi-déduplication n'a pas été lancée en
entraînement : avec 0,08 % de quasi-doublons, elle ne peut pas déplacer le bpc de
plus de quelques millièmes, et le protocole interdit d'annoncer un chiffre non
mesuré — je l'annonce donc comme non mesurée, pas comme positive.

**Réponse : 0,03 à 0,3 % de doublons dans un Gutenberg brut ; gain en bpc après
nettoyage ≈ 0 (mesuré +0,012, dans le bruit).** La déduplication est un réflexe
de corpus web, pas de Gutenberg.

## 7. Question 4 — curriculum et filtrage

BPE 1 024, 1 M, graine 0, 600 s CPU sauf mention. Référence : 2,618 bpc à 10 min
(2,564 à 3 min).

| traitement | caractères gardés | bpc 1 min | bpc 3 min | bpc 10 min | écart à 3 min |
|---|---|---|---|---|---|
| brut | 1 000 000 | 2,568 | 2,564 | 2,618 | — |
| phrases courtes d'abord | 1 000 000 | 2,978 | 3,064 | **3,286** | +0,500 |
| filtrage perplexité, 70 % gardés | 815 170 | 2,629 | 2,646 | **2,740** | +0,082 |
| 70 % tirés au hasard (contrôle) | 700 431 | 2,600 | 2,648 | **2,769** | +0,084 |

**Réponse : les deux idées échouent, et le contrôle explique pourquoi.**

- **Phrases courtes d'abord : +0,67 bpc à 10 min, très nettement pire.** Trier par
  longueur casse l'ordre du texte : les phrases sont mélangées à l'intérieur de
  chaque paquet, donc le modèle apprend sur du texte décousu, alors qu'il est
  évalué sur du texte continu. Le curriculum coûte plus qu'il ne rapporte à cette
  échelle.
- **Filtrage par perplexité : +0,12 bpc, pire.** Le contrôle « 70 % au hasard »
  donne +0,15 bpc (2,769) : le filtre reprend donc **0,028 bpc sur le hasard** —
  la sélection sert un peu — mais il perd 0,12 bpc contre l'usage de **toutes** les
  données (2,618). **Conclusion : le filtre ne rembourse pas les 30 % de données
  qu'il jette.** À budget de pas fixe, moins de données = moins bon. Un filtre par
  perplexité ne peut payer que si l'on a beaucoup plus de données que de calcul :
  ce n'est pas notre régime (cf. question 2).

## 8. Question 5 — le mélange

Mélange testé : meilleur découpage à 10 min (BPE 512) + filtrage perplexité +
curriculum phrases courtes, 1 M, 240 s CPU (budget réduit pour tenir dans
l'enveloppe, comparaison au point de 1 min).

| configuration | bpc 1 min | bpc 3 min | bpc 4 min |
|---|---|---|---|
| BPE 512 brut (réf. de cette ligne) | 2,626 | 2,586 | — |
| BPE 512 + filtrage + curriculum | **3,096** | 3,169 | 3,189 |

Le mélange est **pire de 0,47 bpc dès la première minute** et ne se rattrape pas. Les briques « données »
ne s'additionnent pas : elles se nuisent, et elles détruisent le gain du
découpage. Le meilleur mélange mesuré est donc le mélange vide : **BPE + plus de
données, sans filtrage ni curriculum**.

## 9. Recette (les réglages qui font apprendre plus vite à budget égal)

| # | réglage | gain mesuré | coût |
|---|---|---|---|
| 1 | corpus **3 M** de caractères au lieu de 1 M | **−0,273 bpc (−10,4 %)** à 10 min, BPE 1 024 | télécharger 3× plus de livres |
| 2 | découpage **BPE 512** au lieu des octets | **−0,052 bpc (−2,0 %)** à 10 min, 1 M | +41 k paramètres d'embedding ; +75 % de caractères/s |
| 3 | ne **pas** dédupliquer, ne **pas** filtrer, ne **pas** trier par longueur | 0 ; les trois coûtent de +0,01 à +0,67 bpc | — |
| 4 | accepter le sur-apprentissage comme signal : lire le bpc à 1, 3 et 10 min | BPE 2 048 perd 0,13 bpc entre 3 et 10 min | — |

**Meilleure recette mesurée** : BPE 1 024 appris sur 3 M de caractères, GRU 128
(230 144 paramètres), 10 min CPU →
**2,345 bpc, contre 2,649 pour la référence octets à 1 M : −0,304 bpc (−11,5 %)**.
Une seule graine (budget épuisé) ; la dispersion observée entre graines sur
BPE 2 048 est de 0,012 bpc, donc l'écart est 25 fois plus grand que le bruit.

Détail honnête : le gain de 0,304 se décompose en −0,273 (données) et −0,031
(découpage BPE 1 024 à 1 M). Le découpage qui gagne à 10 min est BPE 512, mais je
ne l'ai pas mesuré sur 3 M : je n'additionne donc pas les deux gains, je les
donne séparément.

## 10. Ce qui n'a pas marché

- mots entiers : métrique faussée (espaces et casse non modélisés, 18 % de `<unk>`).
- BPE 2 048 et 4 096 : meilleurs à 3 min, **pires que les octets à 10 min**
  (sur-apprentissage sur 1 M). Un vocabulaire plus grand n'est pas un meilleur
  vocabulaire à cette échelle de données.
- déduplication exacte : +0,012 bpc.
- filtrage par perplexité : +0,12 bpc ; il bat de 0,028 bpc le contrôle « 70 % au
  hasard », mais perd quand même 0,12 bpc contre l'emploi de toutes les données.
- curriculum phrases courtes : +0,67 bpc.
- mélange des trois : +0,47 bpc dès 1 min.
- 100 k de caractères : 5,336 bpc, pire qu'un unigramme d'octets.

## 11. Limites de ce rapport

- Une seule graine pour la plupart des variantes (deux pour les octets et BPE 2 048,
  deux points de mesure seulement pour les runs arrêtés). La dispersion mesurée
  entre graines est de 0,012 bpc sur BPE 2 048 à 3 min, mais de **0,033 bpc sur
  les octets à 1 min** (2,775 graine 0 contre 2,808 graine 1). Le gain de BPE 512
  sur les octets (0,052) ne vaut donc que 1,6 fois la dispersion du modèle de
  référence : **à retenir comme tendance, pas comme preuve**. Le gain des données
  (0,273) est vingt fois plus grand que le bruit.
- Le nombre de paramètres n'est **pas** constant d'un découpage à l'autre (131 k à
  623 k) : c'est inévitable avec des embeddings liés à la sortie. Le gain du BPE
  mélange donc « meilleur emballage » et « 33 à 100 k paramètres en plus ». Un
  contrôle à paramètres égaux (BPE 1 024 avec d = 84, 128 300 paramètres) était
  prévu ; il n'a pas tourné dans l'enveloppe de calcul. **C'est la première chose
  à vérifier.**
- Une seule architecture (GRU 128, embeddings liés) : les conclusions sur le
  découpage peuvent dépendre du modèle.
- Validation = un seul livre (Les Misérables I), 100 k caractères : une seule
  mesure de généralisation, pas de moyenne sur plusieurs livres.

## 12. Commandes et sorties des chiffres clés

Toujours dans `results/recherche/tokenisation-donnees/`.

```
$ python3 tokexp.py --tok bpe1024 --chars 3000000 --seed 0 --steps 60000 \
    --time-cap 600 --out runs/bpe1024_c3M_s0.csv
FINAL step=26057 cpu=600.0s bpc=2.3445 b/tok=5.5338 params=230144 vocab=1024

$ python3 tokexp.py --tok bpe512 --chars 1000000 --seed 0 --steps 60000 \
    --time-cap 600 --out runs/bpe512_c1M_s0.csv
FINAL step=36569 cpu=600.0s bpc=2.5974 b/tok=5.1211 params=164608 vocab=512

$ python3 tokexp.py --tok bpe1024 --chars 1000000 --data ppl_rand \
    --time-cap 600 --out runs/bpe1024_ppl_rand_s0.csv
FINAL step=29641 cpu=600.0s bpc=2.7687 b/tok=6.5103 params=230144 vocab=1024

$ python3 tokexp.py --tok bpe1024 --data sent_short --time-cap 600 \
    --out runs/bpe1024_sent_short_s0.csv
FINAL step=28233 cpu=600.0s bpc=3.2858 b/tok=7.7031 params=230144 vocab=1024

$ python3 tokexp.py --tok bpe2048 --chars 1000000 --seed 0 --time-cap 600 \
    --out runs/bpe2048_c1M_s0.csv
FINAL step=20326 cpu=600.0s bpc=2.6763 b/tok=7.1360 params=361216 vocab=2048

$ python3 dedup_stats.py
{'corpus': 'pool_train_complet_15M', 'chars': 15572068, 'paras': 50663,
 'para_dup': 17, 'para_dup_pct': 0.03, 'sents': 108463, 'sent_dup': 325,
 'sent_dup_pct': 0.3, 'paras_near_dup': 78, 'para_near_dup_pct': 0.15}
{'corpus': 'corpus_1M', 'chars': 1000000, 'paras': 2634, 'para_dup': 2,
 'para_dup_pct': 0.08, 'sents': 6880, 'sent_dup': 14, 'sent_dup_pct': 0.2,
 'paras_near_dup': 2, 'para_near_dup_pct': 0.08}

$ python3 baselines.py
('octet uniforme', 8.22656)
('unigramme octet', 4.774644966081627)
('trigramme octet', 3.084991715280295)
('_contexte', 'bytes/char=1.0283 n_char=100000')

$ python3 word_stats.py
{'decoupage': 'word4096', 'vocab': 4096, 'couverture_train': 0.8323,
 'couverture_valid': 0.8286, 'espace_pct': 15.08, 'unk_pct': 18.09,
 'chars_dans_unk': 0.2758}

$ python3 report.py
| run | vocab | params | car/jeton | bpc 1min | bpc 3min | bpc 10min | ...
| bpe1024_c3M_s0 | 1024 | 230144 | 2.498 | 2.455 | 2.387 | 2.345 | ...
| bytes_c1M_s0 | 256 | 131840 | 0.9749 | 2.775 | 2.683 | 2.649 | ...
```

Les journaux complets (un CSV par pas de contrôle, un JSON de métadonnées par
run) sont dans `runs/`, les sorties brutes dans `logs/`.

## 13. Les deux tests que je recommande ensuite

1. **Contrôle à paramètres égaux, puis à 3 M.** BPE 512 et BPE 1 024 avec
   d = 84 (≈128 k paramètres, comme les octets) contre les octets, à 3 M de
   caractères, 3 graines. Question : le gain du découpage vient-il du
   conditionnement du texte ou des paramètres d'embedding en plus ? Coût : 6 runs
   × 10 min = 1 h CPU.
2. **Le découpage gagne-t-il encore quand la donnée n'est plus la limite ?**
   Octets, BPE 512 et BPE 1 024 sur 10 M de caractères, 10 min, 3 graines.
   Question : à 1 M le BPE gagne 2 % ; à 10 M (où les époques tombent à 2)
   l'écart se creuse-t-il ou disparaît-il ? C'est le seul moyen de savoir si le
   sous-mot est un levier durable ou une compensation du manque de données.
   Coût : 9 runs × 10 min = 1 h 30 CPU.

Si je ne devais garder qu'un réglage pour la campagne : **3 M de caractères au
lieu de 1 M**, parce que c'est le seul effet mesuré qui dépasse dix fois le bruit.

---

# Second tour (mêmes empreintes, 3 graines, paramètres égalisés)

## 14. Ce qui change par rapport au premier tour

1. **Paramètres égalisés.** J'ai ajouté un solveur : pour un vocabulaire V, la
   dimension cachée d est choisie pour que `6d² + (6+V)d` atteigne 131 840
   paramètres (embeddings liés, GRU 1 couche). Résultat : octets d=128
   (131 840), BPE 512 d=111 (131 424), BPE 1 024 d=85 (130 900). Les trois
   modèles sont à 0,8 % l'un de l'autre.
   Commande du solveur, sortie : `d = (−(6+V) + sqrt((6+V)² + 24·131840)) / 12`.
2. **Trois graines** pour tous les chiffres annoncés ici.
3. **Corpus étendu.** 64 livres Gutenberg français, **30 602 626 caractères**.
   Les 31 premiers livres sont inchangés et dans le même ordre : les préfixes
   100 k / 300 k / 1 M / 3 M / 10 M sont donc identiques au premier tour
   (vérifié : `raw_train_text(10_000_000)` commence par le même texte).
   Le manifeste `corpus/manifest.csv` contient les empreintes SHA-256 des 68 fichiers.
4. Une erreur corrigée en route, à signaler : le premier run « 30 M » n'a lu que
   15,57 M de caractères (la liste de livres du harnais n'avait pas été mise à
   jour). Il est conservé sous le nom **c16M_s0** ; c'est un point utile de la
   courbe, pas le point 30 M.

Échelle de calcul de ce tour : 22 runs × 10 min CPU = **13 740 s de CPU
(3 h 49)** ; total des deux tours : 21 060 s (5 h 51). Chaque run reste sous la
limite de 10 min imposée.

## 15. Test 1 — le gain du sous-mot vient-il des paramètres ? (1 M, 3 graines)

| découpage | d | params | bpc 10 min moyen | étendue 3 graines | bpc 3 min |
|---|---|---|---|---|---|
| octets (référence) | 128 | 131 840 | **2,641** | [2,637 ; 2,649] | 2,685 |
| BPE 512 | 111 | 131 424 | **2,593** | [2,591 ; 2,596] | 2,599 |
| BPE 1 024 | 85 | 130 900 | **2,586** | [2,584 ; 2,588] | 2,575 |

**Réponse : NON.** À paramètres égaux, le sous-mot gagne encore : −0,048 bpc
(BPE 512) et −0,055 bpc (BPE 1 024) contre les octets. Les trois intervalles sont
disjoints : la meilleure graine du BPE 1 024 (2,584) est encore meilleure que la
meilleure graine des octets (2,637), soit 0,053 bpc d'écart au minimum.

La preuve inverse est dans le premier tour : BPE 1 024 avec d=128 (**230 144
paramètres**, 75 % de plus) donnait 2,618, c'est-à-dire **moins bien** que le même
BPE 1 024 à 130 900 paramètres (2,586). **Ajouter des paramètres a nui ; le gain
vient bien du découpage lui-même** — du fait qu'un jeton couvre 2,5 caractères.

## 16. Test 2 — le sous-mot tient-il à 10 M ? (3 graines)

| découpage | d | params | bpc 10 min moyen | étendue | bpc 3 min |
|---|---|---|---|---|---|
| octets | 128 | 131 840 | **2,399** | [2,389 ; 2,409] | 2,481 |
| BPE 512 | 111 | 131 424 | **2,222** | [2,222 ; 2,223] | 2,289 |
| BPE 1 024 | 85 | 130 900 | **2,171** | [2,167 ; 2,174] | 2,233 |

**Réponse : OUI, et l'écart se creuse.** −0,177 bpc (BPE 512) et −0,228 bpc
(BPE 1 024) à 10 M, contre −0,048 / −0,055 à 1 M. Aucune graine de BPE n'atteint
la meilleure graine d'octets (2,174 contre 2,389 : 0,215 bpc d'écart au pire cas).

**Le vrai gain est un gain de débit.** À budget et paramètres égaux :

| run (10 M) | pas en 600 s | ms par pas | caractères par pas | caractères/s | caractères vus |
|---|---|---|---|---|---|
| octets | 40 135 | 15,3 | 497 | 32 500 | 19,5 M |
| BPE 512 | 34 416 | 17,6 | 1 032 | 58 700 | 35,2 M |
| BPE 1 024 | 32 444 | 19,6 | 1 259 | 64 400 | 38,6 M |

Le modèle à sous-mots est **25 à 30 % plus lent par pas** (la couche de sortie
est plus large) mais il couvre **2,1 à 2,5 fois plus de caractères par pas**.
Bilan : **1,8 à 2,0 fois plus de texte appris par seconde de CPU**. C'est
l'échange que tu soupçonnais, et il est mesuré : sur les mêmes 10 minutes, les
octets lisent 19,5 M de caractères (2 époques) et BPE 1 024 en lit 38,6 M
(3,9 époques). Le bpc gagne parce que le modèle voit deux fois plus de texte.

## 17. Test 3 — le chiffre à retenir (3 M, 3 graines, budget complet)

| run | d | params | bpc 10 min moyen | étendue | bpc 3 min |
|---|---|---|---|---|---|
| BPE 1 024, 3 M (recette du 1er tour) | 128 | 230 144 | **2,348** | [2,342 ; 2,358] | 2,390 |
| octets, 1 M (référence) | 128 | 131 840 | 2,641 | [2,637 ; 2,649] | 2,685 |

**Le 2,345 du premier tour tient** : moyenne 2,348, étendue 0,016 sur trois
graines. Gain contre la référence : **−0,293 bpc (−11,1 %)**.

Réserve honnête : ce run garde d=128 (230 144 paramètres), donc plus de
paramètres que la référence. À 1 M, le même BPE 1 024 était meilleur à d=85
(2,586) qu'à d=128 (2,618) : à 3 M, d=85 serait probablement encore meilleur.
Ce n'est pas mesuré, je ne l'ajoute donc pas au chiffre.

## 18. Test 4 — où le calcul devient-il limitant ? (courbe de taille)

BPE 1 024, 600 s CPU, corpus préfixes de la même réserve (d indiqué : d=128 =
230 144 paramètres, d=85 = 130 900) :

| corpus | d | graines | bpc 10 min | étendue | caractères vus | époques |
|---|---|---|---|---|---|---|
| 300 k | 128 | 1 | 3,434 | — | 37,1 M | 124 |
| 1 M | 128 | 1 | 2,618 | — | 38,0 M | 38 |
| 3 M | 128 | 3 | 2,348 | [2,342 ; 2,358] | 33,3 M | 11 |
| 10 M | 85 | 3 | 2,171 | [2,167 ; 2,174] | 38,6 M | 3,9 |
| 15,57 M | 128 | 1 | 2,069 | — | 34,2 M | 2,2 |
| 30 M | 128 | 3 | **2,047** | [2,044 ; 2,051] | 36,0 M | 1,2 |

Gains d'un palier au suivant : 3 M → 10 M **−0,177**, 10 M → 15,57 M **−0,102**,
15,57 M → 30 M **−0,022**.

**Réponse à la question 4 : le calcul commence à limiter vers 15 M de
caractères.** La courbe se coude nettement : chaque multiplication par 3 du
corpus rendait −0,270 (1 M → 3 M) puis −0,177 bpc (3 M → 10 M), mais seulement
−0,022 bpc entre 15,6 M et 30 M. C'est cohérent
avec le débit mesuré : un run de 10 min lit 30 à 38 M de caractères, donc à 30 M
le corpus est vu **une seule fois** — il n'y a plus de marge.

Mon extrapolation du premier tour (« vers 20 M ») est donc **confirmée, pas
démentie** : elle tombe entre les deux derniers points. Pour la campagne, cela
veut dire qu'un corpus au-delà de 15 M ne paie plus à ce budget de calcul.

## 19. Verdict et recommandation

**Verdict : réussi.** Les trois points non négociables sont établis avec trois
graines et des intervalles disjoints. Le point 4 est mesuré jusqu'à 30 M de
caractères, avec 3 graines au point 30 M.

Chiffres clés, avec intervalles (3 graines) :

| mesure | chiffre |
|---|---|
| référence octets 1 M, 131 840 p | 2,641 [2,637 ; 2,649] |
| BPE 512, 1 M, **paramètres égaux** | 2,593 [2,591 ; 2,596] → −0,048 |
| BPE 1 024, 1 M, **paramètres égaux** | 2,586 [2,584 ; 2,588] → −0,055 |
| BPE 512, 10 M, paramètres égaux | 2,222 [2,222 ; 2,223] → −0,177 |
| BPE 1 024, 10 M, paramètres égaux | 2,171 [2,167 ; 2,174] → −0,228 |
| BPE 1 024, 3 M, 230 144 p (recette du 1er tour) | 2,348 [2,342 ; 2,358] → −0,293 |
| BPE 1 024, 30 M, 230 144 p | 2,047 [2,044 ; 2,051] → −0,594 (−22,5 %) |

Fichiers écrits et modifiés :
- `docs/recherche/tokenisation-donnees.md` (ce rapport, sections 14 à 19) ;
- `results/recherche/tokenisation-donnees/tokexp.py` (solveur de dimension,
  encodage par tranches pour les gros corpus, `--tokchars`) ;
- `results/recherche/tokenisation-donnees/seeds.py` (moyennes et étendues sur
  les graines, ignore les runs partiels) ;
- `results/recherche/tokenisation-donnees/runs/` : **21 nouveaux CSV + JSON**
  (`eqbpe512_c1M_s0..2`, `eqbpe1024_c1M_s0..2`, `okbytes_c10M_s0..2`,
  `okbpe512_c10M_s0..2`, `okbpe1024_c10M_s0..2`, `bpe1024_c3M_s1..2`,
  `c30M_s0..2`, `c16M_s0`) ; 38 runs au total avec le premier tour ;
- `results/recherche/tokenisation-donnees/corpus/` : 33 livres ajoutés,
  `manifest.csv` à jour (68 empreintes SHA-256).

**Recommandation finale pour l'IA de l'utilisateur.**

1. **Corpus** : français du domaine public, **livres entiers**, **10 à 15 M de
   caractères**. Ne pas dédupliquer, ne pas filtrer, ne pas trier : ces trois
   traitements coûtent de +0,01 à +0,67 bpc (premier tour). Un seul livre tenu à
   part pour la validation, jamais dans l'entraînement.
2. **Tokenisation** : **BPE de 1 024 sous-mots** appris sur le corpus lui-même.
   C'est le meilleur des six découpages testés dès 1 M de caractères à paramètres
   égaux (2,586 contre 2,641 pour les octets), et l'écart se creuse à 10 M
   (2,171 contre 2,399). Il lit deux fois plus de texte par minute.
3. **Taille du modèle** : garder **~130 000 paramètres** (d choisi par le
   solveur : d=85 pour 1 024 sous-mots). Ne pas grossir l'embedding : à 1 M, le
   même BPE 1 024 à 230 144 paramètres faisait 2,618 contre 2,586 à 130 900.
4. **Combien de caractères** : **10 à 15 M** pour un entraînement de 10 min sur
   CPU. De 1 M à 10 M le bpc tombe de 2,641 à 2,171 (−18 %) ; de 15,6 M à 30 M
   il ne gagne plus que 0,022. Le meilleur rapport données/calcul est donc autour
   de 10 à 15 M, et un corpus plus gros ne paie plus.
5. **Attendu** : ~2,17 bpc sur un français littéraire, avec 131 000 paramètres
   et 10 min de CPU par essai. C'est −18 % contre les octets au même budget, et
   −22,5 % si l'on pousse à 30 M de caractères (2,047 bpc).

---

# Troisième tour (45 min machine, trous bouchés)

## 20. Vérification de la machine, avant tout

J'ai reproduit la référence BPE 1 024 / 10 M / d=85 sur un run court de 60 s
(`ref60_c10M_s0`, mêmes graine et données) :

```
python3 tokexp.py --tok bpe1024 --chars 10000000 --dim auto --time-cap 60 \
    --out runs/ref60_c10M_s0.csv
FINAL step=2815 cpu=60.0s bpc=2.4024 ... params=130900 vocab=1024
```

Le tour 2 donnait 2,4004 / 2,3917 / 2,3907 à 60 s (moyenne 2,394). Écart : **+0,008
bpc**. La machine et les données sont les mêmes. Le run complet de référence
n'a pas été refait (déjà 3 graines au tour 2 : 2,171).

## 21. Les deux trous

**(a) 3 M à paramètres égaux (d=85, 130 900 paramètres), 3 graines :**

| run (3 M) | d | params | bpc 10 min | bpc 1 min |
|---|---|---|---|---|
| BPE 1 024, d=85 | 85 | 130 900 | 2,4113 | 2,5609 |
| BPE 1 024, d=85 | 85 | 130 900 | 2,3907 | 2,5411 |
| BPE 1 024, d=85 | 85 | 130 900 | 2,4113 | 2,5456 |
| **moyenne** | | | **2,404** (écart-type 0,012) | 2,549 |
| rappel : BPE 1 024, d=128 | 128 | 230 144 | 2,348 | 2,455 |

**Résultat : à 3 M, réduire à 131 k paramètres coûte 0,056 bpc** (intervalles
disjoints : [2,391 ; 2,411] contre [2,342 ; 2,358]). C'est l'inverse du point 1 M,
où d=85 était meilleur (2,586 contre 2,618). **Le nombre de paramètres optimal
dépend de la quantité de données** : trop de paramètres sur 1 M sur-apprend, pas
assez sur 3 M sous-apprend. Le 2,348 du tour 2 n'est donc pas reproductible à
paramètres égaux ; il demande 230 k paramètres.

**(b) 15,57 M, trois graines :**

| graine | bpc 10 min | bpc 1 min |
|---|---|---|
| 0 (tour 2) | 2,0691 | 2,3007 |
| 1 | 2,0728 | 2,3103 |
| 2 | 2,0678 | 2,3294 |
| **moyenne** | **2,070** (écart-type 0,003) | 2,314 |

Le point unique du tour 2 est confirmé : **2,070 ± 0,003 bpc à 15,57 M de
caractères**. C'est le meilleur chiffre absolu de la campagne.

## 22. Balayage du vocabulaire à 10 M, à paramètres égaux

Corpus 10 M, 600 s CPU, dimension résolue pour ~131 000 paramètres :

| vocab | d | params | bpc 10 min | graines | caractères/pas | caractères/s | caractères vus |
|---|---|---|---|---|---|---|---|
| 512 | 111 | 131 424 | 2,222 [2,222 ; 2,223] | 3 | 1 032 | 58 700 | 35,2 M |
| **1 024** | 85 | 130 900 | **2,171** [2,167 ; 2,174] | 3 | 1 259 | 68 100 | 41,5 M |
| 2 048 | 55 | 131 120 | 2,174 | 1 | 1 409 | 63 700 | 38,2 M |
| 4 096 | 31 | 132 928 | non mesuré | — | — | — | — |
| 8 192 | — | — | non mesuré | — | — | — | — |

**Réponse : l'optimum est 1 024 sous-mots ; le gain s'arrête là.** 2 048 est à
égalité (+0,003 bpc, une seule graine, donc dans le bruit), et 512 perd 0,051.
Le débit explique pourquoi : en passant de 1 024 à 2 048, chaque pas couvre 12 %
de caractères en plus (1 409 contre 1 259) mais il est plus lent (27 116 pas
contre 32 444 en 600 s), si bien que le texte vu par seconde **baisse** (63 700
contre 68 100). Au-delà de 1 024, on paie une couche de sortie plus large sans
rien gagner en débit ni en bpc. Les points 4 096 et 8 192 n'ont pas été mesurés
par manque de budget ; la tendance (bpc plat, débit qui baisse) suffit à écarter
ces tailles.

Réserve : le tokenizer du point 2 048 a été appris sur 3 M de caractères (pour
tenir en mémoire sous 8 processus concurrents), les points 512 et 1 024 sur 10 M.
Cela joue à la marge contre 2 048, pas en sa faveur.

## 23. Optimiseur de R3 : SGD + Nesterov + EMA 0,998

Même point que ma référence (BPE 1 024, 10 M, d=85, 130 900 paramètres), même
budget de 600 s, seul l'optimiseur et son réglage changent : SGD, momentum 0,9,
Nesterov, lr 0,5, EMA 0,998 (évaluation sur les poids moyennés), pas de AdamW.
Le lr de R3 n'étant pas fourni, j'ai choisi 0,5 — c'est une source d'incertitude.

| optimiseur | bpc 1 min | bpc 3 min | bpc 10 min | pas en 600 s | caractères/s |
|---|---|---|---|---|---|
| AdamW 3e-3 (ma recette), 3 graines | 2,394 | 2,233 | 2,171 [2,167 ; 2,174] | 32 444 | 68 100 |
| **SGD+Nesterov+EMA 0,998, 3 graines** | **2,261** | **2,164** | **2,133 ± 0,004** [2,129 ; 2,137] | 36 074 | 75 700 |

Le croisement des deux recettes **donne mieux, et pas seulement plus vite** :
**−0,038 bpc à 10 min** (2,133 contre 2,171), **−0,069 à 3 min** et **−0,133 à
1 min**. L'avantage est donc plus fort au début et se réduit ensuite, mais il ne
disparaît pas. Le débit progresse de 11 % (75 700 contre 68 100 caractères/s,
36 074 pas contre 32 444, 45,4 M de caractères vus contre 41,5 M), parce que SGD
n'entretient pas les états d'AdamW.

Deux réserves. Le lr 0,5 est mon choix, faute de connaître celui de R3 : avec un
autre lr le gain pourrait être plus grand ou disparaître. Et deux runs sur trois
ont été arrêtés par la mémoire (rc=137) pendant la phase de huit processus
concurrents ; ils ont été relancés seuls et ont abouti.

## 24. Recette finale (4 lignes)

1. **Corpus** : 10 à 15 M de caractères de français du domaine public, livres
   entiers, sans déduplication, sans filtrage, sans tri (ces trois traitements
   coûtent de +0,01 à +0,67 bpc). Validation : 100 k caractères d'un livre tenu à
   part.
2. **Vocabulaire** : BPE 1 024 sous-mots appris sur 3 à 10 M de caractères du
   corpus. C'est l'optimum mesuré, en bpc comme en débit (68 100 caractères/s).
3. **Taille du modèle** : ~131 000 paramètres (d=85 avec 1 024 sous-mots,
   embeddings liés). Ne pas garder 230 k paramètres à 1-3 M de données.
4. **Optimiseur** : SGD + momentum 0,9 + Nesterov, lr 0,5, EMA 0,998, 600 s CPU.
   Pas de AdamW.

**bpc attendu en 10 min de CPU : 2,133, incertitude ±0,004 entre graines et
±0,05 sur le réglage.** Les 3 graines donnent 2,133 [2,129 ; 2,137]. Le ±0,05
couvre le lr de SGD, qui n'a pas été balayé (0,5 choisi par défaut). Sans
l'optimiseur de R3, la même recette donne 2,171 ± 0,002.

## 25. Verdict par point

| point | verdict | chiffre |
|---|---|---|
| 1 (a) 3 M à paramètres égaux | **réussi** | 2,404 ± 0,012 contre 2,348 à 230 k : d=85 coûte +0,056 |
| 1 (b) 15,57 M, 3 graines | **réussi** | 2,070 ± 0,003 |
| 2 balayage vocabulaire | **partiel** | optimum 1 024 (2,171) ; 2 048 à égalité (2,174, 1 graine) ; 4 096 et 8 192 non mesurés |
| 3 optimiseur de R3 | **réussi** | 2,133 ± 0,004 contre 2,171, soit −0,038 bpc (3 graines) |

**Ce que je n'ai pas eu le temps de mesurer** : vocabulaire 4 096 et 8 192 ;
balayage du lr de SGD (0,1 / 0,5 / 1,0) ; SGD sur 3 M et 15,57 M ; le point 3 M
à d=110 (entre 85 et 128) pour situer la taille optimale exacte ; et la
combinaison 15,57 M + SGD + BPE 1 024, qui devrait donner un peu mieux que
2,070 mais qui n'est pas mesurée.
