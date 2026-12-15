# Apprendre sans gradient — ce qui est vraiment acquis en un seul exemple

Agent R5, campagne « apprendre vite avec beaucoup moins », projet pulse-essaim.
Protocole suivi : `recherche-rapide.md` (corpus 1 M / 100 k caractères, découpage par
livre, modèle ~100 k paramètres, 3 graines, 10 min CPU par run, CPU seul).

**Note sur l'espace de travail** : le dépôt pulse-essaim n'était pas présent dans cet
espace (aucun fichier `pulse/`, `experiments/`, `tests/`, `results/`, `docs/` existant).
Je n'ai donc rien pu casser et rien réutilisé : tout le code de cette note est neuf et
se trouve dans `results/recherche/sans-gradient/`.

---

## 1. Question

P.U.L.S.E. affirme que « ce qui fait apprendre vite n'est pas le gradient ». La
campagne n'avait jamais mesuré cette thèse. Je la mets à l'épreuve sur cinq points :
cache de n-grammes, mémoire associative à règle delta, apprentissage en un exemple,
magasin symbolique imprimable, et le piège de la mémorisation du test.

Réponse courte, avant les tableaux : **la thèse tient pour le cache, ne tient pas pour
la mémoire delta, et ne tient pour le un-exemple que si la clé du motif est choisie à
la main.**

---

## 2. Corpus et modèle de référence

Cinq livres du domaine public (Project Gutenberg FR), nettoyés des en-têtes de licence,
**découpage par livre** (aucun caractère de test n'appartient à un livre d'entraînement) :

| découpage | contenu | caractères | SHA-256 (début) |
|---|---|---|---|
| TRAIN | Les Misérables T1 (Hugo) + début des Trois Mousquetaires (Dumas) | 1 000 000 | `0456023219f30840` |
| TUNE | suite des Trois Mousquetaires (réglage de λ seulement) | 20 000 | `a256838b31c461a3` |
| LEAK | encore la suite des Trois Mousquetaires (même livre, position tenue à l'écart) | 100 000 | `334d7708684ffd04` |
| VAL | Le rouge et le noir (Stendhal), livre jamais vu | 100 000 | `09714117d6814191` |
| SHIFT | Vingt mille lieues sous les mers (Verne), registre éloigné | 100 000 | `2e2dc3554a8a16aa` |
| UNSEEN | Madame Bovary (Flaubert), jamais regardé avant l'exp. 5 | 100 000 | `e48cf5c7afe2f4c7` |

Empreintes complètes et fichiers bruts : `results/recherche/sans-gradient/corpus_manifest.json`.

Modèle de référence (le mien, reproduit avec mon code, conformément au point 5 du
protocole) : **GRU octet, 103 424 paramètres**, entrée octet (UTF-8), 1 couche cachée
de 128, AdamW, lr 3e-3 décroissant en cosinus sur le budget, lots de 64 × 64 octets,
arrêt propre à 600 s, journal CSV écrit **à chaque évaluation** (toutes les 10 s, soit
~300 pas), pas à chaque pas.

| | 1 min | 3 min | 10 min | pas en 10 min | car./s |
|---|---|---|---|---|---|
| GRU 103 424 (3 graines) | **2,3865 ± 0,0089** | **2,2331 ± 0,0168** | **2,1623 ± 0,0124** | 15 742 – 19 320 | 107 k – 132 k |

À comparer aux chiffres du protocole (GRU 123 904 : 2,166 bpc ; P.U.L.S.E. : 2,209) :
mon modèle de contrôle est dans la même zone, donc les comparaisons qui suivent sont
comparables aux leurs.

---

## 3. Exp. 1 — cache de n-grammes non appris (ordre 2 à 5)

Le cache compte les n-grammes d'octets de TRAIN (une passe, **aucune dérivée**), puis
interpole les ordres (Jelinek-Mercer, α = 1) et se mélange au modèle :
`P = λ·P_modèle + (1−λ)·P_cache`. λ et l'ordre sont choisis **sur TUNE**, à chaque
point d'évaluation ; ils ne touchent jamais les textes de test.

Coût du cache : **0,07 s** pour compter 1 M de caractères (le GRU lit ces mêmes
1 M de caractères en ~8 s). Lecture : ~1 µs par caractère.

### 3.1 Qualité à budget de calcul égal (validation, 3 graines, blocs de 96 octets)

| bras | 1 min | 3 min | 10 min | temps → 2,50 bpc | temps → 2,30 bpc |
|---|---|---|---|---|---|
| modèle seul | 2,3865 ± 0,0089 | 2,2331 ± 0,0168 | 2,1623 ± 0,0124 | **37,1 s** | **98,1 s** |
| modèle + cache | **2,1428 ± 0,0046** | **2,0963 ± 0,0129** | **2,0612 ± 0,0135** | **0,0 s** | **2,9 s** |
| gain cache | **−0,244 bpc** | −0,137 bpc | −0,101 bpc | immédiat | **×34** |

Le « 0,0 s » n'est pas un arrondi : le cache **seul** est déjà à 2,3437 bpc avant tout
entraînement, donc sous le seuil de 2,50. Le seuil de 2,30 demande 2,9 s de gradient
(λ = 0,1) contre 98,1 s sans cache.

Le poids du cache dans le mélange tombe de λ = 0,0 à λ = 0,6–0,7 en 10 minutes : le
cache est une avance, pas un remplacement. Au-delà de ~3 min, le modèle seul dépasse
le cache seul (2,16 contre 2,34) et le gain restant n'est plus que de 0,10 bpc.

### 3.2 Effet de l'ordre, et changement de domaine

bpc du cache **seul** (3 graines, écart-type 0) :

| ordre | VAL | SHIFT | LEAK | UNSEEN |
|---|---|---|---|---|
| 2 | 3,438 | 3,645 | 3,373 | 3,357 |
| 3 | 2,804 | 3,159 | 2,715 | 2,787 |
| 4 | 2,459 | 2,923 | 2,305 | 2,480 |
| 5 | 2,344 | 2,870 | 2,137 | 2,356 |

À 10 minutes, mélange au λ choisi sur TUNE :

| texte | modèle | cache 5g seul | mélange | gain |
|---|---|---|---|---|
| VAL (Stendhal) | 2,1623 | 2,3437 | 2,0612 | −0,101 |
| SHIFT (Verne) | 2,5330 | 2,8701 | 2,3805 | **−0,153** |
| LEAK (Dumas, déjà lu) | 1,9907 | 2,1373 | 1,8962 | −0,094 |
| UNSEEN (Flaubert) | 2,1778 | 2,3557 | 2,0698 | −0,108 |

**Sur un texte jamais vu, le cache aide encore**, et même davantage quand le registre
change (Verne : −0,153 bpc), parce que c'est là que le modèle est le plus faible. Le
gain n'est pas plus fort sur le livre déjà lu (−0,094) : ce n'est pas de la
mémorisation du livre.

---

## 4. Exp. 2 — mémoire associative à règle delta (une passe, sans gradient)

Tâche contrôlée : langue inventée de **2 000 mots** (rôles : 300 sujets, 100 verbes,
700 objets, 300 adjectifs, 20 prépositions, 500 lieux, 80 mots outils), phrases
générées par une grammaire **déterministe** — chaque transition est une fonction des
deux mots précédents. Aucun mot n'existe dans un corpus réel.

Deux bras, mêmes exemples vus **une seule fois** :

* `delta` : mémoire M (2004 × 512, soit 1,03 M de flottants) écrite par
  `M ← M + η (v − Mk) kᵀ/‖k‖²` (Widrow-Hoff), aucune dérivée ;
* `gradient` : GRU mot, 211 908 paramètres, descente de gradient en ligne.

Justesse sur 1 500 positions de 2 000 phrases tenues à l'écart :

| exemples vus 1× | delta | gradient | CPU delta | CPU gradient |
|---|---|---|---|---|
| 50 | **0,310** | 0,003 | 0,2 s | 0,0 s |
| 100 | **0,416** | 0,052 | 0,6 s | 0,1 s |
| 200 | **0,500** | 0,175 | 1,2 s | 0,1 s |
| 400 | **0,574** | 0,217 | 2,4 s | 0,2 s |
| 800 | **0,623** | 0,210 | 4,5 s | 0,3 s |
| 1 600 | **0,651** | 0,247 | 9,0 s | 0,5 s |
| 3 200 | **0,659** | 0,335 | 18,6 s | 0,9 s |
| 4 800 | — (limite de temps) | 0,523 | — | 1,2 s |
| 9 600 | — | **0,807** | — | 2,0 s |
| 19 200 | — | 0,840 | — | 3,6 s |

**80 % de justesse** : la mémoire delta ne l'atteint **jamais** (plafond 0,66 à
3 200 exemples) ; le gradient l'atteint à **9 478 exemples** (interpolation, 3/3
graines).

La mémoire est donc très en avance à faible donnée (0,31 contre 0,003 à 50 exemples)
mais **elle plafonne et coûte 20× plus cher par exemple**. Résultat négatif net : à
capacité de 512 dimensions (5× le nombre de paramètres du GRU), la règle delta ne
remplace pas le gradient sur cette tâche. Je n'ai pas testé de plus grande capacité
(voir §10).

---

## 5. Exp. 3 — une règle vue une seule fois, 50 contextes neufs

Règle nouvelle présentée **une fois** : le sujet inventé `snew` se construit toujours
avec le verbe inventé `vnew`. Deux cadres de test, 50 phrases chacun :

* **A** : `[snew] vnew oₖ p₁ l₁ .` — même forme de surface que l'exemple ;
* **B** : `aₖ [snew] vnew o₁ p₁ l₁ .` — un adjectif s'intercale avant le sujet, donc la
  clé « mot précédent » change de forme (mais reste `snew`).

Taux de transfert = part des 50 phrases où le verbe prédit est `vnew` :

| bras | cadre A | cadre B |
|---|---|---|
| gradient, **1** passage sur l'exemple | 0,00 | 0,00 |
| gradient, 10 passages | 0,33 | 0,00 |
| gradient, 50 passages | **1,00** | **0,98** |
| magasin symbolique, clé = mot précédent (k=1), **une écriture** | **1,00** | **1,00** |
| magasin, clé = 2 mots précédents (k=2) | 1,00 | **0,00** |
| magasin, clé = 3 mots précédents (k=3) | 1,00 | **0,00** |

Trois lectures, toutes mesurées :

1. **Un seul exemple ne suffit pas au gradient** : 0 % de transfert après une passe,
   33 % après dix.
2. **Le magasin transfère à 100 % en une écriture**, mais *seulement* avec la clé qui
   généralise (k=1). Avec une clé plus spécifique (k=2, k=3), le transfert tombe à
   **0/50 sur le cadre B** : la règle est stockée, elle ne s'applique pas là où la clé
   n'existe pas.
3. **Le gradient finit par faire aussi bien, et mieux** : 50 passages donnent 100 % et
   98 % — il généralise au cadre B même avec 3 mots de clé. Le magasin ne le fait pas.

Le gain du « sans gradient » est donc un gain de **coût d'écriture** (1 écriture contre
50 pas), pas un gain de généralisation. Et il repose sur un choix humain : la clé.

---

## 6. Exp. 4 — magasin symbolique imprimable et sa contribution exacte à la perte

Magasin construit sur TRAIN en une passe : clé = mot(s) de contexte, sortie =
distribution des mots suivants, compteur de confiance. **5 267 motifs** (top-5,
compte ≥ 3), fichier lisible `runs/exp4_store_lisible.txt` — extrait réel, sans les
poids :

```
  [Monsieur] -> le 0.37 (n=46), dit 0.13 (n=16), l 0.06 (n=7)   total=123
  [évêque] -> de 0.09 (n=25), était 0.04 (n=10), avait 0.04 (n=10)   total=285
  [soeur] -> Simplice 0.27 (n=30), Perpétue 0.04 (n=5), n 0.04 (n=4)   total=112
  [d] -> un 0.16 (n=205), une 0.15 (n=189), être 0.03 (n=42)   total=1272
```

Contribution mesurée au niveau du **mot**, exactement :

```
P(mot) = λ·P_modèle(mot) + (1−λ)·P_magasin(mot)
P_modèle(mot) = produit des p_modèle(octet) du mot   (produit exact, octet par octet)
P_magasin(mot) = compte(mot|clé)/total(clé) si mot dans le top-5, sinon 0
```

| magasin | base | texte | bits/mot modèle | +magasin | gain | couv. | top-1 |
|---|---|---|---|---|---|---|---|
| k=1 | modèle 10 min | VAL | 10,27 | 10,27 | **+0,009** | 0,87 | 0,096 |
| k=1 | modèle 10 min | SHIFT | 12,09 | 12,08 | +0,011 | 0,79 | 0,077 |
| k=1 | modèle 10 min | UNSEEN | 11,56 | 11,55 | +0,010 | 0,82 | 0,078 |
| k=2 | modèle 10 min | VAL | 10,28 | 10,25 | +0,023 | 0,38 | 0,11 |
| k=1 | modèle **frais** (0 s) | VAL | 28,55 | 25,34 | **+3,213** | 0,87 | 0,096 |
| k=1 | modèle frais | SHIFT | 28,71 | 26,50 | +2,217 | 0,79 | 0,077 |

Converti en bpc (4,4 octets par mot mesuré sur VAL, et ces bits/mot ne comptent que
les lettres : 2,33 bpc par lettre ici contre 2,16 bpc sur tous les octets en exp. 1) :
**+0,0020 bpc** sur le modèle entraîné, **+0,729 bpc** sur un modèle frais. Les
« motifs sûrs » (compteur ≥ 10) ne changent rien : +0,008 bits/mot.

Les motifs se lisent sans regarder les poids (c'est un fichier texte), et ils sont
exacts — mais leur contribution à la perte d'un modèle entraîné est **négligeable**.
Le magasin symbolique est un démarrage à froid, pas une amélioration.

---

## 7. Exp. 5 — le piège : quelle part est de la mémorisation ?

Trois contrôles sur les 3 modèles de l'exp. 1 (évaluation par blocs de 64 octets).

| texte | modèle | cache TRAIN | mélange | gain honnête | cache du test (LOO) | mélange LOO | couv. 5-grammes | auto-répétition |
|---|---|---|---|---|---|---|---|---|
| VAL | 2,1736 | 2,3433 | 2,0664 | **−0,107** | 2,3494 | 1,9059 | 0,926 | 0,851 |
| SHIFT | 2,5410 | 2,8697 | 2,3821 | **−0,159** | 2,4243 | 2,0390 | 0,875 | 0,838 |
| LEAK | 2,0069 | 2,1370 | 1,9045 | −0,102 | 2,3716 | 1,8608 | 0,945 | 0,845 |
| UNSEEN | 2,1892 | 2,3563 | 2,0758 | −0,113 | 2,4576 | 1,9814 | 0,933 | 0,846 |

* **Cache du test (LOO)** : cache construit sur le texte de test lui-même, en retirant
  le compte de la position courante. Seul, il est *moins bon* que le cache TRAIN
  (2,35 contre 2,34) : 100 k caractères ne valent pas 1 M. Mais mélangé au modèle il
  donne 1,906 bpc au lieu de 2,066 : **0,16 bpc de « gain » supplémentaires qui
  viennent uniquement d'avoir lu le reste du document de test**. C'est le piège, chiffré.
* **Même livre vs livres inconnus** : le modèle gagne 0,17 bpc sur le livre qu'il a
  déjà lu (LEAK 2,007 contre VAL 2,174) — c'est la mémorisation du livre, et elle est
  du même ordre que le gain du cache honnête (0,107). À ne pas confondre avec une
  amélioration de modèle.
* **Couverture ≠ apprentissage** : 93 % des 5-grammes de VAL existent déjà dans TRAIN.
  Le modèle fait 1,93 bpc sur ces positions et **5,25 bpc** sur les 7 % restants. Un
  texte « déjà vu » à 93 % n'est donc pas appris pour autant.
* 85 % des 4-grammes de test se sont déjà répétés dans le test : la répétition interne
  est la ressource que le cache du test exploite.

Ce que ce contrôle montre : le gain du cache **honnête** (−0,10 à −0,16 bpc) survit
sur des livres jamais vus, donc ce n'est pas de la mémorisation du test. En revanche,
toute mesure qui laisse le cache lire le document de test gagne ~0,16 bpc de trop.

---

## 8. Verdict

**La thèse « ce qui fait apprendre vite n'est pas le gradient » tient, mais dans un
domaine étroit, et elle ne tient pas là où on l'attendait le plus.**

Ce qui tient :

* un cache de n-grammes **sans aucun gradient** vaut **0,244 bpc à 1 minute**,
  0,137 à 3 min, 0,101 à 10 min, à budget de calcul égal ; il fait passer le seuil de
  2,30 bpc de **98,1 s à 2,9 s (×34)**, pour un coût de 0,07 s de comptage ;
* ce gain **survit au changement de domaine** (−0,153 bpc sur Verne) et sur un livre
  jamais vu (−0,113 sur Flaubert) : il n'est pas de la mémorisation ;
* un motif écrit **une seule fois** dans un magasin symbolique transfère à **100 %**
  sur 50 contextes neufs, là où **un** passage de gradient transfère à **0 %**.

Ce qui ne tient pas :

* la **mémoire associative à règle delta** : avance réelle à faible donnée (0,31
  contre 0,003 à 50 exemples) mais **plafonne à 0,66** et n'atteint **jamais** 80 %, en
  coûtant 20× plus cher par exemple que le gradient, qui atteint 80 % à 9 478 exemples ;
* le **magasin symbolique** en régime entraîné : **+0,0020 bpc** seulement ;
* le **transfert à 100 %** n'est pas une propriété de l'absence de gradient : il
  dépend entièrement de la **clé** choisie (k=1 : 100 % ; k=2 : 0/50 sur un cadre
  neuf), et 50 passages de gradient finissent par faire 98 % **et** généraliser au
  cadre où le magasin échoue.

Formulation mesurée, que je peux défendre : **sans gradient, on achète une avance
(de 0,24 bpc la première minute, ×34 sur le temps d'atteinte de 2,30 bpc) et une
écriture unique, pas une généralisation.** La généralisation reste au gradient. Le
« un exemple » n'apprend pas une règle : il l'**enregistre** sous une clé que
quelqu'un a choisie. Le vrai problème non résolu est donc **l'invention de la clé**,
pas la mise à jour des poids.

---

## 9. Recette — les réglages qui font apprendre plus vite à budget égal

1. **Mélanger un cache de 5-grammes d'octets dès la première minute** : −0,244 bpc à
   1 min, −0,101 à 10 min ; seuil 2,30 bpc atteint en 2,9 s au lieu de 98,1 s. Coût :
   0,07 s de comptage sur 1 M de caractères.
2. **Prendre l'ordre 5** (contexte de 4 octets) : 2,344 bpc contre 2,804 à l'ordre 3,
   en cache seul sur VAL. Les ordres courts ne suffisent pas en français.
3. **Régler λ à chaque étape** : il part de 0,0 (cache seul) et monte à 0,6–0,7 en
   10 min. Un λ fixe sous-utilise le cache au début ou le surpondère à la fin.
4. **Garder le cache pour les domaines décalés** : −0,153 bpc sur Verne, −0,113 sur
   Flaubert, contre −0,101 sur Stendhal. C'est là qu'il rapporte le plus.
5. **Pour une règle vue une fois, clé = 1 mot** : 100 % de transfert dans les deux
   cadres. Avec 2 ou 3 mots de clé : 0/50 dès que la forme de surface change.

## 10. Ce que je recommande de tester ensuite

* **Capacité de la mémoire delta** : dimension 2 048 (ou clés creuses hachées) — le
  plafond de 0,66 vient peut-être de la capacité, pas de la règle. C'est le test le
  plus rentable : une seule variable.
* **Apprendre la clé** au lieu de la choisir (recherche de la généralisation minimale
  qui reste juste). C'est là que se trouve le gain non exploité, d'après l'exp. 3.
* **Cache conditionné à l'incertitude** du modèle (n'appliquer le cache que là où le
  modèle hésite) : l'exp. 1 suggère que le gain restant est concentré sur peu de
  positions.
* **Cache sur un corpus d'entraînement plus grand** (10 M) : si le gain tombe à zéro,
  le cache n'est qu'un rattrapage de sous-entraînement.

## 11. Limites honnêtes

* 1 M de caractères seulement, 100 k par texte de test, 1 architecture (GRU octet
  103 k), 2 cœurs CPU, budget de 10 min : les chiffres valent pour ce régime.
* Les textes VAL, SHIFT et UNSEEN sont tous des livres non vus mais aussi des auteurs
  différents : l'écart LEAK/VAL mesure « même livre » et « même auteur » ensemble.
* Le pourcentage de mots français réels dans 10 échantillons à T = 0,7 (point 4 du
  protocole, « si le temps le permet ») n'a pas été mesuré : la question portait sur
  le transfert, pas sur la génération.
* Exp. 2 : la mémoire s'arrête à 3 200 exemples (limite de temps), le gradient va
  jusqu'à 19 200. Le « jamais 80 % » de la mémoire est vrai jusqu'à 3 200 exemples.

## 12. Reproduire

```bash
cd results/recherche/sans-gradient
.venv/bin/python corpus.py             # découpages + empreintes SHA-256
.venv/bin/python check_cache.py        # le cache vectorisé = le calcul naïf
.venv/bin/python exp1_cache.py --seeds 0,1,2 --minutes 10   # 3 x 10 min
.venv/bin/python exp2_memory.py --seeds 0,1,2
.venv/bin/python exp3_oneshot.py
.venv/bin/python exp4_store.py
.venv/bin/python exp5_trap.py
.venv/bin/python analyze.py            # tous les tableaux de cette note
```

Dépendances : numpy, torch (CPU). L'environnement utilisé est `results/recherche/
sans-gradient/.venv` (créé avec `python3 -m venv .venv` puis `pip install numpy torch`,
dépôt CPU de pytorch.org) ; à défaut, n'importe quel Python avec numpy et torch fait
l'affaire. Chaque run s'arrête seul à son budget ; les CSV et JSON sont dans `runs/`.

Ordre de grandeur du calcul utilisé : ~38 min CPU au total (3 × 10 min pour l'exp. 1,
~8 min pour les exp. 2 à 5), bien en dessous des 2 h 30 autorisées.
