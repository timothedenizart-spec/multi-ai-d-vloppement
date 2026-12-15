# Sans gradient, tour 2 — capacité, clés automatiques, combinaison

Agent R5, campagne « apprendre vite avec beaucoup moins », pulse-essaim. Deuxième tour,
même protocole que le tour 1 (`docs/recherche/sans-gradient.md`) : mêmes corpus et
empreintes SHA-256 (`results/recherche/sans-gradient/corpus_manifest.json`), même
modèle de contrôle GRU octet 103 424 paramètres (2,1623 bpc à 10 min, 3 graines),
runs ≤ 10 min CPU, 3 graines pour chaque chiffre annoncé, fichiers neufs uniquement.

Le tour 1 avait désigné le test le plus rentable : *la capacité de la mémoire delta et
la clé du motif*. Ce tour le tranche, et corrige une conclusion du tour 1.

**Correction du tour 1** : le plafond de 0,66 de la mémoire delta **n'est pas une
limite de capacité**. Quadrupler la mémoire ne le déplace pas (§1). Le plafond vient
de la clé (2 mots de contexte) et du readout linéaire, pas du nombre de cellules.

---

## 1. Capacité et étages de la mémoire delta

Même tâche contrôlée que le tour 1 (langue inventée de 2 000 mots, grammaire
déterministe, justesse sur 1 500 positions tenues à l'écart), 3 200 phrases écrites
une seule fois, 3 graines.

| configuration | cellules | justesse | coût CPU |
|---|---|---|---|
| dim 128 | 256 512 | 0,290 | 3 s |
| dim 256 | 513 024 | 0,483 | 8 s |
| dim 512 | 1 026 048 | **0,659** | 19 s |
| dim 1024 | 2 052 096 | 0,665 | 44 s |
| dim 2048 | 4 104 192 | 0,667 | 89 s |
| 1 étage (dim 256) | 513 024 | 0,483 | 9 s |
| 2 étages (dim 256, contexte 1 et 2 mots) | 1 026 048 | 0,564 | 19 s |
| 3 étages (dim 256, contexte 1, 2, 3 mots) | 1 539 072 | 0,589 | 28 s |

Trois faits mesurés :

1. **La capacité sature à 512 dimensions** : de 512 à 2 048 (×4 de mémoire, ×4,7 de
   CPU) la justesse passe de 0,659 à 0,667, soit +0,008.
2. **Le plafond n'est pas la tâche non plus** : la meilleure réponse possible avec
   2 mots de contexte (oracle n-gramme) est **0,794**. La mémoire atteint 0,66, donc
   83 % de l'oracle : le reste est de l'interférence du readout linéaire.
3. **Les étages n'aident pas** : à mémoire égale (1,03 M de cellules), 2 étages font
   0,564 contre 0,659 pour un seul étage large. Mélanger un étage court (qui plafonne
   à 0,578, l'oracle 1 mot) tire la moyenne vers le bas. Empiler des contextes ne
   remplace pas une clé plus large.

## 1b. Où la mémoire bat vraiment le gradient

### À coût CPU égal, sur la tâche de base (données du tour 1, réanalysées)

| CPU (s) | mémoire delta | gradient | écart |
|---|---|---|---|
| 0,2 | **0,310** | 0,211 | +0,099 |
| 0,5 | **0,396** | 0,241 | +0,155 |
| 1,0 | **0,472** | 0,423 | +0,049 |
| 2,0 | 0,551 | **0,793** | −0,241 |
| 4,5 | 0,621 | **0,840** | −0,219 |
| 19,0 | 0,659 | **0,840** | −0,182 |

**Le croisement est à ~1,2 s de CPU.** En dessous, la mémoire gagne ; au-dessus, le
gradient ne se contente pas de rattraper, il dépasse (0,84 contre 0,66) parce qu'il
utilise un contexte plus long que 2 mots. C'est le chiffre à retenir du tour 1
corrigé : la fenêtre de la mémoire est étroite, mais elle existe et elle est mesurée.

### Régime « changement de domaine rapide »

3 200 phrases du domaine A, puis k phrases du domaine B (mêmes mots, paires
sujet-verbe permutées de 37), 3 graines.

| k phrases de B | GRU (justesse sur B) | mémoire | CPU GRU | CPU mémoire |
|---|---|---|---|---|
| 0 | 0,211 | 0,046 | 0,5 s | 60,7 s |
| 5 | 0,210 | 0,070 | 0,5 s | 60,8 s |
| 20 | 0,208 | 0,135 | 0,5 s | 61,1 s |
| 50 | 0,204 | 0,196 | 0,5 s | 61,6 s |
| 200 | 0,120 | **0,410** | 0,6 s | 64,2 s |
| **même coût CPU (~64 s)** | **0,913** | 0,410 | 64,3 s | 64,2 s |

La mémoire s'adapte en une passe (0,41 après 200 phrases là où le GRU est encore à
0,12 et régresse), mais **à coût CPU égal le gradient écrase la mémoire** (0,91 contre
0,41). Verdict du régime : la mémoire gagne seulement si l'on compte en *exemples*,
pas en *secondes*.

### Régime « contexte très long »

20 marqueurs, 24 mots de remplissage, puis le marqueur est redemandé à la fin
(26 pas de distance). La mémoire n'écrit qu'une paire par phrase (la position de
rappel), le GRU voit toute la séquence.

| exemples | GRU | mémoire | CPU GRU | CPU mémoire |
|---|---|---|---|---|
| 50 | 0,000 | 0,167 | 0,0 s | 0,1 s |
| 200 | 0,000 | 0,342 | 0,2 s | 0,3 s |
| 800 | 0,000 | 0,508 | 0,5 s | 1,1 s |
| 1 600 | 0,000 | **0,597** | 0,9 s | 2,2 s |
| 6 400 | 0,055 | — | 3,1 s | — |
| 12 000 | 0,238 | — | 5,6 s | — |

**C'est le seul régime où la mémoire gagne nettement, à exemples égaux comme à coût
égal** : 0,60 en 2,2 s contre 0,24 en 5,6 s pour le GRU (et ~0,02 à 2,2 s). Le GRU
sans attention ne porte pas un marqueur sur 26 pas ; une clé qui contient le marqueur
le lit directement. Limite honnête : la tâche est structurellement favorable à la
mémoire associative, c'est exactement le régime demandé (« contexte très long »).

---

## 2. La clé du motif — test automatique

Règle nouvelle vue **une seule fois** : le sujet inventé `snew` prend toujours le
verbe inventé `vnew`. Puis 50 contextes neufs par cadre, 3 graines :

* **A** : `[BOS] snew vnew oₖ p₁ l₁ .` (même forme que l'exemple)
* **B** : `[BOS] aₖ snew vnew o₁ p₁ l₁ .` (adjectif devant le sujet)
* **C** : `[BOS] snew etₖ aₖ vnew o₁ p₁ l₁ .` (coordination : le sujet n'est plus le
  mot précédent du verbe)

| clé (générique, aucun réglage par cadre) | A | B | C |
|---|---|---|---|
| `last1` — mot précédent (tour 1) | 1,00 | 1,00 | **0,09** |
| `content` — mots de contenu de la fenêtre | **1,00** | **1,00** | **1,00** |
| `bag` — sac de mots sans ordre (fenêtre 4) | **1,00** | **1,00** | **1,00** |
| `lastslot` — dernier mot + position | 1,00 | 1,00 | **0,01** |
| `learned` — clé apprise par un petit modèle (attention sur 4 mots, entraînée par gradient sur le corpus de base) | **1,00** | **0,99** | **0,99** |

Avant l'écriture de la règle, les cinq clés donnent 0,00 dans les trois cadres (mesuré) :
c'est bien l'écriture unique qui produit le transfert.

**Critère annoncé : transfert > 0,80 avec une clé non choisie à la main → RÉUSSI.**
Trois clés passent : `content` et `bag` (définitions génériques, une seule pour les
trois cadres) et `learned` (0,99 en C, entraînée uniquement sur le corpus de base,
jamais sur la règle). Échouent les clés qui supposent une adjacence : `last1` et
`lastslot` tombent à 0,01–0,09 dès que le sujet n'est plus le dernier mot.

Ce que ça dit, en clair : **le transfert en un exemple n'est pas une propriété de
l'absence de gradient, c'est une propriété de la clé.** Tant que la clé contient le
mot qui porte la règle, une écriture suffit. Une petite attention apprise par gradient
retrouve la bonne clé toute seule (0,99 partout), donc l'objection « il faut choisir
la clé à la main » tombe — mais elle tombe grâce à du gradient.

---

## 3. Combinaison honnête : cache de n-grammes + mémoire delta

Deux mémoires delta écrites en **une passe** sur les 1 M d'octets de TRAIN, sans
gradient, au niveau de l'octet :

* `dense` : clé = somme de codes ±1 des 4 octets précédents, 512 dimensions ;
* `sparse` : clé = one-hot du couple d'octets précédent (65 536 lignes × 256), écriture
  delta ligne à ligne.

Qualité de chaque mémoire **seule** sur la validation (3 graines identiques : elles ne
dépendent pas de la graine du modèle) :

| modèle seul | bpc VAL | bpc SHIFT | bpc UNSEEN |
|---|---|---|---|
| mémoire `dense` (4 octets, ±1, dim 512) | 5,558 | 5,719 | 5,459 |
| mémoire `sparse` (couple d'octets) | 3,545 | 3,755 | 3,357 |
| cache 5-grammes d'octets (tour 1) | **2,343** | **2,871** | **2,356** |

La mémoire `dense` échoue (5,56 bpc : la clé ±1 de dimension 512 ne peut pas
représenter les contextes de 4 octets, même leçon qu'au §1 : le rang de la clé est le
facteur limitant). La mémoire `sparse` atteint le niveau d'un 2-gramme/3-gramme
(3,54 contre 3,44 / 2,80) mais reste loin du cache 5-grammes.

Trois graines de 10 min, poids choisis sur TUNE à chaque évaluation :

| bras | 1 min | 3 min | 10 min | gain à 1 / 3 / 10 min |
|---|---|---|---|---|
| modèle seul | 2,3660 ± 0,0250 | 2,2220 ± 0,0078 | 2,1559 ± 0,0102 | — |
| **modèle + cache** | **2,1386 ± 0,0083** | **2,0939 ± 0,0035** | **2,0556 ± 0,0083** | **+0,2274 / +0,1281 / +0,1003** |
| modèle + mémoire delta | 2,3660 ± 0,0250 | 2,2220 ± 0,0078 | 2,1559 ± 0,0102 | +0,0000 / +0,0000 / +0,0000 |
| modèle + cache + mémoire | 2,1386 ± 0,0083 | 2,0939 ± 0,0035 | 2,0556 ± 0,0083 | +0,2274 / +0,1281 / +0,1003 |

**Les gains ne s'additionnent pas : ils se recouvrent complètement.** À partir de
1 minute, la mémoire delta ne prend aucun poids (λ = 0 sur TUNE, à chaque évaluation) :
le bras « cache + mémoire » est identique au bras « cache », au chiffre près
(2,1386 / 2,0939 / 2,0556 dans les deux cas).

Elle ne sert qu'au tout début, quand rien n'est appris : à t = 0 (un pas de gradient)
le modèle est à 7,86–7,89 bpc, la mémoire seule le ramène à 4,46, et posée **sur le
cache** elle fait encore gagner 0,28 bpc (2,850 → 2,570). C'est le même rôle que le
magasin symbolique du tour 1 : une avance à froid, pas un complément.

Explication mesurée : les deux modèles capturent la même information (les statistiques
locales des octets). Le cache le fait mieux (2,34 contre 3,54 bpc) parce que sa clé de
4 octets est stockée exactement, alors que la mémoire linéaire de dimension 512 ne
peut pas la représenter. Quand deux modèles apprennent la même chose, le meilleur
gagne et l'autre ne pèse plus rien.

## 4. Échantillonnage à T = 0,7 (contrôle qualitatif du cache)

10 échantillons de 400 octets, température 0,7, modèle de la graine 0 (10 min),
λ = 0,6 réglé sur TUNE. Critère : part des mots produits qui sont **attestés dans le
corpus d'entraînement** (seul dictionnaire disponible sur la machine : pas de
`/usr/share/dict`).

| bras | mots attestés | mots par échantillon | bpc du même modèle |
|---|---|---|---|
| modèle seul | **90,8 %** (écart-type 2,2 pts sur 10 échantillons) | 80,6 | 2,156 |
| modèle + cache (λ = 0,6) | **87,0 %** (écart-type 4,2 pts) | 78,3 | **2,056** |

**Le contrôle contredit le bpc** : le cache abaisse la perte de 0,10 bpc mais fait
baisser de 3,8 points la part de mots réels à T = 0,7. Extrait du bras « modèle » :

```
Il etait une fois de Sand été contre.
En cet homme qui a des faites bonne dans la première parlonie l'approcher.
--Oui, c'est ce que je suis toute que ce sont par le manteau de d'Artagnan...
```

et du bras « modèle + cache » :

```
Il etait une fois cet et consent que lui dit qu'il
vous table était raconte d'un parle qu'elle auditait allait pour la rébelon
```

Les deux sont du charabia, mais le cache produit plus de formes légèrement déformées
(« rébelon », « disparer », « magistesses ») : il choisit octet par octet la suite la
plus fréquente sans cohérence sur le mot entier. À retenir : **un gain de bpc n'est
pas un gain de qualité de génération.**

---

## 5. Verdict

**Bilan : 1 réussite nette (la clé), 1 résultat partiel (capacité et régimes), 1 échec
net (la combinaison), 1 contrôle qui contredit la métrique (l'échantillonnage).**

### Piste 1 — capacité et étages : PARTIEL

* La capacité sature à **512 dimensions** (0,659) ; ×4 de mémoire et ×4,7 de CPU
  achètent +0,008 (0,667). Le plafond de 0,66 du tour 1 **n'était pas une limite de
  capacité** ; c'est la correction à retenir.
* Les étages n'aident pas : 0,564 à deux étages contre 0,659 à un seul étage large, à
  mémoire égale.
* À coût CPU égal, la mémoire ne gagne que **sous ~1,2 s** : 0,472 contre 0,423 à 1 s,
  puis 0,551 contre 0,793 à 2 s.
* Changement de domaine : la mémoire gagne en *exemples* (0,410 contre 0,120 après
  200 phrases de B) mais perd en *coût* (0,410 contre 0,913 à 64 s).
* Contexte très long : elle gagne franchement, **0,597 en 2,2 s contre 0,238 en 5,6 s**
  pour le GRU.

Verdict de la piste : il n'y a pas « un » plafond de capacité. Il y a une **fenêtre
d'usage** : très peu de calcul (moins de ~1,2 s de CPU), ou un contexte plus long que
ce qu'un GRU sans attention peut porter (~25 pas). En dehors de cette fenêtre, le
gradient gagne.

### Piste 2 — la clé du motif : RÉUSSI (critère > 0,80 atteint sans clé manuelle)

* `content` (mots de contenu de la fenêtre) et `bag` (sac de mots) : **1,00 / 1,00 /
  1,00**, une seule définition générique pour les trois cadres.
* `learned` (attention sur 4 mots, entraînée par gradient sur le corpus de base, jamais
  sur la règle) : **1,00 / 0,99 / 0,99**.
* Les clés qui supposent une adjacence échouent : `last1` 0,09 et `lastslot` 0,01 sur
  le cadre C.
* Avant l'unique écriture, les cinq clés donnent 0,00 partout.

Conclusion : **le transfert en un exemple n'est pas une propriété de l'absence de
gradient, c'est une propriété de la clé.** Et comme une clé apprise par gradient fait
aussi bien qu'une clé choisie à la main, le problème se déplace : ce qui reste à
apprendre, c'est la clé.

### Piste 3 — combinaison cache + mémoire : ÉCHEC

* La mémoire delta ajoute **+0,0000 bpc à 1, 3 et 10 min**, seule comme avec le cache.
* Elle ne sert qu'à t = 0 : +3,4 bpc sur le modèle nu, +0,28 bpc sur le cache.
* Raison mesurée : redondance (3,54 bpc pour la mémoire contre 2,34 pour le cache) et
  clé trop étroite (512 dimensions pour des contextes de 4 octets).

Verdict : les gains ne s'additionnent pas, ils se recouvrent. Une mémoire sans
gradient ne complète pas un cache ; elle est un cache plus faible.

### Piste 4 — échantillonnage à T = 0,7 : contrôle négatif pour le cache

Le cache baisse la perte (2,156 → 2,056 bpc) mais **baisse aussi la part de mots
attestés (90,8 % → 87,0 %)**. Un gain de bpc n'est pas un gain de qualité.

---

## 6. Fichiers écrits

Tous neufs, dans `results/recherche/sans-gradient/` :

| fichier | contenu |
|---|---|
| `r2_capacity.py` / `runs/r2_capacity.csv` | balayage capacité + étages |
| `r2_ceiling.py` / `runs/r2_ceiling.json` | plafonds oracle n-gramme |
| `r2_keys.py` / `runs/r2_keys.csv` | 5 stratégies de clé × 3 cadres × 3 graines |
| `r2_regimes.py` / `runs/r2_regimes.csv` | changement de domaine, contexte long |
| `r2_combo.py` / `runs/r2_combo_seed{0,1,2}.{csv,json}` | cache + mémoire, bpc 1/3/10 min |
| `r2_sample.py` / `runs/r2_sample.json` | échantillons T = 0,7 |
| `r2_analyze.py` | tous les tableaux de cette note |

## 7. Reproduire

```bash
cd results/recherche/sans-gradient
.venv/bin/python r2_ceiling.py                       # plafonds oracle
.venv/bin/python r2_capacity.py                      # capacite + etages (~12 min)
.venv/bin/python r2_keys.py                          # 5 cles x 3 cadres (~2 min)
.venv/bin/python r2_regimes.py                       # domaine + contexte long (~13 min)
.venv/bin/python r2_combo.py --seeds 0,1,2 --minutes 10   # 3 x 10 min
.venv/bin/python r2_sample.py                        # T = 0,7 (~2 min)
.venv/bin/python r2_analyze.py                       # tous les tableaux
```

Calcul utilisé ce tour : ~70 min CPU (dont 30 min pour les 3 graines du §3), très en
dessous du budget du tour 1.

## 8. Recommandation pour l'IA de l'utilisateur

1. **Utiliser la mémoire associative comme stockage, pas comme modèle de langage.**
   Avec une clé de contenu (le mot qui porte la règle, où qu'il soit dans le contexte),
   une écriture suffit : **transfert 1,00 / 1,00 / 1,00** sur trois formes de surface,
   et **0,60 sur un rappel à 26 pas en 2,2 s** là où le GRU met 5,6 s pour 0,24.
2. **Ne jamais clé sur l'adjacence.** « Dernier mot » ou « dernier mot + position »
   tombent à 0,01–0,09 dès que la phrase change de forme. C'est le mode de panne le
   plus probable d'un magasin symbolique.
3. **Apprendre la clé plutôt que la coder.** Une attention de 4 mots, entraînée 500
   pas sur le corpus de base, retrouve seule la bonne clé (0,99). C'est le seul
   endroit où le gradient est indispensable… et il ne coûte presque rien.
4. **Ne pas grossir la mémoire au-delà d'environ 512 dimensions** (ou ~1 M de
   cellules) : ×4 de mémoire et ×4,7 de CPU pour +0,008 de justesse. Ne pas empiler
   d'étages non plus (0,564 contre 0,659).
5. **Garder le cache 5-grammes comme accélérateur de bpc** (+0,23 / +0,13 / +0,10
   bpc à 1 / 3 / 10 min), mais **ne pas l'utiliser comme générateur** : à T = 0,7 il
   fait baisser la part de mots réels (90,8 % → 87,0 %).
6. **Ne pas attendre d'une mémoire delta qu'elle complète le cache** : mesuré à
   +0,000 bpc dès 1 minute. Elle ne sert qu'à froid, ou quand le contexte dépasse ce
   que le réseau porte.
