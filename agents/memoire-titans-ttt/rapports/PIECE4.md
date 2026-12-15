# Pièce 4 — quota de rejeu fixe par tâche

Dernier trou : la tâche intermédiaire B perdait la moitié de son exactitude quand
C arrivait, parce que sa part du lot baissait (1,6 séquence contre 3 pour A).
On teste un quota **fixe par tâche** : chaque tâche vue garde 3 séquences par
pas, quel que soit leur nombre.

```bash
.venv/bin/python -m bench.quota   # 3 bras × 3 graines, suite A → B → C
.venv/bin/python -m unittest discover -s tests   # 28 tests
```

Tests : **28 / 28 passent** (25 précédents + 3 : poids du quota indépendant du
nombre de tâches, tampon par tâche et croissance, dose fixe supérieure au partage
égal du lot).

## Dispositif

| bras | modèle | rejeu pendant B | rejeu pendant C |
|---|---|---|---|
| `rejeu10` (référence) | socle | 3 séquences de A | 2 de A + 2 de B |
| `quota` | socle | 3 séquences de A | **3 de A + 3 de B** |
| `quota_titans` | Titans | 3 séquences de A | **3 de A + 3 de B** |

Graine 1337, 2025, 4242. 250 pas par tâche. Poids de la perte : moyenne pondérée
par le nombre de séquences (référence : 0,9 / 0,05 / 0,05 ; quota :
`(32·L_c + 3·L_A + 3·L_B) / 38`). Le bras de référence reproduit **exactement**
la pièce 3 (A 2,7968 → 2,8051, B 0,141 → 0,082 pour la graine 1337), ce qui
valide le montage.

## Résultats par tâche (moyenne ± écart entre graines)

| mesure | rejeu10 | quota | quota_titans |
|---|---|---|---|
| bpc A final | 2,8096 ± 0,0052 | 2,8228 ± 0,0035 | 2,9414 ± 0,0279 |
| chute A après C | 0,1276 ± 0,0097 | 0,1409 ± 0,0086 | 0,3390 ± 0,0131 |
| exactitude B après B | 0,1406 ± 0,0039 | 0,1406 ± 0,0039 | 0,2279 ± 0,0260 |
| **exactitude B finale** | 0,0651 ± 0,0229 | **0,0794 ± 0,0176** | **0,1159 ± 0,0254** |
| bits/token B finaux | 6,3045 ± 0,0609 | 6,1328 ± 0,0793 | 6,2073 ± 0,5253 |
| chute B (après B → final) | −0,0755 ± 0,0200 | −0,0612 ± 0,0137 | −0,1120 ± 0,0495 |
| exactitude C finale | 0,4479 ± 0,0090 | 0,4635 ± 0,0451 | 0,4479 ± 0,0239 |
| ms/pas B | 36,8 | 36,8 | 112,0 |
| ms/pas C | 27,8 | 29,3 | 96,5 |
| tampon après A | 24,2 ko | 24,2 ko | 24,2 ko |
| tampon après B | 326,5–329,7 ko | 326,5–329,7 ko | 326,5–329,7 ko |
| cycle complet (A+B+C) | 23,6 s | 23,9 s | 74,9 s |

Gains appariés contre la référence : exactitude B finale **+0,0143 ± 0,0158**
(quota) et +0,0508 ± 0,0156 (quota_titans, mais à comparer à Titans + rejeu
simple, pas au socle).

Le tampon grandit d'un bloc par tâche : 24,2 ko pour A (48 fenêtres de 129
tokens), +302 ko pour B (épisodes courts, 8 lots de 32). Le quota ne change pas
la taille, seulement l'échantillonnage.

## Verdict sur le quota

Critère écrit : quota RETENU si l'exactitude finale de B est ≥ **1,5 fois** celle
du rejeu simple, sans perte de plus de 0,05 d'exactitude ou 0,10 bpc sur A, et si
l'écart entre graines est plus petit que le gain.

| condition | quota (socle) | quota_titans |
|---|---|---|
| ratio d'exactitude B (quota / référence) | 0,0794 / 0,0651 = **1,22** | 0,1159 / 0,1119 = **1,04** (contre Titans + rejeu simple, pièce 3) |
| ≥ 1,5 exigé | non | non |
| coût sur A | +0,013 bpc (limite 0,10) | +0,132 bpc (au-delà de la limite) |
| gain > écart entre graines | +0,0143 pour un écart de 0,0158 → **non** | +0,0039 pour un écart de 0,0039 → non |
| **retenu ?** | **non** | **non** |

**Le quota n'est pas retenu.** Il fait trois choses utiles mais trop faibles :
il améliore le coût en bits de B (−0,17 bit/token, 6,13 contre 6,30), il ne
coûte presque rien sur A (+0,013 bpc) et il ne dégrade pas C. Mais l'exactitude
de B ne gagne que 1,4 point, ce qui reste sous le seuil de 1,5×, et ce gain est
de la taille de l'écart entre graines. Avec Titans, le quota ne change rien
(1,04×) et coûte 0,13 bpc sur A.

Explication probable : à 3 séquences, la tâche B rejouée reste sous-représentée
face à 32 séquences de C, et son signal (8 réponses par épisode) est noyé. Le
quota règle la dose, pas la faiblesse du signal.

**Décision : on garde le rejeu simple 10 %.**

## Ce que je n'ai pas mesuré

- un quota plus grand (6 ou 9 séquences par tâche) : 3 était le seul point testé ;
- une pondération par token plutôt que par séquence, qui donnerait plus de poids
  aux épisodes de B (8 cibles) qu'aux fenêtres de A (128 tokens) ;
- l'effet de la taille du tampon (48 fenêtres pour A, 8 lots pour B) ;
- un 4e tâche, ou un retour sur A/ B après C ;
- le coût du tampon de la tâche C (non ajouté ici, car C est la dernière) ;
- la tâche C seule comme contrôle de difficulté.

## Fiche finale consolidée — ce qu'on intègre dans P.U.L.S.E.

| brique | réglage retenu | gain mesuré | prix mesuré |
|---|---|---|---|
| mémoire Titans | `d_k = d_v = 32`, η appris, μ = 0,9, sans porte d'oubli | rappel à d = 1000 : 0,970 contre 0,343 (+62,8 pts, écart 4,2, 3 graines) ; langue −0,038 ± 0,025 bpc | +16 385 paramètres (+11 %) ; 84,6 ms/pas contre 25,2 (×3,4) ; +35 Mo de RSS |
| rejeu simple | tampon par tâche, 48 fenêtres de 129 tokens (24,2 ko), 10 % du lot | oubli de A : 5,16 → 0,11 bpc (−97,9 %, 2 tâches) ; 3,21 → 0,13 bpc (−96 %, 3 tâches) ; B légèrement meilleure avec Titans (−0,79 bit/token) | +1 pas de perte par lot ; ×1,6 de temps ; aucun paramètre |
| quota par tâche | **non retenu** | exactitude B ×1,22 (seuil 1,5) | ne rien payer : il n'apporte pas le gain attendu |
| TTT (seul ou combiné) | **non retenu** | +0,038 bpc, 0,018 à d = 1000 | — |
| EWC | **non retenu** | −70 % d'oubli mais B +0,67 bit/token | — |

**Configuration finale : Titans momentum + rejeu simple 10 %.** Cycle complet
mesuré (A + B, 250 pas chacune) : 54 s contre 14 s pour le socle, soit **×3,9**,
163 835 paramètres, 326 ko de tampon pour deux tâches (un bloc par tâche).

Limite connue et acceptée : la première tâche est protégée à 96 %, mais une
tâche intermédiaire perd encore environ la moitié de son exactitude quand une
nouvelle tâche arrive (0,141 → 0,065). Ni le quota (testé ici) ni EWC (pièce 2)
ne corrigent cela. Si P.U.L.S.E. doit garder plusieurs compétences à égalité, il
faut un mécanisme plus fort qu'un tampon de rejeu — piste non testée : un
modèle gelé par compétence, ou une tête par tâche avec un routeur.
