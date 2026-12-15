# LANGUE19 — la fenêtre de contexte

## 1. Question et fenêtre mesurée

Même socle d48, **605 538 paramètres**, même corpus, même objectif `next`, même graine **0**. Seule la longueur de la fenêtre d’entraînement change.

La fenêtre actuelle est **128 tokens**. Elle est lue dans le code : `pulse/langue.py`, `LangueConfig.seq_len = 128`. Le `window=4` du CTM est une fenêtre locale de neurones, pas la fenêtre d’entraînement. Le résumé du socle p16 confirme `"seq_len": 128`.

Le socle témoin est `e17_next2800_d48_s0` : **2 800 pas**, val bpc **1,972247**, test bpc **2,193953**, p1 **2,5 %**, teacher exact **0/200**, 497,5 s, soit **0,1777 s/pas**.

## 2. Ce qui a été lancé

| bras | fenêtre | pas | état | raison |
|---|---:|---:|---|---|
| témoin p16 | 128 | 2 800 | fini | socle existant, graine 0 |
| double | 256 | 941 | fini, plafond 11 min | 660,4 s, pas de temps restant |
| témoin à pas égal | 128 | 941 | fini | comparaison directe au double |
| quadruple | 512 | 0 | non fini | un pas ne finit pas en 60 s |

**Pourquoi 941 pas et pas 2 800 ?** Le double a atteint le plafond de 11 minutes à 941 pas. À 0,702 s/pas, 2 800 pas demanderaient environ 1 965 s, bien au-delà du plafond. Le témoin à pas égal a donc été entraîné à 941 pas pour que la comparaison ne mélange pas fenêtre et nombre de pas.

**Pourquoi pas 512 ?** Le lancement à 512 tokens ne finit pas un seul pas en 60 s. Le processus est tué par le délai avant d’écrire un pas. Le log est vide : je ne peux pas distinguer un manque de mémoire, un blocage et un problème de génération de fenêtre. 512 n’est donc pas mesurable dans le budget. 256 est la plus grande fenêtre qui produit un résultat.

**La fenêtre n’est pas exercée à l’évaluation.** La validation garde `val_seq_len = 128`, et le décodage p1–p4 utilise une amorce de 4 mots. Le modèle à 256 est donc évalué sur les mêmes fenêtres courtes que le témoin. Le test bpc est calculé phrase par phrase, pas sur des fenêtres de 256. Cette pièce teste l’effet de la fenêtre **pendant l’entraînement** ; elle ne teste pas une prédiction avec 256 tokens de contexte visible.

Chaque bras est un seul entraînement, graine 0. Les paramètres restent **605 538** : la fenêtre ne coûte aucun paramètre.

## 3. Résultats

| bras | fenêtre | pas | val bpc | test bpc | p1 | p2 | p3 | p4 | suites exactes | teacher exact | s/pas | RSS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| témoin p16 | 128 | 2 800 | 1,972247 | 2,193953 | 2,5 % | 0,5 % | 0,5 % | 0,5 % | 0/200 | 0/200 | 0,1777 | 525,2 Mo |
| témoin à pas égal | 128 | 941 | 2,133797 | 2,303827 | 3,5 % | 0,5 % | 0,5 % | 0,0 % | 0/200 | 0/200 | 0,2538 | 584,2 Mo |
| double | 256 | 941 | 2,056314 | 2,260946 | 3,0 % | 0,0 % | 1,5 % | 0,0 % | 0/200 | 0/200 | 0,7018 | 592,7 Mo |

Le RSS du témoin p16 est celui du processus d’évaluation, pas un pic d’entraînement. Les deux autres sont des pics observés pendant l’entraînement. Le temps par pas inclut les évaluations intermédiaires et finales.

**Limite de mesure :** le 256 a partagé le CPU avec le 128 jusqu’à 360 s. Son 0,7018 s/pas est donc plutôt une borne haute. Le témoin à pas égal a fini seul. Le rapport de temps n’est pas parfaitement propre ; il reste très au-dessus de 1,5×, mais je ne le présente pas comme une mesure isolée.

**Écart p1 :** 3,5 % contre 3,0 %, c’est 7 contre 6 phrases sur 200. Ce n’est pas un écart stable avec une seule graine. Le critère n’est pas atteint, mais je ne conclus pas que le double « perd » un demi-point de façon reproductible.

### Courbe : ce que le doublement achète

Comparaison **à pas égal, 128 → 256, 941 pas** :

- val bpc : **−0,077483** ;
- test bpc : **−0,042881** ;
- p1 : **−0,5 point** ;
- p2 : **−0,5 point** ;
- p3 : **+1,0 point** ;
- p4 : **0** ;
- temps par pas : **+0,4480 s**, soit **2,76×**.

Le doublement achète de la bpc, pas le premier token. Il coûte presque trois fois le temps.

Comparaison au **socle p16, 2 800 pas** :

- test bpc : **+0,066993** (le double est pire) ;
- p1 : **+0,5 point** ;
- temps par pas : **3,95×**.

Le quadruple 512 n’a aucune valeur : aucun pas fini.

## 4. Critère écrit d’avance

Critère : retenu si **bpc test baisse d’au moins 0,02**, **p1 gagne au moins 1 point**, et **temps ≤ 1,5× le témoin**.

| comparaison | bpc test | p1 | temps | verdict |
|---|---|---|---|---|
| 256 vs témoin p16 | +0,0670, hausse | +0,5 pt | 3,95× | **rejeté** |
| 256 vs témoin 128 à 941 pas | −0,0429, baisse | −0,5 pt | 2,76× | **rejeté** |

**Le doublement est rejeté.** Il ne passe pas le critère, même quand la bpc baisse : le p1 ne gagne pas et le temps dépasse 1,5×.

## 5. Verdict honnête

**Résultat nul au critère.** La fenêtre doublée n’est pas retenue. Elle améliore la bpc à pas égal, mais elle perd le premier token et coûte 2,76× le temps. Face au socle complet, elle est pire en bpc test.

**Ce n’est pas la preuve que la fenêtre n’est pas le verrou.** Le double n’a fait que 941 pas au lieu de 2 800, et le quadruple n’a jamais démarré. Un test complet à 2 800 pas et à 512 tokens n’existe pas. La conclusion correcte est plus étroite : **doubler la fenêtre ne paie pas dans le budget, et le quadruple n’est pas mesurable ici.** Le verrou de contexte reste possible ; il n’est pas démontré.

C’est une **étude de faisabilité**, pas le test complet du verrou. Le critère est rejeté sur le résultat mesuré, pas sur une preuve que la fenêtre est innocente.

## 6. Voie suivante

La fenêtre simple n’est pas un remède bon marché. La prochaine piste doit changer le **mécanisme de contexte**, pas seulement sa longueur : un état récurrent qui garde l’information sans coût linéaire en longueur, ou une architecture qui utilise mieux les 128 tokens actuels. Un contexte plus long avec un coût de 2,76× le temps ne passe pas le budget.

## 7. Ce que je n’ai pas mesuré

- Le double à 2 800 pas : impossible en 11 min (environ 1 965 s prévus).
- Le quadruple à 512 : aucun pas fini en 60 s.
- Une deuxième graine pour le double : le critère échoue déjà à une graine.
- Les six décodeurs sur les nouveaux bras : seul le décodage glouton est mesuré pour p1–p4, exact et teacher.
- Le pic RSS exact du socle p16 : seul le RSS d’évaluation est disponible.
- Le temps par pas est mêlé aux évaluations ; il sert au critère de budget, pas à une mesure pure du calcul.
- Aucune preuve que la fenêtre est le verrou ; aucune preuve qu’elle ne l’est pas.
- Le 256 n’a pas été évalué avec 256 tokens visibles à la prédiction : validation à 128, amorce de 4 mots.
- Le 256 a partagé le CPU avec le 128 ; le temps par pas est une borne haute, pas une mesure isolée.
- Le 512 n’a aucun diagnostic : pas de log, pas de distinction entre mémoire, blocage et bug.

## Commandes

```bash
# témoin à pas égal, 128
PYTHONPATH=. TORCH_NUM_THREADS=1 .venv/bin/python experiments/e17_train.py \
  --objective next --seed 0 --steps 941 --minutes 6 --d-model 48 \
  --adapter-hidden 4842 --seq-len 128 --threads 1 --run e19_ctx128_941

# double, 256, plafonné à 11 min
PYTHONPATH=. TORCH_NUM_THREADS=1 .venv/bin/python experiments/e17_train.py \
  --objective next --seed 0 --steps 1200 --minutes 11 --d-model 48 \
  --adapter-hidden 4842 --seq-len 256 --threads 1 --run e19_ctx256_1200

# métriques p1–p4, suites exactes et teacher
PYTHONPATH=. TORCH_NUM_THREADS=1 .venv/bin/python experiments/e24_decode.py \
  --decoder greedy --checkpoint results/e17_runs/e19_ctx256_1200/checkpoint.pt \
  --out results/e19/ctx256_941.json
```

## 8. Fiche

- Fenêtre actuelle mesurée : **128 tokens** (`LangueConfig.seq_len`).
- Double : **256**, 941 pas, test bpc **2,260946**, p1 **3,0 %**, **0/200** exact, **0/200** teacher, **0,7018 s/pas**.
- Témoin à pas égal : **128**, 941 pas, test bpc **2,303827**, p1 **3,5 %**, **0/200** exact, **0,2538 s/pas**.
- Doublement : **−0,043 bpc test**, **−0,5 point p1**, **2,76× temps**. **Rejeté.**
- Quadruple : non mesuré, un pas >60 s.
- **Décision :** ne pas retenir la fenêtre doublée. Ne pas lancer un 512 dans ce budget. Passer à un mécanisme de contexte, pas à une fenêtre plus longue.
