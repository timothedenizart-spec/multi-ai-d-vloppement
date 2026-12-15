# Fusion P.U.L.S.E. — execution par etapes du socle de langue, de la normalisation et de la generation

Date : 15 decembre 2026. Tous les chiffres de cette piece sortent des fichiers de `mesures/` produits par
`run_all.py`. Rien n'est repris d'un ancien run sans le dire.

## 1. Ce qui a ete branche

- Moteur copie de la branche `freebuff/etapes` (`agents/etapes/pulse_essaim/engine.py`, `ckpt.py`,
  `measure.py`). La branche `freebuff/paquets-calcul` n'etait pas visible dans `git ls-remote` au moment
  du travail (seule `freebuff/ordonnanceur` existait de proche) : les corrections connues ont ete
  appliquees depuis la consigne.
- `stages.py` branche le modele `Pulse` de `../code/` (importe sous le paquet `pulse`) sur cinq fonctions
  d'etape : `init_model`, `train_block`, `eval_split`, `gen_block` (et la boucle de calcul partagee
  `_train_core`). Deux bras :
  - `socle` : `Pulse(d=48, adapter=False, mem=False, norm_out=False)` ; 1193 jetons, **64 224 p**.
  - `fusion` : `Pulse(d=48, adapter=True, mem=True, norm_out=True)` (normalisation M9 incluse) ;
    1193 jetons, **79 833 p**.
- Plan commun : `init_model`, 4 blocs `train_block` de 50 pas = **200 pas** (SGD Nesterov, lr 0,2, batch 24,
  sequence 128, graine 0), `eval_val`, `eval_test`, puis `gen_00` et `gen_01` (16 jetons gloutons chacun,
  soit 32 jetons a partir d'un prompt de 16 jetons du test). 9 etapes par bras.
- Reference monolithique (`run_normal.py`) : exactement les memes fonctions de calcul dans un seul
  processus, sans checkpoint intermediaire. Comparaison : `run_all.py`.

## 2. Invariance entre reference monolithique et moteur

| bras | poids identiques au bit | ecart max poids | optimiseur identique | bpc val normal / moteur | bpc test normal / moteur | 32 jetons generes |
|---|---|---:|---|---|---|---|
| socle | **oui** | 0,0 | oui | 2,8368 / 2,8368 | 3,2180 / 3,2180 | identiques |
| fusion | **oui** | 0,0 | oui | 2,6496 / 2,6496 | 3,0658 / 3,0658 | identiques |

Aucun ecart flottant, meme pas a 1e-12 : les tenseurs de poids et d'optimiseur sont egaux avec `torch.equal`,
les metriques d'evaluation et les tokens generes sont identiques. Les etats sont passés par des
checkpoints disque entre les etapes sans changer un bit. Les chiffres bpc ci-dessus sont ceux du run de
200 pas (graine 0) : ils servent a verifier l'invariance, pas a remplacer les chiffres M1-M9.

## 3. Memoire et temps

Temps mesure = processus complet (imports Python/torch inclus) ; pic memoire normal = `VmHWM` du processus
monolithique ; pic moteur = maximum du `child_peak_rss` des 9 workers par etape (le parent n'est pas compte).

| bras | temps normal | temps moteur | rapport | pic normal | pic moteur (max etape) | ecart pic |
|---|---:|---:|---:|---:|---:|---:|
| socle | 9,98 s | 39,57 s | x3,96 | 539,1 Mo | 552,2 Mo | +13,0 Mo |
| fusion | 34,43 s | 69,76 s | x2,03 | 606,1 Mo | 613,5 Mo | +7,5 Mo |

Pic maximal mesure : **613,5 Mo**, soit 5,19 Go sous la garde de 5,80 Go.

Detail par etape du bras `fusion` (temps total / pic RSS) :

| etape | wall | pic RSS |
|---|---:|---:|
| init_model | 4,18 s | 380,0 Mo |
| train_00..03 (4 x 50 pas) | 10,78 / 11,63 / 11,61 / 11,56 s | 610,6 / 592,4 / 605,2 / 613,5 Mo |
| eval_val | 4,17 s | 436,8 Mo |
| eval_test | 6,17 s | 437,3 Mo |
| gen_00 | 4,77 s | 406,8 Mo |
| gen_01 | 4,39 s | 406,3 Mo |

Detail `socle` : init 3,55 s / 380,0 Mo ; train 5,04-5,43 s / 522,7-552,2 Mo ; eval 3,51-3,67 s /
434,3-434,7 Mo ; gen 3,70-3,82 s / 402,2-402,5 Mo. Le surcout moteur vient des imports torch par
worker (~3,5-4,2 s par etape) et des checkpoints ; le calcul seul est de 29,77 s (socle) et 57,77 s (fusion).

## 4. Corrections appliquees

- **Ordre exact des additions** : `_train_core` reprend la formule et l'ordre de `pulse.train.train_steps`
  et de `Pulse.forward` sans redecouper aucune somme ; l'invariance au bit le confirme.
- **Gros paquets** : 4 blocs de 50 pas au lieu d'une etape par pas. Les checkpoints d'etat pesent
  0,52 Mo (socle) et 0,64 Mo (fusion) par bloc ; cout d'un import par etape.
- **Garde-fou disque** : ajoute dans `engine.py` (constantes `TRACE_BYTES_PER_LINE = 272`,
  `DISK_MARGIN_BYTES = 500 000 000`). Avant chaque etape, le moteur verifie
  `disque libre >= 500 Mo + 272 octets x lignes restantes`, et journalise `disk_free_before`. Mesure :
  disque libre 10,4 Go a chaque etape ; trace totale 9,3 ko pour 9 lignes, soit 1 030 octets par ligne
  en moyenne (plus que l'estimation de 272 o/ ligne car chaque ligne porte les metriques). Aucun
  declenchement de la garde disque.
- **Marge memoire** : garde a 5,80 Go (0,41 Go sous le plafond de 6,21 Go), tres au-dessus du pic de
  613,5 Mo ; le noyau ne peut pas tuer avant la garde sur ce budget.

## 5. Resume M1-M9 (rappel, non relance ici)

Les resultats de reference restent dans `../rapports/` et `../mesures/` : adaptateur -0,0514 bpc val
(3/3 graines) ; Titans 0,000 sur le rappel a d=1000 ; rejeu 10 % : oubli de A +0,48/+0,54/+0,41 bpc ;
retention moyenne 0,320/0,356/0,365 contre 0,94 demande ; routeur 0,86-0,90 a 1024 exemples ;
fusionne contre socle nu -0,040 bpc val et -0,028 bpc test ; langue 2,79 contre 10,12 bpc apres les
taches ; teacher exact 0/200 des deux cotes. M9 : normalisation retenue pour la langue
(-0,1685 bpc test moyen, 3/3 graines), non retenue pour B rappel (moyenne -0,149, effondrement 0,0575
graine 2). Ces chiffres ne sont pas reproduits par le run de 200 pas ci-dessus ; ils restent la reference
de la brique.

## 6. Ce qui reste a faire

- Integrer la branche `freebuff/paquets-calcul` quand elle sera poussee et refaire la campagne avec ses
  noyaux ; elle est absente du depot distant a la date de ce rapport.
- Refaire la campagne d'invariance sur 1800 pas et 3 graines (le run actuel est 200 pas, graine 0).
- Mesurer le pic du processus parent du moteur (seul le pic des workers est reporte ici).
- Decoder le texte de surface de la generation : le BPE d'origine n'a pas de decodeur inverse ; la
  generation a ete mesuree en tokens (32 sur 32 identiques) et non en caracteres.
- La garde disque utilise l'estimation 272 o/ligne ; la trace reelle fait ~1 030 o/ligne. Utiliser la
  mesure reelle si le nombre d'etapes devient grand.

## 7. Rejouer

```bash
python3 agents/fusion-f1/etapes/run_all.py \
  --arms socle,fusion --steps 200 --blocks 4 --gen-blocks 2 --gen-new 16 \
  --data-dir <dossier contenant corpus.pkl> \
  --out-dir agents/fusion-f1/etapes/mesures_rejeu \
  --tmp-root /tmp/fusion_etapes
```

Le corpus n'est pas dans le depot (regle : pas de corpus brut). `mesures/` contient les JSON, les
traces JSONL et les resumes ; aucun poids de modele ni `__pycache__` n'est publie.
