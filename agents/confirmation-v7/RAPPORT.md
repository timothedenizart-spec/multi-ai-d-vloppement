# Confirmation v7 — relu2, swiglu256, ls005 et combinaison sur 600 pas conjoints + 800 geles

Branche `freebuff/confirmation-v7`, dossier `agents/confirmation-v7/`, base
`freebuff/verification-sprint` (`77dfb35`). Machine locale DESKTOP-K9A2S55, Python 3.12.10,
torch 2.15.0+cpu, 1 thread par run, 2 runs au plus en parallele, garde memoire dynamique
`min(RAM totale - 3,0 Go, RAM libre - 1,5 Go, 12,0 Go)` (jamais declenchee, RSS max 0,56 GiB).

## 1. Protocole v7 exact

- Socle PULSE `base_s{seed}.pt` (605 538 p, 2800 pas, BPE 1024, d_model 48, sequence 128).
- Ordre B, identique a `agents/assemblage-v7/src/train_v7.py` :
  1. **600 pas conjoints** : socle degèle + pont entraînes ensemble, batchs 3601..4200,
     lr socle 1,5e-3, lr pont 3e-3 ;
  2. **800 pas geles** : socle gele, seul le pont entraîne, batchs 2801..3600, lr pont 3e-3.
- AdamW wd 0,01, clip 1,0, batch 8, sequence 128, 1 thread, lots
  `token_batch(batch=8, seq=128, pas, seed=seed)`.
- Bancs independants copies de `freebuff/verification-sprint` (sha256 identiques) :
  `bench/wiki_ext.csv` (232 phrases, 10 800 jetons) et `bench/wiki_large.csv`
  (116 phrases, 4 611 jetons). Evaluation `evaluate_phrases_batched`, batch 16, `eval()`,
  `torch.no_grad()`.
- Controle apparie `base384` = `d_mlp384` v7 (DenseBridgeMLP 48->384->48 GELU + porte 48,
  37 440 p de pont, 642 978 p totales). Les checkpoints v7 `d_mlp384` s0..5 deja entraines
  sont evalués sur les deux bancs wiki. L'identite du harnais est verifiee de trois facons :
  - `src/test_fidelite.py` : `base384` = `PulseV7(d_mlp384)` au bit près (ecart max des
    logits 0,0 ; init RNG identique).
  - Reentrainement complet `base384` graine 0 (`mesures/v7_base384_s0.json`) : reproduction
    **au bit près** des chiffres v7 publies (`arm_d_mlp384_s0.json`) —
    `val_full 1.9094857578815079`, `val_sub256 1.8814279700051963`,
    `test_large 1.926911423475642`, `test_ext 1.895476605806751`, `max_abs_diff = 0.0`,
    `bit_exact = True`.
  - Evaluation du checkpoint v7 existant s0 sur wiki : `wiki_ext 3.340773`,
    `wiki_large 3.0865685` — identique aux 7 decimales au nouveau run s0.
- Aucun poids, aucun corpus d'entrainement, aucun `__pycache__` commite.

### Bras et couts (mesures dans `mesures/*.json`, `macs_per_token`)

| bras | changement | pont p | total p | MACs pont/jeton | mults ajoutes | % MACs total |
|---|---|---:|---:|---:|---:|---:|
| `base384` | controle (GELU, 48->384->48) | 37 440 | 642 978 | 36 864 | 0 | 0 % |
| `relu2` | ReLU^2 a la place de GELU | 37 440 | 642 978 | 36 864 | +384 | +0,060 % |
| `swiglu256` | SwiGLU 48->256->48 (SiLU(wg)*wv) | 37 568 (+128) | 643 106 | 36 864 | 0 | 0 % |
| `ls005` | lissage des etiquettes 0,05 (2 phases) | 37 440 | 642 978 | 36 864 | 0 | 0 % |
| `all3` | SwiGLU 256 avec ReLU^2 dans la porte + ls005 | 37 568 (+128) | 643 106 | 36 864 | +256 | +0,040 % |

Note de definition pour `all3` : `relu2` remplace SiLU dans la porte du SwiGLU
(`hidden = relu(wg(hn))^2 * wv(hn)`), et `ls005` s'applique a la CE d'entrainement des deux
phases. Les MACs matriciels restent 36 864 ; la mise au carre ajoute 256 multiplications.

### Temps mesure (temps mural par run complet, evaluation incluse, 1 thread)

| bras | n runs | temps moyen total (s) | joint (s/pas) | gele (s/pas) |
|---|---:|---:|---:|---:|
| `base384` | 1 (s0) | 543,1 | 0,4447 | 0,2491 |
| `relu2` | 6 | 481,6 | 0,4598 | 0,2506 |
| `swiglu256` | 6 | 491,0 | 0,4702 | 0,2545 |
| `ls005` | 6 | 515,0 | 0,4846 | 0,2728 |
| `all3` | 6 | 559,3 | 0,5241 | 0,2982 |

Tous les runs depassent 300 s de temps mural (481–585 s) : c'est le temps reel de 1400 pas
a 1 thread sur cette machine partagee (2 processus en parallele). Aucun calcul n'a ete
tronque ni simule, et tous les compteurs `totals.wall_guard_ok_300s` sont `false` (honnete).
Les differences de temps entre bras (jusqu'a ~16 % pour `all3` vs `relu2`) restent dans la
variance de charge machine observee entre vagues ; les comparaisons de bpc sont appariees
(memes socles, memes lots, memes graines), le determinisme etant verifie au bit près.

## 2. Resultats (6 graines 0..5, apparies contre `base384`)

Moyennes absolues (bpc, plus bas = mieux) :

| bras | `wiki_ext` | `wiki_large` |
|---|---:|---:|
| `base384` | 3,342332 | 3,102577 |
| `relu2` | 3,344597 | 3,102105 |
| `swiglu256` | 3,341939 | 3,100557 |
| `ls005` | 3,275492 | 3,046514 |
| `all3` | 3,273440 | 3,045154 |

Ecarts apparies `bras - base384` (negatif = meilleur ; SE = ecart-type apparie / sqrt(n),
p bilaterale Student df = 5, gagnantes = delta < 0) :

| bras | banc | delta moyen | SE | t | p | gagnantes | % relatif |
|---|---|---:|---:|---:|---:|---:|---:|
| `relu2` | wiki_ext | -0,002136 | 0,001217 | -1,76 | 0,1395 | 4/6 | -0,064 % |
| `relu2` | wiki_large | -0,002590 | 0,001309 | -1,98 | 0,1048 | 5/6 | -0,083 % |
| `swiglu256` | wiki_ext | -0,004795 | 0,001730 | -2,77 | 0,0393 | 5/6 | -0,143 % |
| `swiglu256` | wiki_large | -0,004138 | 0,001612 | -2,57 | 0,0502 | 6/6 | -0,133 % |
| `ls005` | wiki_ext | -0,071242 | 0,003039 | -23,44 | 2,6e-6 | 6/6 | -2,129 % |
| `ls005` | wiki_large | -0,058182 | 0,003115 | -18,68 | 8,1e-6 | 6/6 | -1,874 % |
| `all3` | wiki_ext | -0,073293 | 0,003129 | -23,42 | 2,6e-6 | 6/6 | -2,190 % |
| `all3` | wiki_large | -0,059542 | 0,003454 | -17,24 | 1,2e-5 | 6/6 | -1,918 % |

Deltas par graine (s0..s5) :

| bras | banc | s0 | s1 | s2 | s3 | s4 | s5 |
|---|---|---:|---:|---:|---:|---:|---:|
| `relu2` | wiki_ext | -0,004039 | +0,000180 | -0,001181 | -0,005679 | +0,002082 | -0,004180 |
| `relu2` | wiki_large | -0,001228 | -0,003571 | -0,000777 | -0,007365 | +0,001797 | -0,004398 |
| `swiglu256` | wiki_ext | -0,004026 | +0,001422 | -0,004555 | -0,010438 | -0,002640 | -0,008532 |
| `swiglu256` | wiki_large | -0,001759 | -0,001183 | -0,001260 | -0,010083 | -0,002329 | -0,008217 |
| `ls005` | wiki_ext | -0,065364 | -0,069600 | -0,068001 | -0,085886 | -0,071208 | -0,067392 |
| `ls005` | wiki_large | -0,052267 | -0,061811 | -0,055292 | -0,071309 | -0,058125 | -0,050287 |
| `all3` | wiki_ext | -0,067139 | -0,071132 | -0,075151 | -0,087399 | -0,066344 | -0,072595 |
| `all3` | wiki_large | -0,052757 | -0,063142 | -0,058360 | -0,074910 | -0,053412 | -0,054670 |

## 3. Additivite de la combinaison

Test apparie par graine : `interaction = delta(all3) - (delta(relu2) + delta(swiglu256) + delta(ls005))`.
Une valeur positive signifie que la combinaison fait **moins bien** que la somme des gains
isoles (sous-additivite).

| banc | somme des 3 isoles | `all3` | interaction | SE | t | p | graines ou interaction < 0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| wiki_ext | -0,078173 | -0,073293 | +0,004879 | 0,002630 | +1,85 | 0,1228 | 2/6 |
| wiki_large | -0,064910 | -0,059542 | +0,005368 | 0,002106 | +2,55 | 0,0513 | 1/6 |

Lecture : les gains ne s'additionnent pas. La combinaison `all3` est numériquement très
proche de `ls005` seul (ecart moyen ~0,002 bpc, non teste ; l'essentiel du gain vient de
`ls005`) et l'interaction est positive sur 4–5 graines sur 6. Sur `wiki_large`, la
sous-additivite est presque significative (p = 0,051). `relu2` et `swiglu256` n'ajoutent
donc pas de gain visible a `ls005` sur ce protocole.

## 4. Verdicts par bras

- **`ls005` — RETENU (confirme, et amplifie).** Gain massif et regulier : -0,07124 bpc
  (-2,129 %) sur `wiki_ext` et -0,05818 (-1,874 %) sur `wiki_large`, 6/6 graines, p < 1e-5
  sur les deux bancs, cout nul (0 p, 0 MAC). L'effet est ~8 fois plus grand que sur le
  protocole court (400 pas pont seul, ~-0,008 bpc) : le lissage des etiquettes pese
  davantage quand le socle est entraine conjointement. Aucun mecanisme de compromis : rien
  n'est degrade, et l'evaluation reste en CE non lissee.
- **`swiglu256` — PARTIEL (signal conserve, affaibli).** Delta -0,004795 (-0,143 %) sur
  `wiki_ext` (p = 0,039, 5/6) et -0,004138 (-0,133 %) sur `wiki_large` (p = 0,050, 6/6).
  Le signe et la significativite marginale tiennent, mais l'ampleur est ~40 % plus faible
  que sur le protocole court (-0,0078 / -0,0082) et un banc est pile a p = 0,050. +128 p et
  memes MACs matriciels ; a retenir comme candidat secondaire, a confirmer sur d'autres
  graines avant integration.
- **`relu2` — ECARTE en l'etat (non demontre sur le protocole complet).** Delta -0,002136
  (-0,064 %) sur `wiki_ext` (p = 0,139, 4/6) et -0,002590 (-0,083 %) sur `wiki_large`
  (p = 0,105, 5/6). La direction reste favorable, mais l'effet tombe a moins de la moitie
  de celui du protocole court (-0,0046 / -0,0048 ; replication -0,0053 / -0,0058) et n'est
  plus significatif a n = 6. Cout : 0 p, +384 mults (+0,060 % MACs). A ne pas presenter
  comme confirme ; un test sur plus de graines serait requis pour le sauver.
- **`all3` — RETENU uniquement via `ls005`, sans gain propre demontre.** Delta -0,073293
  (-2,190 %) sur `wiki_ext` et -0,059542 (-1,918 %) sur `wiki_large`, 6/6, p < 1e-5. Mais
  interaction positive (+0,0049 / +0,0054, p = 0,12 / 0,05) et ecart moyen a `ls005` seul
  de ~0,002 bpc seulement. La combinaison n'apporte pas de gain additionnel clair et coute
  +128 p, +256 mults/token et ~8 % de temps en plus (`all3` 559 s vs `ls005` 515 s). Pour
  l'integration, `ls005` seul est le choix simple et moins couteux.

## 5. Limites et honnetete

- n = 6 graines (0..5) ; les graines 6..9 n'ont pas ete lancees (optionnelles, non faites).
- Un seul domaine (Wikipedia, ~3,1–3,3 bpc) et deux bancs independants.
- p non corrigees pour la multiplicite (4 bras x 2 bancs).
- Temps muraux tous > 300 s : 2 runs en parallele sur machine partagee ; les temps par bras
  ne sont pas des temps machine au calme.
- La conclusion d'additivite repose sur l'interaction a n = 6 ; p = 0,051 sur `wiki_large`
  est marginal, pas une preuve definitive de sous-additivite, mais le signe est coherent sur
  4–5 graines sur 6 et `all3` reste tres proche de `ls005`.

## 6. Fichiers et repro

- `src/v7_arms.py` : bras (`base384`, `relu2`, `swiglu256`, `ls005`, `all3`) et couts.
- `src/mesurer_v7.py` : entrainement v7, evaluation wiki, evaluation des checkpoints de
  controle, agregation (`resume.json`, stats appariées, additivite).
- `src/test_fidelite.py` : test d'identite `base384` = `PulseV7(d_mlp384)` et test
  `defaut` = bras `ls005` au bit près.
- `mesures/v7_<bras>_s<graine>.json` (24 runs), `mesures/v7_base384_s0.json` (reproduction),
  `mesures/base384_eval_s0..9.json` (controle), `mesures/resume.json`.
- `bench/` : bancs wiki copies de `freebuff/verification-sprint` ; `assets/` : tokenizer.

```bash
cd agents/confirmation-v7
python src/test_fidelite.py
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 python src/mesurer_v7.py --aggregate-only
# controler le chemin par defaut (ls005) sur la graine 0 : ... --default-control --seed 0
# reproduire un run : ... --single --arm ls005 --seed 0
```

## 7. Decision prise et integration du defaut

**Decision de Timothée Denizart : on adopte `ls005` (lissage 0,05) comme reglage par defaut
du pont v7.** C'est le seul bras pleinement confirme (6/6 graines, p < 1e-5, ~2 % de mieux
sur les deux bancs, cout nul en parametres et en MACs).

Code v7 (branche `freebuff/assemblage-v7`, commit
`8b81dc49bbe324e6afd5c9a2f1bd82dc01a1086b`) :
- `v7_model.py` : constante `LABEL_SMOOTHING = 0.05` ; `PulseV7` prend et expose
  `label_smoothing` avec 0,05 par defaut. L'architecture, les poids et l'init RNG sont inchanges.
- `train_v7.py` : `compute_losses` passe `label_smoothing=model.label_smoothing` a la CE_LM
  (les deux phases, incluant la phase gelée qui importe `compute_losses`) ; le lissage est
  enregistre dans les metadonnees (`"label_smoothing"`). `extend_v7.py` enregistre aussi ce
  champ. L'evaluation reste en CE non lissee (inchangee).
- Aucune autre difference : le defaut est exactement le bras `ls005` mesure.

Harnais de confirmation (branche `freebuff/confirmation-v7`, ce commit) :
- `v7_arms.py` : `DEFAULT_ARM = "ls005"` ; `PulseConfirm(base)` sans argument construit le
  bras `ls005` (DenseBridgeMLP 48->384->48 GELU + lissage 0,05).
- `v7_model.py` : `LABEL_SMOOTHING = 0.05` et `PulseV7(..., label_smoothing=0.05)` par defaut.
- `mesurer_v7.py` : `--arm` vaut `ls005` par defaut ; `build_model_arm(sprint, seed)` sans
  bras utilise le chemin par defaut ; nouveau mode `--default-control --seed N` qui entraine
  par le chemin par defaut et compare au JSON du bras `ls005` mesure.

### Verification du defaut

1. Test de fidelite (`python src/test_fidelite.py`, RC = 0) :
   - `base384` vs `PulseV7(d_mlp384)` : ecart max des logits 0,0 ; init identique (meme RNG).
   - defaut (`PulseConfirm(base)`) vs bras `ls005` : `arm=ls005`, `label_smoothing=0.05`,
     init identique (meme RNG), memes clés d'etat, ecart max des logits 0,0.
   - `PulseV7` par defaut : `label_smoothing=0.05`, logits identiques au defaut (ecart 0,0).
   - CE d'entrainement par defaut = CE lissee 0,05 (valeur differente de la CE sans lissage).
2. Controle d'entrainement graine 0 par le chemin par defaut (`--default-control --seed 0`,
   protocole v7 complet 600 + 800 pas, 1 thread, `mesures/defaut_s0.json`, RC = 0) :
   comparaison au bras `ls005` deja mesure (`mesures/v7_ls005_s0.json`) :
   - `wiki_ext` 3,2754093142874403 et `wiki_large` 3,0343013244751886 : **identiques au bit près** ;
     `last_loss` joint 3,9589076042175293 et gele 4,007864475250244 : identiques ;
     `max_abs_diff = 0.0`, `bit_exact = True`.
   - temps mural 473,3 s, RSS max 0,543 GiB, `wall_guard_ok_300s = false` (temps reel).

### Reste ouvert (non retenu comme defaut)

1. `swiglu256` (p = 0,039 / 0,050 ; candidat secondaire) et `relu2` (non significatif) :
   graines 6..9 optionnelles, non lancees, pour augmenter la puissance.
2. `all3` non retenu : pas d'additivite visible, `ls005` seul suffit.
