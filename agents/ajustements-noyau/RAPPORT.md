# Ajustements du noyau — petits réglages de la mécanique interne du bloc

Branche : `freebuff/ajustements-noyau`. Dossier : `agents/ajustements-noyau/`.
Machine locale DESKTOP-K9A2S55 (Windows, Python 3.12, torch 2.15.0+cpu), 1 thread par run (`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`), garde mémoire 5,80 Gio.

## 1. Protocole

- Socle P.U.L.S.E. figé `base_s{seed}.pt` (605 538 p, 2800 pas), BPE 1024, d_model 48, séquence 128. Bloc entraîné : le bloc-pont résiduel 48 -> 384 -> 48 (`DenseBridgeMLP`, 37 440 p, 36 864 MACs/jeton ; total modèle 642 978 p, 634 819,5 MACs/jeton).
- Contrat apparié : mêmes graines 0..5, mêmes lots `token_batch(batch=8, seq=128, pas 2801..3200, seed=seed)`, 400 pas, AdamW lr 3e-3, wd 0,01, clip 1,0, 1 thread. Toutes les comparaisons sont **appariées** (même socle, mêmes lots, même graine, même lr, même nombre de threads pour le bras et le contrôle).
- Bancs : `bench/wiki_ext.csv` (232 phrases, 10 800 jetons) et `bench/wiki_large.csv` (116 phrases, 4 611 jetons), copiés de la branche `freebuff/verification-sprint`, zéro recouvrement avec train/val (meta.json : 0 8-gramme partagé).
- Évaluation : `evaluate_phrases_batched`, batch 16, `model.eval()`, `torch.no_grad()`.
- Contrôle `base384` : les 6 JSON de contrôle (graines 0..5) sont les mesures déjà commitées dans `verification-sprint/agents/verification-sprint/mesures/wiki_bench_base384_s*.json` (même protocole exact). Le contrôle de harnais fait ici : la copie `NoyauPulse(base384)` redonne `PulseSprint` au bit près (écart max des logits 0.0 sur une entrée test). Pour la réplication (graines 6..9), le contrôle `base384` et le bras `relu2` ont été réentraînés ici sur les socles `base_s6..9.pt`, mêmes lots/pas/lr. Aucun poids n'est commité.

## 2. Tri des idées demandées

Le bloc entraîné est un bloc résiduel MLP (pas d'attention, pas de positions). Idées de la liste sans objet : normalisation par tête / QK-norm, base ou échelle du codage positionnel, nombre de têtes, fenêtre d'attention ou attention locale. Idées déjà mesurées dans `freebuff/sprint-ponts` sur l'ancien banc (qui fuite dans `val.txt`) et non retestées ici : `postnorm` (delta −0,000432 sur `clean_ext`, 6/6, p=0,027 ; neutre sur `clean_large`), `silu` (dégradé, 0/3), `dynamic_gate` (neutre, p=0,54), `dual` (pas de gain). Pistes traitées ici : `rmsnorm`, `nobias`, `tie`, `relu2` (mesurées), `softcap`, `scalargate` (préparées, **non mesurées**).

## 3. Résultats mesurés (graines 0..5, 400 pas, contrôle apparié base384)

| bras | params pont | params total | wiki_ext moyen | wiki_large moyen |
|---|---:|---:|---:|---:|
| `base384` | 37440 | 642978 | 3.346672 | 3.113593 |
| `rmsnorm` | 37392 | 642930 | 3.347012 | 3.114241 |
| `nobias` | 37008 | 642546 | 3.347392 | 3.114311 |
| `tie` | 19008 | 624546 | 3.360213 | 3.125315 |
| `relu2` | 37440 | 642978 | 3.342074 | 3.108774 |

Écarts appariés vs `base384` (négatif = meilleur) :

| piste | banc | delta moyen | SE | t | p | gagnantes | relatif | verdict |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `rmsnorm` | wiki_ext | +0.000340 | 0.000375 | +0.91 | 0.4062 | 2/6 | +0.010 % | ecarte (aucun gain ; tendance defavorable non significative) |
| `rmsnorm` | wiki_large | +0.000648 | 0.000312 | +2.08 | 0.0926 | 1/6 | +0.021 % | ecarte (aucun gain ; tendance defavorable non significative) |
| `nobias` | wiki_ext | +0.000720 | 0.000127 | +5.68 | 0.0024 | 0/6 | +0.022 % | ecarte (degradation significative) |
| `nobias` | wiki_large | +0.000718 | 0.000133 | +5.40 | 0.0030 | 0/6 | +0.023 % | ecarte (degradation significative) |
| `tie` | wiki_ext | +0.013540 | 0.002554 | +5.30 | 0.0032 | 0/6 | +0.405 % | ecarte (degradation significative) |
| `tie` | wiki_large | +0.011722 | 0.001666 | +7.04 | 0.0009 | 0/6 | +0.376 % | ecarte (degradation significative) |
| `relu2` | wiki_ext | -0.004598 | 0.001875 | -2.45 | 0.0577 | 5/6 | -0.137 % | incertain (tendance favorable non significative) |
| `relu2` | wiki_large | -0.004819 | 0.001164 | -4.14 | 0.0090 | 5/6 | -0.155 % | prometteur (replication requise) |

### Réplication indépendante (graines 6..9, contrôle base384 réentraîné sur ces graines)

| piste | banc | delta moyen | SE | t | p | gagnantes | relatif |
|---|---|---:|---:|---:|---:|---:|---:|
| `relu2 - base384` | wiki_ext | -0.005281 | 0.001297 | -4.07 | 0.0268 | 4/4 | -0.158 % |
| `relu2 - base384` | wiki_large | -0.005763 | 0.001169 | -4.93 | 0.0160 | 4/4 | -0.185 % |

## 4. Verdicts par piste

- **`rmsnorm`** : écarté (effet nul ou défavorable, non significatif). Détail : [`pistes/rmsnorm/RAPPORT.md`](pistes/rmsnorm/RAPPORT.md)
- **`nobias`** : écarté (dégradation significative). Détail : [`pistes/nobias/RAPPORT.md`](pistes/nobias/RAPPORT.md)
- **`tie`** : écarté (dégradation significative). Détail : [`pistes/tie/RAPPORT.md`](pistes/tie/RAPPORT.md)
- **`relu2`** : retenu (prometteur, répliqué sur graines 6..9). Détail : [`pistes/relu2/RAPPORT.md`](pistes/relu2/RAPPORT.md)
- **`softcap`** : non mesurée. Détail : [`pistes/softcap/RAPPORT.md`](pistes/softcap/RAPPORT.md)
- **`scalargate`** : non mesurée. Détail : [`pistes/scalargate/RAPPORT.md`](pistes/scalargate/RAPPORT.md)

### Lecture de `relu2`

`relu2` est prometteur sur les graines 0..5 : wiki_ext −0,004598 bpc (SE 0,001875 ; p=0,0577 ; 5/6) et wiki_large −0,004819 bpc (SE 0,001164 ; p=0,0090 ; 5/6). Le critère p < 0,05 et 5/6 est atteint sur `wiki_large`, donc la piste a été vérifiée une deuxième fois sur les deux bancs avec les graines 6..9 et un nouveau contrôle `base384` : wiki_ext −0,005281 bpc (SE 0,001297 ; p=0,0268 ; 4/4) et wiki_large −0,005763 bpc (SE 0,001169 ; p=0,0160 ; 4/4). Le gain est répliqué sur les deux bancs, soit −0,137 % / −0,155 % relatif sur les graines 0..5 et −0,158 % / −0,185 % sur la réplication. **Verdict : retenu** (+384 multiplications par jeton, +0,060 % de MACs, aucun paramètre ajouté).

## 5. Points d'honnêteté et limites

- **Temps mural et contention machine** : le protocole vise chaque run <= 5 min. Sur cette machine partagée avec d'autres agents et tâches, 32 runs sur 32 mesurés ici ont `totals.wall_guard_ok = false` (temps mural 8 à 21 min par run ; 11 runs en parallèle ont mis ~20 min, 4 runs ~18 min). Le travail de calcul par run reste le même (~150 s CPU à plein régime, mesure initiale `base384` seed 0 = 147 s). Les comparaisons restent **appariées** (mêmes conditions pour le bras et le contrôle), mais le critère de temps mural de 5 min n'est pas respecté à cause de la contention ; à refaire sur machine au calme pour un chiffre de temps propre.
- `softcap` et `scalargate` sont implémentées et chiffrées d'avance dans `src/mesurer.py` et les rapports de piste, mais **non mesurées** faute de temps machine (aucun chiffre inventé).
- Le banc indépendant est petit (10 800 + 4 611 jetons) : un effet inférieur à ~0,001-0,002 bpc n'est pas détectable avec 6 graines. Les verdicts "écarté" signifient "aucun gain démontré à cette puissance", pas "effet exactement nul".
- `rmsnorm`, `nobias` et `tie` n'ont pas été répliqués sur les graines 6..9 (aucune n'était significativement meilleure sur les graines 0..5).
- Aucun poids, corpus ou `__pycache__` n'est commité (`work/` ignoré par `.gitignore`).

## 6. Refaire les mesures

Un seul script : `agents/ajustements-noyau/src/mesurer.py`.

```bash
cd agents/ajustements-noyau
# prérequis locaux : dossier sprint-ponts (assets tokenizer, work/e10_tok.pt,
# work/base/base_s0..9.pt) ; sinon définir PULSE_SPRINT_DIR.
# bancs : bench/wiki_*.csv non commités (copiés de verification-sprint) ;
# sinon définir PULSE_BENCH_DIR vers le dossier bench de verification-sprint.
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 python src/mesurer.py --workers 4
# un seul run : python src/mesurer.py --single --arm rmsnorm --seed 0
# répliquer relu2 : python src/mesurer.py --arms base384,relu2 --seeds 6,7,8,9 --workers 4
# agréger seulement : python src/mesurer.py --aggregate-only
```

Le script entraîne les bras, évalue sur `wiki_ext` et `wiki_large`, écrit un JSON par (bras, graine) dans `mesures/` et agrège dans `mesures/resume.json` (delta apparié, SE, t, p bilatérale Student df=5, graines gagnantes, % relatif, réplication graines 6..9). Il ne commit aucun poids.

## 7. Ce qu'il faut demander à Timothée

- Valider ou non la règle `relu2` pour le bloc-pont (gain ~0,14–0,18 % relatif, répliqué sur 8 graines au total) et confirmer sur le protocole complet v7 avant intégration définitive.
- Confirmer la cible : ces réglages portent sur le bloc-pont entraîné au-dessus du socle figé (protocole `base384`), pas sur le socle PULSE lui-même.
- Décider si `softcap` et `scalargate` doivent être mesurées, si `postnorm` doit être retesté sur le banc Wikipedia (son ancien gain venait d'un banc qui fuite dans `val.txt`), et si `rmsnorm`/`nobias`/`tie` doivent être tranchées sur plus de graines.
- Valider un banc indépendant plus grand (multi-domaines) pour trancher les effets < 0,001 bpc, et préciser si la limite de 5 min doit être mesurée machine au calme.
