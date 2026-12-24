# Rapport GatedV — SiLU sur les valeurs V de l'attention, sur v7 (ls005)

Branche `freebuff/gatedv`, créée depuis `freebuff/assemblage-v7` (tête `8b81dc4`).
Dossier : `agents/gatedv/`. Machine locale DESKTOP-K9A2S55, 1 thread par run,
garde mémoire 5,80 Go. Aucun poids ni `__pycache__` versionné.

## 0. Prédiction écrite avant mesure

Écart attendu GatedV − contrôle sur `wiki_large` : **−0,010 bpc**, IC90 **−0,018 à −0,002**.

## 1. Concept et implémentation

GatedV applique une non-linéarité SiLU sur les valeurs V avant leur agrégation par
l'attention, sans rien ajouter d'autre (aucun paramètre, aucune autre modification).

- Dans le socle P.U.L.S.E. v7, l'attention active est l'attention linéaire DeltaNet de
  `pulse.memory.DeltaNetMemory` (le raffineur construit par `make_cfg` est
  `ResidualRefiner`, sans attention). GatedV remplace `v = v_proj(x)` par
  `v = silu(v_proj(x))` avant l'écriture delta et la lecture par q/k.
- Le drapeau `gated_v` est porté par `DeltaNetMemory` (et par `CrossAttnRefiner` s'il
  est un jour utilisé). Il est **désactivé par défaut** : le chemin de calcul reste
  exactement celui de v7.
- Enveloppe : `PulseGatedV(base, seed, gatedv=False)` = `PulseV7(variant="d_mlp384",
  label_smoothing=0.05)` (v7 ls005).

## 2. Tests (commandes exécutées)

```bash
cd agents/gatedv
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 python tests/test_gatedv.py
```

Sortie observée :

```
OK  test_flag_off_is_v7_bit_exact
OK  test_flag_on_changes_values_not_noop
OK  test_params_and_macs
OK  test_phase1_joint_phase2_frozen
OK  test_state_dict_roundtrip
TESTS GATEDV OK : 5/5
```

- Drapeau désactivé : mêmes poids initiaux (même graine, même tirage RNG), mêmes lots ;
  écart de logits **0,0** et égalité des octets int32 avec `PulseV7(d_mlp384, ls=0.05)`
  (v7 actuel). Params 642 978.
- Drapeau actif : les logits changent (écart max > 1e-4, pas un no-op silencieux) et le
  gradient vers `v_proj` est non nul. En remettant le drapeau à False, l'égalité au bit
  près avec le contrôle revient.
- Deux phases : phase 1 conjointe bouge socle + pont ; phase 2 gelée laisse le socle
  inchangé au bit près, pont entraînable.

## 3. Paramètres et MACs par jeton (avant / après)

| | v7 (gatedv=off) | GatedV (gatedv=on) | écart |
|---|---:|---:|---:|
| paramètres base | 605 538 | 605 538 | 0 |
| paramètres pont | 37 440 | 37 440 | 0 |
| paramètres GatedV | 0 | 0 | 0 |
| **paramètres total** | **642 978** | **642 978** | **0** |
| MACs linéaires / jeton | 634 819,5 | 634 819,5 | 0 |
| ops élémentaires SiLU sur V / jeton | 0 | 192 (48 × 4) | +192 |
| % de calcul ajouté | 0 % | **+0,0302 %** | < 0,05 % |

Convention : MACs linéaires forward par jeton, hors biais/norm/activation/softmax
(identique aux rapports v7). SiLU compte pour 4 opérations élémentaires par élément
(exp + add + div + mul) sur les 48 valeurs de V (2 têtes × 24). Attendu vérifié :
**0 paramètre de plus, +0,0302 % de calcul de plus (< 0,05 %)**.

## 4. Faits sur le code v7 (par lecture du code)

- **(a) La tête de sortie partage-t-elle `W_embed` (poids liés) ? Non.** Dans
  `vendor/socle_e1/pulse/model.py`, `tie_output=True` lie `self.ctm.readout.weight` et
  `.bias` à `self.head.weight` / `self.head.bias` : la tête de sortie partage ses poids
  avec la lecture du CTM, pas avec `self.emb.weight` (`W_embed`). `head` et `emb` restent
  deux matrices distinctes.
- **(b) L'« adaptateur étroit » écarté était-il un delta résiduel `y = x + A·B·x` avec
  porte ? Non.** L'adaptateur dense étroit (`dense134` de la phase 4 de
  `veille-couches-plasticite`, commit `fbdf110`) est `ResidualAdapter(48, 134)`,
  c'est-à-dire un MLP `48 → 134 → 48` avec GELU et sortie initialisée à zéro, ajouté
  extérieurement par `h = h + adapter(h)` dans le socle. Ce n'est pas un delta factorisé
  `A·B` (pas de goulot de rang, une seule couche cachée non linéaire), et il n'a aucune
  porte apprise. L'adaptateur d'origine `ResidualAdapter(48, 4842)` a la même forme
  (MLP à une couche cachée, sans porte).

## 5. Protocole apparié réduit

- Socle PULSE `base_s{seed}.pt` (605 538 p, 2800 pas), chargé avec la même séquence
  graine → `build_model` → poids que `train_v7` pour retrouver la même init du pont.
- Ordre B réduit à 400 pas : 200 pas conjoints (batchs 3601..3800, lr socle 1,5e-3,
  lr pont 3e-3) puis 200 pas gelés (batchs 2801..3000, socle gelé, lr pont 3e-3).
- AdamW wd 0,01, clip 1,0, batch 8, séquence 128, lissage 0,05, éval en CE non lissée.
- Contrôle `gatedv=off` contre bras `gatedv=on`, mêmes graines, mêmes lots, même lr.
- Bancs `bench/wiki_ext.csv` (232 phrases, 10 800 jetons) et `bench/wiki_large.csv`
  (116 phrases, 4 611 jetons), SHA-256 vérifiés dans le script.
- Delta = bras − contrôle (bpc, négatif = meilleur) ; SE = écart-type apparié / √n ;
  t = moyenne / SE ; p bilatéral Student df = n − 1 ; gagnantes = delta < 0.
- Un seul run lourd à la fois côté GatedV, 1 thread ; avant chaque run, vérification
  qu'aucun autre Python d'entraînement ne tourne (attente sans jamais tuer).

## 6. Résultats

### 6.1 Protocole réduit 3 graines (0–2), 400 pas — commande exécutée

```bash
cd agents/gatedv
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
# avant chaque run : vérification de 0 processus python d'entraînement autre
python src/mesurer_gatedv.py --single --arm off --seed 0 --steps 400
python src/mesurer_gatedv.py --single --arm off --seed 1 --steps 400
python src/mesurer_gatedv.py --single --arm off --seed 2 --steps 400
python src/mesurer_gatedv.py --single --arm on  --seed 0 --steps 400
python src/mesurer_gatedv.py --single --arm on  --seed 1 --steps 400
python src/mesurer_gatedv.py --single --arm on  --seed 2 --steps 400
python src/mesurer_gatedv.py --aggregate-only --seeds 0,1,2 --arm on
```

Bpc en CE non lissée (plus bas = mieux) :

| graine | wiki_ext off | wiki_ext on | écart ext | wiki_large off | wiki_large on | écart large |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 3,289787 | 3,290672 | +0,000886 | 3,044633 | 3,045375 | +0,000741 |
| 1 | 3,290954 | 3,296148 | +0,005195 | 3,067964 | 3,071366 | +0,003402 |
| 2 | 3,254233 | 3,255132 | +0,000899 | 3,031055 | 3,034531 | +0,003476 |
| **moyenne** | **3,278324** | **3,280651** | **+0,002326** | **3,047884** | **3,050424** | **+0,002540** |

Écarts appariés `gatedv=on − gatedv=off` (delta > 0 = GatedV moins bon) :

| banc | delta moyen | SE | t | p bilatéral | graines gagnantes | % relatif |
|---|---:|---:|---:|---:|---:|---:|
| wiki_ext | +0,002326 | 0,001434 | +1,62 | 0,2462 | 0/3 | +0,071 % |
| wiki_large | +0,002540 | 0,000899 | +2,82 | 0,1059 | 0/3 | +0,083 % |

Temps et mémoire par run (éval incluse, 1 thread, machine partagée ; autres agents
présents avant et pendant certains runs) :

| run | temps total (s) | dont entraînement (s) | pic RSS (GiB) | garde 300 s |
|---|---:|---:|---:|---|
| off s0 | 151,1 | 145,6 | 0,563 | OK |
| off s1 | 159,8 | 154,0 | 0,561 | OK |
| off s2 | 145,8 | 140,5 | 0,562 | OK |
| on s0 | 148,9 | 143,5 | 0,564 | OK |
| on s1 | 149,5 | 143,8 | 0,561 | OK |
| on s2 | 151,9 | 146,2 | 0,564 | OK |

Temps moyen : contrôle 152,3 s, GatedV 150,1 s (écart non interprétable, charge
machine partagée). Pic RSS maximal observé 0,564 GiB, très sous la garde de 5,80 Go.
Aucun déclenchement de la garde mémoire ni de la garde de temps.

### 6.2 Pas de passage à 5 graines

Le critère de passage (p < 0,10 sur au moins un banc **et** direction favorable sur les
deux) n'est pas atteint : p = 0,106 sur `wiki_large` (non significatif, et la direction
est défavorable) et p = 0,246 sur `wiki_ext` ; les deux écarts sont positifs (GatedV
moins bon), 0/3 graines gagnantes sur les deux bancs. Le protocole s'arrête donc à 3
graines, conformément à la consigne.

### 6.3 Comparaison à la prédiction écrite avant mesure

Prédiction : **−0,010 bpc sur `wiki_large`, IC90 −0,018 à −0,002**.
Observé : **+0,002540 bpc** (SE 0,000899 ; 0/3 ; signe positif = dégradation).
La prédiction est **fausse** : le signe est inverse, l'écart observé est hors de l'IC90
prédit (décalage de +0,0125 bpc par rapport au centre prédit).

## 7. Verdict

**Échoue.** GatedV (SiLU sur V avant l'agrégation par l'attention linéaire DeltaNet) ne
bat pas le contrôle apparié v7 ls005 sur le protocole réduit : il fait légèrement pire
sur les deux bancs (+0,00233 bpc sur `wiki_ext`, +0,00254 bpc sur `wiki_large`), 0/3
graines gagnantes, différence non significative (p = 0,246 et 0,106). Coût vérifié :
0 paramètre ajouté, +0,0302 % de calcul ajouté (< 0,05 %). Identité au bit près du
drapeau désactivé vérifiée (écart de logits 0,0).

Limites : 3 graines, protocole réduit 400 pas (200 joints + 200 gelés), machine
partagée avec d'autres agents (temps non isolés). L'effet observé est petit et non
significatif, mais il n'est pas favorable ; il n'y a pas de raison de prolonger à
5 graines ni de retenir GatedV en l'état.

## 8. Ce qu'il faut décider ensuite

1. **Ne pas retenir GatedV** comme modification du socle v7 : neutralité à légère
dégradation observée, sans signal favorable. Archiver le concept avec ce résultat.
2. Si Timothée veut une réponse plus ferme sur un effet de cette taille (~0,002 bpc),
il faudrait plus de graines ou le protocole complet 600 + 800 pas ; mais la direction
négative et la prédiction contredite ne le justifient pas en priorité.
3. Rappel des deux faits de code : la tête de sortie est liée au readout CTM (pas à
`W_embed`) ; l'adaptateur étroit écarté était un MLP dense 48→134→48 sans porte, pas
un delta factorisé `y = x + A·B·x` avec porte.

## Repro

```bash
cd agents/gatedv
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 python tests/test_gatedv.py
# relancer les 6 runs appariés (vérifier 0 autre python avant chaque run) :
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 \
  python src/mesurer_gatedv.py --arms off,on --seeds 0,1,2 --steps 400
# agrégat seul :
python src/mesurer_gatedv.py --aggregate-only --seeds 0,1,2 --arm on
```

Le dossier de travail (`base/base_s*.pt`, `e10_tok.pt`) est lu hors dépôt :
`repo/agents/assemblage-v7/work`, ou `--work-root`. Les JSON de mesure sont dans
`mesures/` ; aucun poids n'est versionné.
