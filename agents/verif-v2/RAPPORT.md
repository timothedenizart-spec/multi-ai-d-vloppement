# Rapport verif-v2 — banc propre, réévaluation v6, d_mlp vs d_nokey

Branche `freebuff/verif-v2`, créée depuis `freebuff/verif-assemblage` (`ad28b94`, qui contient
`assemblage-v6` `6259629` et la vérification précédente). Travail fait sur le PC Windows de
Timothée Denizart (torch 2.15.0+cpu, scipy 1.18.1, 1 thread par processus, un seul processus
d'entraînement à la fois, checkpoints et reprise sur disque). Tous les chiffres viennent des
JSON commités dans `mesures/` et des commandes de `src/` (aucune estimation).

## Verdict

**Réussi.** Le banc de test étanche est construit et reproductible (règle et sha256 §1), la
graine 0 est reproduite (§2), les 4 bras v6 + `d_nokey` sont réévalués sur le banc propre
(§3), et `d_mlp` contre `d_nokey` est tranché sur **5 graines** appariées.

- **Ce qui casse** : `d_mlp` n'est **pas** significativement meilleur que `d_nokey`. Sur 5
  graines (0–4), `d_mlp − d_nokey` = **+0,000236 bpc** (SE 0,000414, 2/5 graines gagnantes,
  t = 0,57, **p = 0,598**) sur le banc propre large, et **+0,000062 bpc** (SE 0,000316,
  3/5, t = 0,20, **p = 0,854**) sur le banc propre externe. Les moyennes de `d_nokey` sont
  même très légèrement plus basses sur les deux bancs (large 1,857714 vs 1,857950 ;
  externe 2,013755 vs 2,013817). Le verdict publié « meilleur bras observé = `d_mlp` »
  ne tient pas.
- **Ce qui casse aussi** : « aucune fuite train→test » n'est vrai qu'au sens « ligne entière
  identique ». Au sens 8-grammes de tokens, **149/275 phrases** de `test_large_v3`
  (19 809/24 827 tokens, **79,8 %**) et **228/462 phrases** de `test_ext_v6`
  (29 632/40 620 tokens, **73,0 %**) partagent un 8-gramme avec `train.txt`. Les anciens
  chiffres sont donc mesurés sur des phrases en grande partie déjà vues au moins par
  fragments. Le banc propre garde l'ordre global des bras (plus bas = mieux : ctrl > b > d >
  d_mlp ≈ d_nokey) mais réduit fortement l'échantillon (116 phrases / 4 207 tokens pour le
  large).
- **Ce qui tient** : la reproduction graine 0 (anciens bancs à ≤ 4,1e-4 bpc des publiés,
  params identiques) ; les ponts `b`, `d`, `d_mlp`, `d_nokey` battent nettement le contrôle
  `ctrl` sur le banc propre (3/3 graines, p ≤ 0,025) ; `d` bat `b` en moyenne (−0,001089 bpc
  large, 3/3, p = 0,19 à n = 3 ; l'effet publié sur 10 graines reste la référence) ;
  `d_mlp`/`d_nokey` battent `d` en moyenne (−0,002130 / −0,002727 bpc large, 3/3) et `b`
  (−0,003219 / −0,003816, 3/3).
- **Référence propre retenue** : banc propre de ce rapport (règle §1, sha256 §1) et bras
  **`d_mlp`** (MLP dense 48→192→48 seul, sans clé ni mémoire, 624 354 paramètres) comme
  référence de comparaison — `d_nokey` (627 428 p, avec pont mémoire) est statistiquement
  indiscernable et très légèrement mieux en moyenne (non significatif) ; prendre `d_mlp`
  garde la référence la plus simple. Formulation honnête : « `d_mlp` ≈ `d_nokey`, environ
  0,0022 bpc devant `d` avec clé et ~0,011 bpc devant le contrôle sur le banc propre ».

## 1. Banc de test propre (règle exacte et sha256)

Règle : **n = 8 sur les tokens BPE** du modèle (`e10_bpe1024_oov`, `tok.encode_with_lengths`,
le découpage de l'entraînement et de l'évaluation). Une phrase est retirée si :
1. un de ses 8-grammes de tokens apparaît dans `data.train_ids` (`train.txt`), ou la ligne
   est une sous-chaîne exacte de `train.txt` ;
2. un de ses 8-grammes apparaît dans le texte des 256 fenêtres `val_sub256` (129 tokens
   chacune, `starts = int(i*nw/256)*129`, sans 8-gramme à cheval entre fenêtres) ;
3. son intervalle de tokens recoupe une fenêtre `val_sub256` (règle historique) ou doublon.

Les phrases viennent de `val.txt` (jamais utilisé à l'entraînement) ; `val.txt` entier n'est
pas une exclusion, seul `val_sub256` l'est. Pourquoi pas 8 caractères : testé, il retire
**275/275** et **462/462** phrases (tout texte français partage un 8-gramme de caractères
avec 13,3 Mo de corpus) ; c'est consigné dans `mesures/clean_bench_stats.json`. Index par
hachage 64 bits (collisions ~1e-8), condition « ligne sous-chaîne exacte » vérifiée
littéralement ; script `src/build_clean_bench.py`.

| banc | source | retirées | gardées | sha256 CSV `id,text` | sha256 phrases (1/ligne) |
|---|---|---|---|---|---|
| `test_large_v3` | 275 ph. / 24 827 tok / 69 981 car. | 159 ph. / 20 620 tok (train 8g : 149 ph./19 809 tok ; val_sub256 8g : 9/803 ; intervalle : 1/8 ; doublon 0) | **116 ph. / 4 207 tok / 12 224 car.** | `db24705829b619412f713804117ae9138e104362aa92f1c323857bf25cd432dd` | `fd4c6aa82a3fa0125e18574fcebb24edcb125a294f738e5ab3347700fe6cae9f` |
| `test_ext_v6` | 462 ph. / 40 620 tok / 115 610 car. | 230 ph. / 29 802 tok (train 8g : 228 ph./29 632 tok ; val_sub256 8g : 2/170 ; intervalle : 0 ; doublon 0) | **232 ph. / 10 818 tok / 30 618 car.** | `c56cb312385b208fed10873f75f9ff4b1c33c1d85ca733526ddf6a530248bf26` | `c60bd555fa935f67f288f4848827b891c80c5d495369e1ee5a7a5e9768514f93` |

Sources vérifiées : `train.txt` sha `1372c826…` (4 603 786 tokens), `val.txt` sha `84903d80…`
(527 089 tokens), `test_large_v3.csv` sha `40f0f59d…`, `test_ext_v6.csv` sha `1ee14819…`.
Les CSV propres restent dans `agents/assemblage-v6/work/clean/` (non commités, texte du
corpus) ; ils se reconstruisent à l'identique (`build_clean_bench.py`). Le banc propre est
plus dur en absolu : graine 0 `d` passe de 1,931230 (ancien large) à 1,860611 (propre large)
et de 1,898956 (ancien externe) à 2,009038 (propre externe).

## 2. Reproduction graine 0 et réentraînements

- Anciens bancs, checkpoints graine 0 existants (socle `base_s0` et `ctrl`,`b`,`d`,`d_mlp`) :
  réexécution verif-assemblage comparée aux publiés → écart max |Δ| 2,1e-4 (`ctrl`), 4,1e-4
  (`b`), 2,2e-4 (`d`), 0,8e-4 (`d_mlp`) ; nos évaluations fraîches des mêmes checkpoints sur
  les anciens bancs donnent −1,0e-4 / −3,8e-5 (`ctrl`), −4,0e-5 / +2,9e-5 (`b`),
  +2,2e-4 / +1,8e-4 (`d`), −3,5e-5 / −3,3e-5 (`d_mlp`) ; params identiques. Socle s0 :
  val_full 1,972234, test 2,194007 (réf. 1,972247 / 2,193953).
- Réentraînement avec `src/train_missing.py` (même boucle que `train_v6.py` : AdamW par
  phase, joint 600 batchs 3601..4200 lr socle 1,5e-3 / ponts 3e-3, gelé 800 batchs
  2801..3600 lr ponts 3e-3, `CE_LM` seul sans clé, clip 1,0, 1 thread, garde 5,80 Gio,
  reprise toutes les 50 pas vérifiée : arrêt à 50, reprise au pas 51). Validation par les
  anciens bancs contre les publiés (Δ bpc large / externe, max |Δ| ≤ 3,1e-4) :
  `ctrl` s1 +1,4e-4/+1,6e-4, s2 −6e-6/−3e-6 ; `b` s1 −1,5e-4/+2,7e-4, s2 +4e-6/+4,5e-5 ;
  `d` s1 −3,1e-4/−2,5e-4, s2 +4,6e-5/+1,3e-5 ; `d_mlp` s1 +1,5e-4/+3,1e-4, s2 +7,6e-6/−4,0e-5 ;
  `d_nokey` s0 −1,7e-5/−6,7e-5, s1 −1,3e-4/−5,6e-5, s2 +4,3e-5/+2,3e-5. Toutes les mesures
  réentraînées reproduisent donc le protocole v6.
- Socles graines 1–4 : copies exactes de `agents/assemblage-v7/work/base/base_s*.pt` du
  clone voisin `repo` (même code `base_train.py` aux seules corrections Windows près) :
  état de s0 identique bit pour bit (sha256 des tenseurs `9e26c715…`), métriques s1/s2
  égales à 1e-12 à des entraînements indépendants (`pulse-essaim-axone-couche`). Socles 3–4
  de même provenance (métriques val_full 1,974745 et 1,970082).

## 3. Chiffres des bras sur le banc propre

Banc propre, bpc (plus bas = mieux), moyenne ± écart-type (ddof=0). Tableau 3 graines
(0–2) pour tous les bras (mêmes graines que la tâche 2 publiée) ; `d_mlp` et `d_nokey` ont
aussi 5 graines (0–4).

| bras | banc propre large (0–2) | banc propre externe (0–2) | 5 graines (0–4) large / externe | params |
|---|---|---|---|---|
| ctrl | 1,869615 ± 0,003001 | 2,022815 ± 0,008991 | — | 605 538 |
| b | 1,861926 ± 0,003823 | 2,015338 ± 0,007481 | — | 635 255 |
| d | 1,860837 ± 0,003153 | 2,014182 ± 0,007064 | — | 644 614 |
| d_mlp | 1,858707 ± 0,002896 | 2,013027 ± 0,007739 | **1,857950 ± 0,009933 / 2,013817 ± 0,007777** | 624 354 |
| d_nokey | 1,858110 ± 0,003568 | 2,012786 ± 0,008503 | **1,857714 ± 0,009665 / 2,013755 ± 0,008263** | 627 428 |

Valeurs v6 publiées sur l'ancien banc, mêmes graines 0–2 (large / externe) : `ctrl`
1,940678 / 1,908608 ; `b` 1,934442 / 1,902541 ; `d` 1,933559 / 1,901671 ; `d_mlp`
1,931341 / 1,899850 ; `d_nokey` 1,931318 / 1,899579. L'ordre et les tailles d'écart sont
cohérents ; le banc propre ne renverse aucune conclusion principale sauf le classement
`d_mlp` / `d_nokey`.

Graine 0 détail (propre large / externe) : `ctrl` 1,868438 / 2,016465 ; `b` 1,861024 /
2,010885 ; `d` 1,860611 / 2,009038 ; `d_mlp` 1,857994 / 2,008650 ; `d_nokey` 1,856705 /
2,008060. Anciens bancs graine 0 : `ctrl` 1,935791/1,904363, `b` 1,932395/1,900399,
`d` 1,931230/1,898956, `d_mlp` 1,928349/1,896864, `d_nokey` 1,928192/1,896469.

Comparaisons appariées sur le banc propre (X − Y ; négatif = X meilleur ; SE = σ apparié
ddof=1/√n ; p bilatéral Student) :

| comparaison | graines | métrique | moyenne | SE | X gagnantes | t | p |
|---|---|---|---|---|---|---|---|
| **d_mlp − d_nokey** | **0–4** | **propre large** | **+0,000236** | **0,000414** | **2/5** | **0,57** | **0,598** |
| **d_mlp − d_nokey** | **0–4** | **propre externe** | **+0,000062** | **0,000316** | **3/5** | **0,20** | **0,854** |
| d_mlp − d_nokey | 0–4 | ancien large | +0,000095 | 0,000204 | 2/5 | 0,47 | 0,666 |
| d_mlp − d_nokey | 0–4 | ancien externe | +0,000311 | 0,000186 | 2/5 | 1,67 | 0,170 |
| b − ctrl | 0–2 | propre large | −0,007689 | 0,000642 | 3/3 | −11,98 | 0,0069 |
| b − ctrl | 0–2 | propre externe | −0,007477 | 0,001184 | 3/3 | −6,31 | 0,0242 |
| d − ctrl | 0–2 | propre large | −0,008778 | 0,000511 | 3/3 | −17,18 | 0,0034 |
| d − ctrl | 0–2 | propre externe | −0,008633 | 0,001366 | 3/3 | −6,32 | 0,0241 |
| d_mlp − ctrl | 0–2 | propre large | −0,010908 | 0,000233 | 3/3 | −46,87 | 0,0005 |
| d_mlp − ctrl | 0–2 | propre externe | −0,009788 | 0,001102 | 3/3 | −8,89 | 0,0124 |
| d_nokey − ctrl | 0–2 | propre large | −0,011505 | 0,000402 | 3/3 | −28,63 | 0,0012 |
| d_nokey − ctrl | 0–2 | propre externe | −0,010030 | 0,000812 | 3/3 | −12,35 | 0,0065 |
| d − b | 0–2 | propre large | −0,001089 | 0,000554 | 3/3 | −1,97 | 0,188 |
| d − b | 0–2 | propre externe | −0,001156 | 0,000621 | 2/3 | −1,86 | 0,204 |
| d_mlp − b | 0–2 | propre large | −0,003219 | 0,000655 | 3/3 | −4,91 | 0,0390 |
| d_mlp − b | 0–2 | propre externe | −0,002311 | 0,000222 | 3/3 | −10,41 | 0,0091 |
| d_nokey − b | 0–2 | propre large | −0,003816 | 0,000349 | 3/3 | −10,95 | 0,0082 |
| d_nokey − b | 0–2 | propre externe | −0,002553 | 0,000743 | 3/3 | −3,44 | 0,0753 |
| d_mlp − d | 0–2 | propre large | −0,002130 | 0,000321 | 3/3 | −6,64 | 0,0220 |
| d_mlp − d | 0–2 | propre externe | −0,001155 | 0,000829 | 3/3 | −1,39 | 0,298 |
| d_nokey − d | 0–2 | propre large | −0,002727 | 0,000621 | 3/3 | −4,39 | 0,0482 |
| d_nokey − d | 0–2 | propre externe | −0,001397 | 0,001264 | 2/3 | −1,11 | 0,384 |

Écarts `d_mlp − d_nokey` par graine (propre large, négatif = `d_mlp` meilleur) :
s0 +0,001289 · s1 −0,000453 · s2 +0,000955 · s3 +0,000301 · s4 −0,000911.
Propre externe : s0 +0,000590 · s1 −0,000819 · s2 +0,000954 · s3 −0,000192 ·
s4 −0,000224. Aucun des deux bras n'est battu de façon réelle ; les écarts sont ≪ bruit
entre graines (σ entre graines ≈ 0,010 bpc propre large).

Note d − b : l'effet publié `d − b = −0,001254` (10 graines, p = 0,0005) n'est pas
significatif à n = 3 sur le banc propre (p = 0,19 large), mais le signe et l'ordre de
grandeur sont retrouvés (−0,001089, 3/3 graines) ; rien ne casse, la puissance manque à
3 graines.

## 4. Limites

- Le banc propre large est petit : 116 phrases / 4 207 tokens. Les bpc absolus sont bruités
  (σ entre graines ≈ 0,010) ; les comparaisons appariées restent valides car mêmes phrases
  et mêmes graines.
- Règle n = 8 tokens BPE : les résultats dépendent de n (char 8 viderait le banc ; n plus
  grand garderait plus de phrases). Toute comparaison future doit réutiliser les mêmes CSV
  (sha256 §1).
- Ablations `d_mlp`/`d_nokey` : 5 graines (0–4), dont deux (3,4) réentraînées ici et sans
  chiffre publié d'origine. Les bras `ctrl`,`b`,`d` ont été réentraînés graines 1–2 ici
  (3 graines 0–2 sur le banc propre), pas sur les 10 graines du rapport v6.
- Les socles graines 1–4 viennent du clone voisin `assemblage-v7` (copies exactes du même
  générateur, validées par s0 bit-identique et s1/s2 à 1e-12).
- `test_large_v3` et le test externe restent tirés de `val.txt` (même corpus) ; le banc
  propre garantit l'absence de recoupement par 8-grammes avec `train.txt` et avec
  `val_sub256`, pas une source externe indépendante.
- P-valeurs à n = 3 descriptives (comme dans v6) ; pas de correction de multiplicité.

## 5. Fichiers

- `src/build_clean_bench.py`, `src/eval_clean.py`, `src/train_missing.py`, `src/seed0_check.py`,
  `src/analyze.py`, `src/shims/resource.py`.
- `mesures/clean_bench_stats.json`, `mesures/seed0_repro.json`,
  `mesures/clean_eval/clean_eval_{bras}_s{graine}.json` (19 fichiers),
  `mesures/retrain/arm_{bras}_s{graine}.json` (16 réentraînements),
  `mesures/resume_v2.json`, `mesures/retrain_run.log`, `mesures/retrain_eval.log`.
- Pas de poids, pas de corpus brut, pas de `__pycache__` commités.
