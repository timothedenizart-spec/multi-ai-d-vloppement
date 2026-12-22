# Ajustements d'apprentissage — pulse-essaim (22/12/2026)

Branche `freebuff/ajustements-apprentissage`, dossier `agents/ajustements-apprentissage/`.
Machine locale 4 cœurs sans GPU, Python 3.12.10, torch 2.15.0+cpu, 1 thread par run.

## 1. Protocole

- Banc fiable uniquement : `bench/wiki_ext.csv` (232 phrases, 10 800 jetons) et
  `bench/wiki_large.csv` (116 phrases, 4 611 jetons), copiés depuis la branche
  `freebuff/verification-sprint` (sha256 identiques : `d9327479…a67` et `cfe99caa…ee1`).
- Socle PULSE fige : BPE 1024, d_model 48, séquence 128, **605 538 paramètres**,
  point de contrôle `base_s{seed}.pt` (2800 pas, val ~1,97 bpc).
- Pont `base384` entraîné seul (`DenseBridgeMLP` 48→384→48, 37 440 paramètres, total 642 978).
- **400 pas, graines 0..5**, lots `token_batch(batch=8, seq=128, pas 2801..3200, seed=seed)`,
  AdamW lr 3e-3, décroissance 0,01, écrêtage 1,0, 1 thread, garde mémoire 5,80 Go.
- Contrôle apparié **`base384`** : mêmes graines, mêmes lots, mêmes pas, même lr, même thread.
  Reproduction vérifiée bit à bit contre les JSON de `verification-sprint` :
  graine 0 → 3,374375 / 3,135773 ; graine 1 → 3,363819 / 3,139709 ;
  graine 3 → 3,363129 / 3,127684 (identiques aux 15 décimales).
- Évaluation : `evaluate_phrases_batched` (batch 16, `model.eval()`, `torch.no_grad()`),
  même mesure que la vérification indépendante.
- Chaque piste est un changement isolé, **0 paramètre ajouté**.
- Verdict : delta apparié (bras − base384), erreur-type, p bilatéral (t, df = n−1),
  nombre de graines gagnantes sur 6. Seuil « prometteuse » : p < 0,05 et ≥ 5/6.

**Note machine (honnête)** : d'autres agents travaillaient en parallèle sur la même machine
(processus noyau, structure, axone). En machine libre un run prend ~147–167 s ; sous la
charge partagée, certaines vagues ont pris jusqu'à ~1 200 s de temps réel (le temps CPU et
les 400 pas sont inchangés, 1 thread par run). Le script n'a pas été modifié pour autant.

## 2. Synthèse des pistes

| piste | changement isolé | delta `wiki_ext` | SE | p | gagnantes | delta `wiki_large` | SE | p | gagnantes | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| `cosine` | warmup 20 + cosinus vers 10 % du lr | +0,005047 | 0,000661 | 0,0006 | 0/6 | +0,004242 | 0,000337 | 0,0001 | 0/6 | **écarté** |
| `ema099` | EMA des poids du pont, décroissance 0,99 | +0,004202 | 0,000757 | 0,0026 | 0/6 | +0,003143 | 0,000304 | 0,0001 | 0/6 | **écarté** |
| `ls005` | lissage des étiquettes 0,05 | **−0,008457** (graines 0..5) | 0,001107 | 0,0006 | **6/6** | **−0,006236** | 0,000821 | 0,0006 | **6/6** | **retenu** (voir §4) |

Moyennes absolues (bpc, plus bas = mieux), graines 0..5 :

| bras | `wiki_ext` | `wiki_large` |
|---|---|---|
| `base384` | 3,346672 | 3,113593 |
| `cosine` | 3,351719 | 3,117835 |
| `ema099` | 3,350874 | 3,116736 |
| `ls005` | 3,338215 | 3,107357 |

### Détail par graine (graines 0..5, bpc)

| graine | base384 ext | cosine ext | ema099 ext | ls005 ext | base384 large | cosine large | ema099 large | ls005 large |
|---|---|---|---|---|---|---|---|---|
| 0 | 3,374375 | 3,381118 | 3,379322 | 3,366488 | 3,135773 | 3,141209 | 3,138759 | 3,129191 |
| 1 | 3,363819 | 3,369801 | 3,369914 | 3,355586 | 3,139709 | 3,143694 | 3,144235 | 3,133085 |
| 2 | 3,308107 | 3,311809 | 3,310414 | 3,295421 | 3,082619 | 3,086987 | 3,085196 | 3,073108 |
| 3 | 3,363129 | 3,365595 | 3,364699 | 3,356604 | 3,127684 | 3,130878 | 3,130229 | 3,122120 |
| 4 | 3,332868 | 3,338695 | 3,338627 | 3,327773 | 3,097773 | 3,101373 | 3,100605 | 3,094490 |
| 5 | 3,337735 | 3,343296 | 3,342270 | 3,327420 | 3,098003 | 3,102872 | 3,101391 | 3,091428 |

## 3. Pistes écartées

- **`cosine` — écarté.** La décroissance cosinus dégrade les deux bancs sur 6/6 graines :
  +0,005047 bpc (SE 0,000661, p = 0,0006, +0,151 % relatif) sur `wiki_ext` et +0,004242
  (SE 0,000337, p = 0,0001, +0,136 %) sur `wiki_large`. À 400 pas le modèle progresse
  encore : baisser le lr en fin de run coûte. Prédiction de départ (−0,001 à −0,004) fausse :
  le signe est inverse.
- **`ema099` — écarté.** La moyenne exponentielle (0,99) dégrade les deux bancs sur 6/6 :
  +0,004202 bpc (SE 0,000757, p = 0,0026, +0,126 %) sur `wiki_ext` et +0,003143
  (SE 0,000304, p = 0,0001, +0,101 %) sur `wiki_large`. Sur une trajectoire encore
  descendante, la moyenne retarde les poids de ~100 pas. Prédiction de départ fausse.
  Une décroissance plus courte (0,98, 0,95) n'a pas été testée.

## 4. Piste retenue `ls005` — tenue après seconde vérification et lr voisins

Formule : `F.cross_entropy(..., label_smoothing=0.05)`, cible
`q_c = (1−0,05)·1[c=y] + 0,05/1024`. Coût : 0 paramètre.

1. **6 graines principales (0..5)** : delta moyen **−0,008457** bpc sur `wiki_ext`
   (SE 0,001107, t = −7,64, p = 0,0006, **6/6**, **−0,253 % relatif**) et **−0,006236**
   sur `wiki_large` (SE 0,000821, t = −7,59, p = 0,0006, **6/6**, **−0,200 %**).
2. **Seconde vérification, nouvelles graines 6..9, contrôle apparié** :
   - `wiki_ext` : delta **−0,008361** (SE 0,000935, t = −8,94, p = 0,0030, **4/4**, −0,250 %) ;
   - `wiki_large` : delta **−0,007377** (SE 0,001190, t = −6,20, p = 0,0085, **4/4**, −0,237 %).
   Le gain **tient** : signe, ampleur et taux de victoires sont reproduits sur des graines
   jamais utilisées. Réunion 10 graines (0..9) : −0,008419 (p < 0,0001, 10/10, −0,252 %) sur
   `wiki_ext` et −0,006692 (p < 0,0001, 10/10, −0,215 %) sur `wiki_large`.
3. **Contrôle lr voisins ±10 %** (graines 0..5, même modèle, seul le lr change) :
   - `lr270` (2,7e-3) : delta **+0,000564** sur `wiki_ext` (SE 0,000131, p = 0,0077, 1/6)
     et **+0,000476** sur `wiki_large` (SE 0,000125, p = 0,0127, 1/6) — dégrade ;
   - `lr330` (3,3e-3) : delta **−0,000495** sur `wiki_ext` (SE 0,000124, p = 0,0105, 5/6)
     et **−0,000400** sur `wiki_large` (SE 0,000132, p = 0,0291, 5/6) — gain ~17 fois plus
     petit que `ls005` ;
   - `ls005` reste à lr 3,0e-3 (pas un lr plus fort) et gagne 10/10 graines.
   Donc **`ls005` n'est pas un effet de lr déguisé** : bouger le lr de ±10 % ne reproduit
   ni l'ampleur ni la régularité du gain.
4. **Verdict : retenu.** Gain relatif chiffré : **−0,252 % sur `wiki_ext`** et
   **−0,215 % sur `wiki_large`** (10 graines). Réserve : l'effet est petit en bpc absolu
   (< 0,01 bpc), mesuré sur un seul domaine (Wikipédia) et sur 400 pas de pont avec socle
   gelé ; la confirmation sur d'autres lots, d'autres budgets et le socle dégelé reste à faire.

## 5. Pistes non mesurées (assumées)

Choisies mais non exécutées faute de temps machine (contention) : `dropout10` (dropout 0,10
sur l'activation cachée du pont) et `init025` (échelle 0,25 au lieu de 0,5 pour la sortie du
pont). Le script les implémente et les accepte via `--arms dropout10,init025`, mais aucun
chiffre n'a été produit : **pas de verdict**. Non étudiés non plus : décroissance des poids
(wd), écrêtage du gradient, taille de lot, ordre/difficulté des exemples, biais de sortie,
échelles par couche, autres termes de régularisation.

## 6. Fichiers et reproduction

```
agents/ajustements-apprentissage/
  RAPPORT.md                      ce rapport
  src/mesurer.py                  script unique (entraînement, évaluation, agrégat)
  bench/wiki_ext.csv, wiki_large.csv, meta.json   banc copié de verification-sprint
  mesures/{bras}_s{graine}.json   44 JSON de mesures + resume.json
  pistes/cosine/RAPPORT.md        rapport de piste
  pistes/ema099/RAPPORT.md
  pistes/ls005/RAPPORT.md
```

Tout refaire (contrôle + 3 pistes + lr voisins + réplication) :

```bash
cd agents/ajustements-apprentissage
# graines 0..5 : base384, cosine, ls005, ema099, lr270, lr330
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 python src/mesurer.py --workers 4
# réplication ls005 sur graines 6..9 (contrôle apparié)
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 python src/mesurer.py --arms base384,ls005 --seeds 6,7,8,9 --workers 4
# agrégat seul
python src/mesurer.py --aggregate-only
```

Le script lit le socle, le tokenizer et le corpus tokenisé depuis un dossier `sprint-ponts`
voisin (`sprint-ponts/agents/sprint-ponts`), ou la variable `PULSE_SPRINT_DIR`. Aucun poids
n'est écrit dans le dossier de l'agent (`work/` est ignoré et supprimé du commit).

## 7. Ce qu'il faut demander à Timothée

- Un banc indépendant plus grand ou multi-domaines : l'effet de `ls005` (~0,007 bpc) est
  petit, et un seul banc Wikipédia ne suffit pas à trancher un effet < 0,01 bpc.
- Validation de `ls005` sur le protocole complet (socle dégelé, plus de pas, autre
  objective/lr, plusieurs largeurs de pont) avant intégration au cœur du modèle.
- Décision sur `dropout10` / `init025` et les autres pistes non mesurées : les lancer ou
  les laisser de côté.
- Une machine moins partagée (ou une fenêtre réservée) : d'autres agents tournaient en
  parallèle, ce qui a fait dépasser 5 min de temps réel à certains runs malgré 1 thread et
  un temps CPU inchangé.
