# R5 par étapes et par paquets — rapport

## 1. Ce qui a été branché

Brique R5 = **règles symboliques, apprentissage sans gradient, évaluation**. Aucun gradient, aucun poids de modèle.

| Élément | Rôle |
|---|---|
| `pulse_essaim/{engine,ckpt,measure}.py` | Moteur d'étapes (branche `freebuff/etapes`), copié tel quel. Un processus par étape, checkpoints disque, garde 5,80 Go, reprise par `trace.jsonl`. |
| `paquets/{engine,resources}.py` | Moteur de paquets (branche `freebuff/paquets-calcul`), copié tel quel : file SQLite disque, gouverneur RAM à 80 %, gros paquets, réduction ordonnée, garde-fou disque. |
| `r5_sym.py` | Les règles : cache de n-grammes 1..5 + magasin de motifs (mot précédent → mot suivant, top-5, compte ≥ 3), construits sur TRAIN en une passe sans gradient, sauvegardés/relus du disque. Réutilise `common.NGramCache` et `exp4_store.WordStore` du dossier `agents/r5/code/`. |
| `r5_stages.py` | Étape `regles` (construit et écrit les règles) et étape `evaluation` (relit les règles, évalue chaque texte par paquets puis réduit dans l'ordre exact). |
| `run_r5.py` | `direct` (référence 1 processus), `etapes`, `resume`, `all` (mesures + invariance + reprise). |

Plan : `regles` → `evaluation`. Sorties de l'étape 1 : `regles.npz` + `magasin.json` (3,12 Mo), libérées après succès de l'étape 2. L'évaluation tourne deux fois par texte : **gros paquets** (le gouverneur choisit : 1 paquet de 49 unités) et **petits paquets forcés** (7 unités) pour prouver l'invariance multi-paquets. Unités = tranches de 2 048 octets ; résultat d'un paquet = p (float64) des positions ; réduction ordonnée = somme séquentielle des pertes, élément par élément.

## 2. Chiffres mesurés (machine : 4 CPU, 8,122 Go, swap 0)

Garde : **5,80 Go** (plafond 6,21 Go, marge 0,41 Go ; OOM noyau observé à 6,04 Go avec l'ancien seuil 6,10 Go). Gouverneur paquets : 80 % du plafond = 4,968 Go.

| | Temps total | Pic mémoire | Détail |
|---|---:|---:|---|
| **Direct (avant)** | **0,817 s** | **292,3 Mo** | un processus : règles (cache 0,141 s, magasin 0,334 s) + évaluation des 5 textes |
| **Par étapes (après)** | **5,741 s** | **291,6 Mo** | somme de 2 étapes ; pic = max des étapes, pas la somme |
| étape `regles` | 2,718 s (calcul 2,073 s) | 291,6 Mo | alloc 2,65 Mo ; sorties 3,12 Mo |
| étape `evaluation` | 3,019 s (calcul 2,315 s) | 251,3 Mo | 10 évaluations par paquets ; entrées règles libérées |

- **Le pic ne baisse pas** : il est déjà à 292 Mo en direct, et les deux étapes culminent à 292 et 251 Mo. Ce pic est l'import de Python + numpy + torch (nécessaire au module d'origine) ; les données R5 ne pèsent que ~2,7 Mo. L'étage n'apporte donc rien sur la RAM ici.
- **Le temps augmente ×7** (0,82 s → 5,74 s) : deux démarrages d'interpréteur + import torch (~2 s chacun) pour 4,4 s de calcul réel. Le surcoût est le prix de l'isolation des processus, pas des paquets.
- **Paquets** : gros = 1 paquet par texte (10 unités pour TUNE, 49 pour les 4 autres), calcul 6,7–38,2 ms, pic 248–251 Mo, 0 réessai OOM, 0 unité en attente à la fin, 1 seul fichier de partie, sortie disque 0,16–0,8 Mo. Petits forcés = 2 paquets (TUNE) et 7 paquets (les autres), même pic, +2 à 10 ms.
- **Garde-fou disque** : quota 700 000 o pour 802 816 o requis → refus **avant calcul**, 49 unités conservées dans la file, 0 partie écrite.

### Bpc (cache 5-grammes, sans gradient) — identiques au tour 1

| texte | bpc | magasin : couverture | top1 | bits/mot couvert |
|---|---:|---:|---:|---:|
| TUNE | 2,0196 | 0,892 | 0,081 | 31,81 |
| VAL | 2,3433 | 0,869 | 0,096 | 31,08 |
| SHIFT | 2,8697 | 0,790 | 0,077 | 32,59 |
| LEAK | 2,1370 | 0,866 | 0,082 | 32,20 |
| UNSEEN | 2,3563 | 0,816 | 0,078 | 32,71 |

Magasin : 5 267 motifs (mot précédent, top-5, compte ≥ 3).

## 3. Invariance : OUI, au bit près

Pour les 5 textes, en gros paquets **et** en 7 paquets forcés :

- `bpc` identique au bit (`struct.pack('<d')` hexadécimal égal, écart 0,0) ;
- `sha256` des prédictions p (float64) identique à l'exécution directe ;
- métriques du magasin identiques ;
- petits paquets = gros paquets.

La somme est faite dans l'ordre exact des unités, par réduction ordonnée des parties ; aucun regroupement de sommes flottantes.

## 4. Reprise : test réel

Processus tué par `SIGKILL` (groupe entier) pendant l'étape `evaluation`, après succès de `regles`. Relance avec reprise :

- `regles` sauté (`resumed: true`, sorties disque préservées) ;
- `evaluation` relancé depuis zéro (les parties non validées sont effacées, le reste du disque est intact) ;
- 0 échec, `eval_paquets.json` et `paquets.csv` présents ;
- bpc après reprise = bpc direct.

## 5. Reste à faire / limites

1. La brique R5 est minuscule en RAM (~2,7 Mo de règles) : le gouverneur met tout en 1 paquet, la garde 5,80 Go n'est jamais approchée. L'étage et les paquets n'apporteront un gain mémoire que sur une brique lourde (réseau, lots, tenseurs).
2. Le pic de 292 Mo vient de l'import torch, imposé par `common.py` / `exp4_store.py` ; un module de règles sans torch ferait tomber le pic sous ~60 Mo.
3. Les `splits/` (corpus brut) ne sont pas dans le dépôt : passer `--data <dossier>` (reconstruits par `code/corpus.py`). `splits` absents → `--data` obligatoire.
4. Non testé : GPU, multi-nœuds, reprise au milieu d'un paquet unique (une étape interrompue est refaite entière).
5. Refaire le test avec le GRU (exp1, exp2) : là, la mémoire et le temps par étape seront comparables à l'exécution directe.

## 6. Rejouer

```bash
cd agents/r5/etapes
python run_r5.py all --data <dossier_des_splits>
python run_r5.py direct --data <splits> --out runs/direct.json
python run_r5.py etapes --data <splits> --fresh
python run_r5.py resume --data <splits>
```

Fichiers de mesures : `mesures/r5_etapes_mesures.json` (tout), `r5_etapes_stages.csv` (par étape), `r5_etapes_paquets.csv` (par set × mode), `r5_etapes_trace.jsonl` (trace brute des étapes). Exclus du dépôt : `runs/` (checkpoints `regles.npz`, files SQLite, parties `.bin`), `__pycache__`, `.venv`.
