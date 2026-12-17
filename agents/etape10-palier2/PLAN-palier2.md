# Étape 10 — palier 2 par 2 : spécification et script

Source : `agents/etape10-conception/PLAN.md`, `schema.md`, `chiffrage.csv`
(branche `freebuff/etape10-conception`). Le palier 10.1 (`agents/etape10-exec`)
n'est ni lu ni modifié ici ; le script consomme ses poids par un manifeste.

## 1. Ce qu'est le palier 2 par 2

### 1.1 Parties (5 paires, ordre exact du PLAN §5)

| ordre | paire | partie partenaire | recette personnalisée de la partie |
|---:|---|---|---|
| 1 | `socle+r1` | tokenisation (r1) | BPE 1024 + encodage ; **aucun gradient** (caractéristiques figées des 1024 jetons BPE : longueur, espace initial, alpha/chiffre, 1er/dernier code, projetées en 48 dims × 0,05) |
| 2 | `socle+r2` | cœur (r2) | noyau causal 5 par canal + EMA apprise (`sigmoid(ema_logit)` init 0,999) ; **SGD momentum 0,9 Nesterov, lr 0,5, EMA 0,999** (recette r2-architecture) |
| 3 | `socle+reseau` | réseau 350 | 350 couches, 8 neurones/couche, 8 liens creux/neurone (22 400 p, mode « lien » du palier 2 ; largeur 4096 disponible par option mais ≈ 15 s par passe) ; tête auxiliaire 10 classes (déciles de fréquence `task_labels_v3`) supervisée à poids 1,0 |
| 4 | `socle+memoire` | mémoire (Titans+TTT) | Titans momentum (μ=0,9, η apprise initialisée 0,05, d_k=d_v=16 sur l'état caché 48), porte scalaire initialisée à 0 ; AdamW (même lr que les parties AdamW) |
| 5 | `socle+regles` | règles (r5) | 5 267 règles n-grammes figées (table 5 267 × 48, clé bigramme jeton précédent/courant) ; **aucun gradient** |

Socle : P.U.L.S.E. 605 538 paramètres (BPE 1024, d=48, seq=128, 2 têtes,
2 sous-espaces, sortie liée, adaptateur 4 842) de `socle-e1`, identique au
contrôle v5/v6.

Écarts d'implémentation assumés, dictés par le budget de la machine :
- le partenaire r2 est le noyau 5 + EMA sur l'état caché du socle (et non le
  conv d=76 autonome de la branche r2) ; son lot effectif dans le palier est 64
  (celui du palier 2) et non 1 024 ;
- le partenaire réseau garde la profondeur 350 et les liens 8, avec largeur 8
  (au lieu de 4 096) pour que 1 000 pas tiennent sous la garde 5,80 Go ;
- r1 et r5 n'ont aucun paramètre entraînable, leur sortie est déterministe.

### 1.2 Liaison (une seule par paire)

Un **pont MLP dense 384** dans l'état caché, sans clé ni mémoire, jamais dans
les logits : `LayerNorm(48) → Linear(48→384) → GELU → Linear(384→48)` (poids de
sortie ×0,5, biais 0), **porte vectorielle 48 initialisée exactement à 0**.
Ordre du forward :
`h = emb(x) + socle.memory(h)` → `h += partenaire(x,h)` → `h += lien(h)` →
`ctm → refine → branches → adapter → norm → head (+ aux_scale × ctm)`.
La porte à 0 est vérifiée à l'init : `max |logits(lien ON) − logits(lien OFF)| = 0,0`
(tolérance 1e-7) ; le contrôle est exactement le socle seul.

### 1.3 Ordre, gel/dégel, budget

Pour chaque graine (0, 1, 2), d'abord les paires dans l'ordre `socle+r1`,
`socle+r2`, `socle+reseau`, `socle+memoire`, `socle+regles`, puis les contrôles
(évaluations indépendantes, après l'entraînement pour que le premier pas réel
démarre tout de suite) :

1. `init` : charge les poids du palier 1 (socle et partenaire), crée la liaison
   à porte 0, vérifie delta logits = 0,0, copie le professeur 1-par-1.
2. **400 pas gelés** : socle et partenaire (y compris tête auxiliaire) gelés ;
   **seule la liaison reçoit du gradient** ; AdamW lr 3e-3, wd 0,01.
3. **600 pas conjoints** : tout est dégelé ; liaison lr 3e-3 ; parties AdamW
   lr 3e-4 (= liaison / 10, PLAN §3 « lr différentielle, liaison 10× la
   partie ») ; partenaire r2 en SGD Nesterov lr 0,5 + EMA 0,999 ; r1 et règles
   sans gradient.
4. `eval` + `export` : évaluation, puis sauvegarde des poids (hors git).

Chaque graine et chaque paire repart des poids du palier 1 (jamais de zéro).
Budget total : 5 paires × 3 graines × (400 + 600) = **15 000 pas**.

### 1.4 Anti-oubli et lot

- **Rejeu 20 %** : 1 pas d'optimiseur sur 5 (pas global multiple de 5, soit
  exactement 200 pas sur 1 000) tire tous ses micro-lots du flux du palier 1
  (`token_batch`, graine de la graine, compteur `replay` croissant) ; les autres
  pas tirent du flux frais (`seed + 1000`, compteur `fresh`). Compteurs
  sauvegardés dans les checkpoints.
- **Distillation du 1-par-1** : professeur = copie gelée socle+partenaire sans
  liaison (poids palier 1, `use_link=False`), température **T = 1,0** (≤ 1),
  perte KL(softmax(prof/T) ‖ softmax(élève/T)) × T², **poids 0,5** ajouté à la
  CE du langage, sur les pas gelés et conjoints.
- **Auxiliaire réseau** : CE des 10 classes cibles (`task_labels[y]`) sur la
  tête auxiliaire, poids **1,0** (PLAN §6 : poids auxiliaire ≥ 1), gradient vers
  la liaison et la tête ; utilisé pour la métrique de sélection.
- **Lot effectif 64** = 8 micro-lots de 8 (accumulation des gradients, un pas
  d'optimiseur par lot), séquence 128 ; `batch = micro_batch × accum` imposé par
  le script. AdamW wd 0,01, clip de norme globale 1,0.

### 1.5 Ce qui est mesuré contre le contrôle

Métriques par paire et par graine (même protocole que le PLAN §4) :
`val_full` (toutes les fenêtres de val.txt), `test40` (40 phrases e10),
**`test élargi` 275 phrases / 24 827 jetons (critère principal)**, `test
externe` 462 phrases / 40 620 jetons (reconstruit depuis val.txt par
`build_test_ext_csv`, jamais vu à l'entraînement), `sélection` (paires avec
routage : `socle+reseau`, hasard = 10 %), pic RSS et temps par étape.

Deux contrôles, même graine et même protocole de mesure :
- **contrôle à budget égal** (critère principal demandé) : socle seul entraîné
  **1 000 pas** = budget total d'une paire (400 gelés + 600 conjoints), même
  flux de données (rejeu 20 % et compteurs fresh/replay), même perte CE + KD
  (professeur = socle initial, T = 1,0, poids 0,5), AdamW lr **3e-4** = lr
  socle de la phase conjointe, wd 0,01, clip 1,0, sans lien ni partenaire ;
- **contrôle statique** : socle seul aux poids du palier 1, sans aucun pas
  supplémentaire (comparaison secondaire).

Seuil de réussite d'une paire : delta apparié (paire − contrôle à budget égal)
sur le test élargi **≤ −2 erreurs-types appariées** (SE = σ_apparié(ddof=1)/√3
sur 3 graines minimum) avec 3/3 graines gagnantes ; pour `socle+reseau`, la
sélection doit aussi gagner **+5 points** sur le hasard (10 %). Sinon : bruit.
Les références v5 (contrôle socle seul 1,941773 ± 0,006928 bpc) restent des
repères, pas le contrôle de ce palier.

## 2. Script, reprise, garde et une seule commande

Dossier `agents/etape10-palier2/` :
- `run_palier2.py` : **une seule commande bloquante**, construit le plan et lance
  le moteur ; `--dry-run` lance l'essai à blanc et l'équivalence.
- `palier2/engine.py` : moteur par étapes (worker = un sous-processus, parent
  sans tenseur, trace JSONL, reprise par trace + sorties, reprise interne
  `state_internal.pt`, garde parent et worker).
- `palier2/measure.py` : RSS/pic multiplateforme (psutil), **garde 5,80 Go**
  (5 800 000 000 o), marge disque **2 Go**.
- `palier2/ckpt.py` : écritures atomiques `.tmp + fsync + os.replace`, garde
  disque (libre − besoin ≥ 2 Go) avant/après écriture.
- `palier2/model.py`, `palier2/stages.py`, `palier2/data.py` : paire, pont,
  partenaires, étapes, évaluations.
- `vendor/pulse` (socle-e1), `vendor/titans_memory.py` (v6), `assets/` (petits
  JSON/CSV du tokenizer et des tests, repris des branches).

Commande de production (bloquante) :
```bash
cd agents/etape10-palier2
python run_palier2.py --run-dir "<run_dir>" \
  --palier1-dir "<sortie palier 10.1>" --tok-pt "<e10_tok.pt>" \
  --test-ext "<test_ext_v6.csv>"          # ou --build-data --train-txt --val-txt --build-test-ext
```
Poids palier 1 attendus : fichiers `socle_s<seed>.pt`, `r1_s<seed>.pt`,
`r2_s<seed>.pt`, `reseau_s<seed>.pt`, `memoire_s<seed>.pt`,
`regles_s<seed>.pt` (ou un `manifest.json` `{"<part>_s<seed>": "chemin.pt"}` ;
variantes `seed<seed>/<part>.pt` acceptées). Un fichier `.pt` peut être un
`state_dict` P.U.L.S.E., une paire complète ou `{"model": ...}`. Par défaut un
poids manquant est une erreur explicite ; `--allow-init-missing` réserve
l'initialisation locale à l'essai à blanc.

Reprise : `trace.jsonl` marque les étapes `ok` avec sorties présentes ; une
relance saute ces étapes (`resumed: true`). Pendant `train_phase`, un
checkpoint interne est écrit tous les 50 pas (`--checkpoint-every`) ; un worker
interrompu reprend depuis ce checkpoint (modèle, optimiseurs, EMA, compteurs,
pas). Disque : 4 étapes par paire-graine (init, gelé, conjoint, éval+export) +
2 étapes par contrôle à budget égal (entraînement 1 000 pas, évaluation) +
1 évaluation contrôle statique par graine, soit **69 étapes** au total.

Supervision et agrégation :
- `launch_palier2_detached.ps1` lance `supervise_palier2.py` en processus
détaché Windows (log `work/logs/supervisor.out.log`, PID
`work/logs/supervisor.pid`) ; le superviseur rappelle `run_palier2.py` en
reprise tant que le plan n'est pas complet (rc=0), avec garde 5,80 Go,
1 thread, checkpoints disque ;
- `aggregate_palier2.py` lit `work/run_palier2` et écrit
`mesures/progress_palier2.json`, `mesures/resultats_palier2.json` et
`mesures/resultats_palier2.md` (deltas appariés contre les deux contrôles,
SE ddof=1, graines gagnantes, t, p bilatérale Student).

Entrées réutilisées du palier 10.1 (trouvées dans
`work/repo/agents/etape10-exec/work/`, non modifié) : socle `base_s0..2.pt`
(copié en `socle_s0..2.pt` dans `work/palier1/`), `e10_tok.pt`
(4 603 786 jetons train / 527 089 val), `test_ext_v6.csv` (462 phrases,
SHA-256 `1ee14819…fe4c8`), preuve r1 direct = par étapes (SHA égaux). r2,
réseau et mémoire n'ont pas de poids 10.1 : ils sont initialisés par
`build_pair` (graine fixe) ; r1 et règles sont des tables figées.

Essai à blanc (`--dry-run`) : corpus minuscule construit depuis les phrases des
assets (pas le corpus), poids palier 1 factices, **2 pas gelés + 2 pas
conjoints** sur `socle+r1` (accumulation 2×8 micro-lots pour tester le chemin
d'accumulation), comparaison des poids/pertes au moteur direct (un seul
processus), reprise, contrôle = PULSE exact, puis 1 pas gelé + 1 pas conjoint
pour chacune des 4 autres paires.

## 3. Chiffrage et suite

Le chiffrage temps/RAM est dans `chiffrage.csv` et les chiffres mesurés dans
`mesures/dry_run.json` / `RAPPORT.md`. Ce qui reste pour les paliers suivants :
- **4 par 4** : une liaison par paire interne + une liaison de groupe (pont MLP
  dense 384), même schéma 400 gelés + 600 conjoints, 3 graines, lot 64, lr 3e-3,
  contrôle = palier 2 ; à écrire : passage de 1 à 2 liaisons par partie et
  agrégation de groupe, reprise depuis les checkpoints du palier 2.
- **8 par 8** : même schéma ; réseau 8× (18,07 Go de poids) par paquets
  (~490 Mo résidents), routage/sélection supervisé.
- **16 par 16** : borne disque 36,15 Go → refus propre avant écriture
  (garde-fou disque déjà en place).
- **Conjoint final** : 1 000 pas, 5 graines, lr socle 1,5e-3, tout dégelé,
  supervisé par le palier précédent ; comparaison au contrôle et verdict
  statistique sur test élargi + test externe.
- **Avant de lancer le palier 2 réel** : fournir les poids du palier 10.1 et le
  `e10_tok.pt` / `test_ext_v6.csv` (ou `--build-data`) ; surveiller le temps
  réellement mesuré (voir RAPPORT.md) car la machine est partagée.
