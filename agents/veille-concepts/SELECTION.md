# SELECTION — 3 meilleurs concepts et plans de mesure

Branche `freebuff/veille-concepts`, dossier `agents/veille-concepts/`.
Décision proposée le 24 décembre 2026, à partir de l'état réel du dépôt
(voir `CONCEPTS.md` §0) et des sources (`SOURCES.md`). Les plans ci-dessous
ont été écrits avant mesure ; la mesure LAWA du 24 décembre 2026 est
ajoutée en §3.5, et le sort de GatedV en §3.6.

## 1. Synthèse de la sélection

| rôle | concept retenu | coût | prédiction (hypothèse) | pourquoi lui |
|---|---|---|---|---|
| **Architecture** | **GatedV** : `v ← SiLU(v_proj(x))` dans DeltaNet | 0 p, ~192 ops/jeton (+0,03 %) | −0,004 à −0,010 bpc `wiki_large` | 0 p, 0 changement de forme, seul mécanisme de la short-list actif sur le socle existant ; test déjà en cours ailleurs |
| **Apprentissage** | **LAWA** : moyenne des derniers checkpoints du pont | 0 p, 0 MAC inférence | −0,004 à +0,002 bpc (400 pas) ; −0,003 à −0,008 si fin de phase gelée | strictement gratuit en inférence ; se mesure **sans réentraîner** ; retour corrigé de `ema099` |
| **Couche expérimentale** | **PORTE-DELTA** : `y = x + g(x)·Δ(x)`, `g` init 0 | 6 752 p, 6 536 MACs (+1,03 %) | −0,002 à −0,005 bpc `wiki_large` | respecte le contrat `x → delta`, porte à zéro = identité au bit près, s'insère dans `couche.py` sans toucher v7 |

Ce qui **n'est pas sélectionné** : ReZero (C4), z-loss/softcap (C5, déjà
codé/non mesuré), PDR (C6), lier `emb`/`head` (C7), Muon (C8), `dropout10` /
`init025` (C9, déjà en file), G1/G2 (C10, sans attention dans le socle).

---

## 2. Plan d'amélioration de GatedV (architecture)

### 2.1 Placement exact dans le code

Dans `agents/couche-experimentale/vendor/socle_e1/pulse/memory.py`, classe
`DeltaNetMemory.forward` (lignes ~60–70) :

```python
q = F.normalize(self.q_proj(x).view(b, length, heads, dh), dim=-1)
k = F.normalize(self.k_proj(keys_src).view(b, length, heads, dh), dim=-1)
v = self.v_proj(x).view(b, length, heads, dh)
v = F.silu(v)                      # <-- GatedV (C1 / V1), 0 paramètre
```

Le reste de la boucle delta (`v_pred`, `delta`, `state`, lecture par `q`) est
inchangé. Comme `v` est utilisé à l'écriture **et** le readout est linéaire,
cela correspond à `SiLU(V)` avant agrégation. Aucun pooling inter-position :
la causalité est conservée.

### 2.2 Variantes, dans l'ordre de mesure

1. **V1 — GatedV pur** : `v = F.silu(v)` (0 p, ~192 ops/jeton). Mesure
   principale. Comparer aussi `base` réentraîné sans GatedV (mêmes graines,
   mêmes lots) : en effet, GatedV modifie la sortie au pas 0, il faut donc un
   contrôle apparié complet, pas les checkpoints `base_s*.pt` existants seuls
   (on peut partir des mêmes `base_s*.pt` comme initialisation et entraîner
   les 600+800 pas avec/sans GatedV).
2. **V2 — porte sigmoïde apprise sur V** : `v = σ(v·w_h + b_h)·v`, un `w_h`
   par tête (2 têtes → 4 p, 4 MACs/jeton), ou par canal (48 p, 48 MACs) si V2
   tête seule montre un signal. Source : Bu et al. (value-state gated
   attention).
3. **V3 — `SiLU(q)` aussi** : uniquement si V1 gagne ; comparer au risque de
   casser `F.normalize(q)`.
4. **V4 — contrôle `v ⊙ tanh(v)`** : le papier GatedV le donne moins bon ;
   à ne lancer que si V1 est positif, pour vérifier que ce n'est pas un simple
   effet de contraction des valeurs.
5. **G2/G1** : hors périmètre tant qu'il n'y a pas d'attention softmax dans le
   socle (le pont d'attention a été mesuré nul ici).

### 2.3 Ce que GatedV ne fait pas

- Ne remplace pas une augmentation de capacité : 0 paramètre. Si le gain
  venait de la porte V2, c'est un signal de régularisation des valeurs, pas de
  capacité.
- Ne s'applique pas au pont `DenseBridgeMLP` (pas de V) ; ne pas le confondre
  avec `relu2`/`swiglu256` (activation du pont).
- Ne se mesure pas sur un checkpoint gelé : il faut réentraîner, car la sortie
  change dès le pas 0.

---

## 3. Recette exacte de LAWA (apprentissage)

### 3.1 Réponse honnête sur le statut

Le dépôt a déjà mesuré **`ema099`** (`ajustements-apprentissage`, 6 graines,
400 pas de pont, socle gelé, lr 3e-3 constant) : moyenne exponentielle
`m_t = 0,99·m_{t-1} + 0,01·θ_t` sur les 37 440 p du pont → **+0,0042 bpc
`wiki_ext`, +0,0031 `wiki_large`, 0/6 gagnantes : écarté**. Cause : la perte
descend encore à 400 pas, moyenner retarde les poids de ~100 pas. LAWA est
donc un **retour d'une piste écartée** avec une recette différente (moyenne
uniforme d'une fenêtre plus courte). Le premier rapport annonçait −0,008 bpc
sans connaître `ema099` ; notre prédiction est abaissée (§1).

### 3.2 Quels checkpoints, quel espacement, quelle moyenne

Deux cadres, du moins coûteux au plus long :

- **A. Protocole réduit existant** (200 pas joint + 200 pas gelé, socle
  `base_s0..9`, lot 8×128, lr socle 1,5e-3 / pont 3e-3, lissage 0,05) :
  sauvegarder le `state_dict` du pont (37 440 flottants) tous les **ν = 10
  pas** pendant la phase gelée (200 pas → 21 checkpoints : pas 1, 11, …, 200
  de la phase gelée).
- **B. Protocole complet v7** (600 pas joints + 800 pas gelés, ordre B,
  graines 0..5, défaut `ls005`) : sauvegarder le pont tous les **ν = 25 pas**
  pendant la phase gelée (800 pas → 33 checkpoints), et seulement le pont
  (le socle est strictement inchangé pendant la phase gelée ; inutile de
  stocker 605 538 flottants à chaque fois).
- Moyenne **arithmétique uniforme** des `state_dict` flottants du pont :
  `θ_LAWA = (1/k) Σ_{j=0..k-1} θ_{T - j·ν}`, où `T` = dernier pas de la
  phase gelée. Ne moyenner que les tenseurs flottants (poids, biais, norme
  LayerNorm, porte 48) ; ne pas toucher aux buffers entiers. Pas de
  BatchNorm dans le pont (LayerNorm seulement), donc **aucune passe de
  recalcul de statistiques**.
- Fenêtres à évaluer : `k=4, ν=25` (100 pas), `k=4, ν=10` (40 pas),
  `k=5, ν=50` (250 pas), `k=8, ν=25` (200 pas). Pour comparer, évaluer aussi
  le checkpoint final `θ_T` et la moyenne des 2 derniers checkpoints.
- **Ne jamais moyenner entre graines différentes** (model soup) : les
  permutations de neurones rendent la moyenne destructrice (Wortsman 2022,
  effondrement BERT-large CoLA 63,1→1,90). La moyenne doit rester sur **une
  seule trajectoire**.

### 3.3 Comment mesurer sans réentraîner

1. Pendant un run d'entraînement normal (aucun pas en plus, juste un
   `torch.save` de 150 Ko ou une moyenne en mémoire), écrire les checkpoints
   du pont dans `work/` non versionné.
2. Hors ligne, charger le socle `base_s{seed}.pt`, reconstruire
   `PulseConfirm(base, arm="ls005")`, remplacer les poids du pont par la
   moyenne, appeler `evaluate_phrases_batched(model, tok, rows,
   batch_size=16)` sur `bench/wiki_ext.csv` et `bench/wiki_large.csv`
   (`model.eval()`, `torch.no_grad()`), exactement comme les autres rapports.
3. Aucun gradient, aucun optimiseur, aucun pas d'entraînement : c'est un
   **forward d'évaluation** sur les poids moyennés.
4. Comparaison appariée `LAWA − θ_T` (même graine, même run, même checkpoint
   final) : Δ moyen, SE appariée, p bilatéral Student, gagnantes/6. La
   comparaison à `base384` publié n'est pas nécessaire pour le verdict LAWA :
   le contrôle naturel est le **checkpoint final du même bras**.
5. Pour limiter le risque de choix a posteriori (plusieurs fenêtres testées),
   choisir la fenêtre sur graines 0..3 et confirmer sur 4..5, ou appliquer une
   correction de multiplicité ; ne rapporter que la fenêtre préférée, sans
   présenter la meilleure de 8 fenêtres comme un résultat unique.

### 3.4 Ce qui ferait retenir LAWA

- `Δ(LAWA − θ_T) ≤ −0,003 bpc` sur `wiki_ext` **et** ≥ 5/6 graines, sur au
  moins une fenêtre choisie d'avance ; ou signe cohérent sur les deux bancs
  (`wiki_ext` 10 800 jetons, `wiki_large` 4 611 jetons).
- Si toutes les fenêtres sont ≥ 0 : **écarter définitivement LAWA/EMA** pour
  ce protocole et le noter (le modèle progresse encore à la fin ; il faudrait
  un lr qui décroît ou un run plus long pour que la moyenne paie).
- Point de vigilance : si un jour `cosine` ou une décroissance de lr est
  adoptée, LAWA redevient pertinent (la littérature montre averaging +
  annealing comme optimum, Ajroldi 2025).

### 3.5 Mesure LAWA — résultats réels (24 décembre 2026)

Protocole : v7 ordre B réduit 400 pas (200 joints batchs 3601..3800, socle
lr 1,5e-3, pont lr 3e-3 ; 200 gelés batchs 2801..3000, socle gelé, pont
lr 3e-3), ls005, AdamW wd 0,01, clip 1,0, batch 8, seq 128, lissage 0,05,
1 thread, garde 5,80 Go, graines 0..2. Checkpoints du pont (37 440 p)
sauvegardés tous les 5 pas pendant la phase gelée (40 checkpoints : pas 5 à
200, dossier temporaire hors dépôt `%TEMP%/pulse_lawa_ckpts/seed{N}/`).
Mécanisme `average_state_dicts` (accumulation float64, un seul arrondi
float32) : **tests bit-exact 4/4**. Contrôle apparié = dernier checkpoint seul
(pas 200 gelé, même run). Éval CE non lissée via `evaluate_phrases_batched`
batch 16, `eval()`, `no_grad()`, bancs `bench/wiki_ext.csv` (232 phrases,
10 800 jetons) et `bench/wiki_large.csv` (116 phrases, 4 611 jetons), SHA
vérifiés. Commandes : `python src/mesurer_lawa.py --single --seed {0,1,2}`
puis `--aggregate-only --seeds 0,1,2` (JSON : `mesures/lawa_s0..2.json`,
`mesures/resume_lawa.json`). Aucun run n'a été lancé pendant qu'un autre
processus Python tournait (attente jusqu'à la fin du balayage ANTI).

Valeurs (bpc) :

| graine | contrôle ext | contrôle large | k2 ν10 ext | k4 ν10 ext | k8 ν10 ext | k4 ν25 ext | k8 ν25 ext |
|---|---|---|---|---|---|---|---|
| 0 | 3,288152 | 3,043296 | 3,288252 (+0,000100) | 3,287696 (−0,000456) | 3,286774 (−0,001378) | 3,286630 (−0,001522) | 3,286809 (−0,001343) |
| 1 | 3,291372 | 3,069307 | 3,290693 (−0,000679) | 3,290774 (−0,000598) | 3,291274 (−0,000098) | 3,291559 (+0,000187) | 3,294104 (+0,002732) |
| 2 | 3,251538 | 3,028471 | 3,251798 (+0,000260) | 3,251639 (+0,000102) | 3,250299 (−0,001238) | 3,250249 (−0,001288) | 3,252270 (+0,000733) |

Valeurs `wiki_large` (bpc) :

| graine | contrôle large | k2 ν10 large | k4 ν10 large | k8 ν10 large | k4 ν25 large | k8 ν25 large |
|---|---|---|---|---|---|---|
| 0 | 3,043296 | 3,043671 (+0,000374) | 3,043531 (+0,000234) | 3,042273 (−0,001023) | 3,042073 (−0,001224) | 3,041749 (−0,001547) |
| 1 | 3,069307 | 3,068927 (−0,000380) | 3,069135 (−0,000172) | 3,069869 (+0,000562) | 3,070006 (+0,000699) | 3,072322 (+0,003015) |
| 2 | 3,028471 | 3,028927 (+0,000456) | 3,029079 (+0,000608) | 3,028069 (−0,000403) | 3,028003 (−0,000469) | 3,030086 (+0,001615) |

Écarts appariés LAWA − dernier checkpoint (n=3 graines, SE appariée, t de
Student bilatéral df=2) :

| variante | banc | Δ moyen (bpc) | SE | t | p | gagnantes | relatif |
|---|---|---|---|---|---|---|---|
| k2 ν10 | wiki_ext | −0,000106 | 0,000290 | −0,37 | 0,749 | 1/3 | −0,003 % |
| k2 ν10 | wiki_large | +0,000150 | 0,000266 | +0,56 | 0,630 | 1/3 | +0,005 % |
| k4 ν10 | wiki_ext | −0,000317 | 0,000214 | −1,49 | 0,276 | 2/3 | −0,010 % |
| k4 ν10 | wiki_large | +0,000223 | 0,000225 | +0,99 | 0,425 | 1/3 | +0,007 % |
| **k8 ν10** | wiki_ext | **−0,000905** | 0,000405 | −2,23 | 0,155 | **3/3** | −0,028 % |
| **k8 ν10** | wiki_large | **−0,000288** | 0,000461 | −0,62 | 0,596 | 2/3 | −0,009 % |
| k4 ν25 | wiki_ext | −0,000874 | 0,000535 | −1,63 | 0,244 | 2/3 | −0,027 % |
| k4 ν25 | wiki_large | −0,000331 | 0,000559 | −0,59 | 0,614 | 2/3 | −0,011 % |
| k8 ν25 | wiki_ext | +0,000707 | 0,001177 | +0,60 | 0,609 | 1/3 | +0,022 % |
| k8 ν25 | wiki_large | +0,001027 | 0,001349 | +0,76 | 0,526 | 1/3 | +0,034 % |

Coût et contraintes par run : 157,4 s / 154,9 s / 154,3 s au total (dont
entraînement 141,9 / 139,0 / 138,7 s ; éval 12,3 / 12,5 / 12,5 s ; RSS pic
max 0,592 GiB) ; garde 5,80 Go respectée ; garde 300 s respectée sur les
3 runs ; 1 thread.

Comparaison à la prédiction prudente (−0,004 à +0,002 bpc) : **confirmée**.
Tous les écarts moyens tombent dans la bande, avec un maximum de −0,000905
bpc (k8 ν10, `wiki_ext`), soit ~4,4× moins que l'extrémité favorable de la
prédiction et 3,3× sous le seuil de rétention −0,003.

**Verdict : LAWA échoue comme concept à adopter sur ce protocole.** La
seule fenêtre au signe cohérent sur les deux bancs est k=8, ν=10
(−0,0009 bpc ext, 3/3 ; −0,0003 large, 2/3), mais p = 0,155 / 0,596 et la
taille est négligeable. Seuil de rétention (§3.4 : Δ ≤ −0,003 bpc et ≥ 2/3
pour n=3) **non atteint**. On ne retient ni LAWA ni EMA ; k=8 ν=10 est la
fenêtre la moins mauvaise (à revoir si une décroissance de lr est adoptée un
jour).

**Ce qu'il reste à décider** : (1) confirmer l'abandon de LAWA/EMA pour v7
(toute moyenne de checkpoints retarde ici des poids qui progressent encore) ;
(2) si Timothée veut réessayer la piste, elle demande un lr décroissant ou un
run plus long, pas une nouvelle fenêtre sur les mêmes 400 pas.

### 3.6 GatedV — statut

**GatedV rejeté (+0,0023 ext / +0,0025 large, 0/3, p non significatif,
commit 86bc813), écarté de l'intégration.** Le chiffre vient du chantier
`gatedv-wt` ; il n'a pas été refait ici.

---

## 4. PORTE-DELTA — couche expérimentale

### 4.1 Interface x → delta et porte à zéro

Contrat existant de `agents/couche-experimentale/src/couche.py` :
`ExperimentalLayer.forward(x: (B,L,48)) -> {"delta": (B,L,48), "aux": opt}` ;
le modèle fait `h = h + lout["delta"]` après le pont v7. Pour PORTE-DELTA,
nouvelle classe `PorteDeltaLayer(ExperimentalLayer)` :

```python
class PorteDeltaLayer(ExperimentalLayer):
    name = "porte_delta"
    def __init__(self, d_model=48, hidden=64, gate_rank=8, gate_init_scale=0.0):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.inp = nn.Linear(d_model, hidden)
        self.out = nn.Linear(hidden, d_model)
        self.gate_in = nn.Linear(d_model, gate_rank)   # 48 -> 8
        self.gate_out = nn.Linear(gate_rank, 1, bias=False)
        nn.init.zeros_(self.gate_out.weight)            # g(x) = 0 exactement
        with torch.no_grad():
            self.out.weight.mul_(0.5)
            self.out.bias.zero_()
        self.scale = nn.Parameter(torch.tensor(gate_init_scale))
        self.last_gate = None                           # pour la surveillance

    def forward(self, x):
        z = self.norm(x)
        delta = self.out(F.gelu(self.inp(z)))           # Δ(x)
        g = torch.tanh(self.gate_in(z))                 # (B,L,r)
        g = self.gate_out(g).squeeze(-1) + self.scale   # (B,L)
        out = g.unsqueeze(-1) * delta
        self.last_gate = g.detach()
        return {"delta": out, "gate": g}
```

À l'initialisation : `gate_out.weight = 0` et `scale = 0` → `g(x) = 0` pour
toute entrée → `delta = 0` → logits identiques **au bit près** à v7 (même
exigence que NAB). Dès le premier pas, le gradient sur `gate_out.weight` est
`∂L/∂g · tanh(gate_in(z))`, non nul si `tanh(gate_in(z)) ≠ 0` ; la porte peut
donc s'ouvrir. Attention : `self.gate_out` a un biais par défaut ; le mettre à
`bias=False` pour que l'initialisation suffise ; si on garde un biais, le
mettre à 0 aussi.

Coût de P1 (h=64, r=8) : params = norm 96 + `inp` 3 136 + `out` 3 120 +
`gate_in` 392 + `gate_out` 8 + `scale` 1 = **6 753 p** (6 752 sans `scale`
redondant) ; MACs/jeton = 3 072 + 3 072 + 384 + 8 + 1 = **6 537**
(+1,03 % de 634 819,5). Pour h=96 : +2 832 p et +3 072 MACs environ, voir
tableau `CONCEPTS.md` §4.

### 4.2 Place dans le code v7

- **Point d'insertion** : dans `PulseV7Couche.forward`, juste après le pont,
  comme la couche NAB actuelle :

```python
h = vs.base.emb(x)
h = h + vs.base.memory(h)
h = h + vs.mlp(h)
lout = self.layer(h)          # PORTE-DELTA ici
h = h + lout["delta"]         # identique v7 si porte = 0
ctm = vs.base.ctm(h)
...
```

- **Pourquoi ici** : la couche voit l'état déjà enrichi par `memory` et le
  pont ; elle est dans le contrat `x → delta` ; elle ne modifie ni le socle
  ni le pont, donc les deux phases (conjointe puis gelée) s'appliquent sans
  changement.
- **Alternative à tester plus tard** : insérer la porte dans le pont lui-même
  (`h + g(h)⊙mlp(h)`), mais alors le modèle n'est plus v7 + couche : à garder
  pour une confirmation séparée, pas pour la couche expérimentale.
- **Drapeau** : ajouter `"porte_delta"` à `SLOTS` et au constructeur
  `build_layer` ; `layer="none"` reste le défaut v7 inchangé.

### 4.3 Tests prévus (calqués sur `tests/test_couche.py`, 8 tests existants)

1. `layer="none"` : logits bit à bit identiques à `PulseConfirm(arm="ls005")`
   (octets int32), params 642 978.
2. `layer="porte_delta"` avec `gate_out.weight=0` et `scale=0` : logits
   bit à bit identiques à v7 (écart max 0,0) ; `last_gate` exactement nul ;
   le pont est le même que le contrôle (init RNG non décalée).
3. Porte forcée non nulle (`gate_out.weight` rempli à 0,05) : la sortie change.
4. Params/MACs : 6 752 p (h=64, sans `scale`) et 6 536 MACs/jeton pour la
   couche ; total 649 730 p et 641 355,5 MACs/jeton (×1,0103) ; désactivée
   0 p / 0 MAC.
5. Gradient : gradient non nul sur `gate_out`, `gate_in`, `inp`, `out` après
   un backward ; gradient de la porte non nul pour au moins une position ;
   pas de couplage entre positions (causalité par position : modifier `x[t]`
   ne change pas `delta[t']` pour `t' ≠ t`).
6. Deux phases : phase 1 conjointe (socle, pont, couche bougent) ; phase 2
   gelée (socle strictement inchangé au bit près, pont et couche bougent).
7. `state_dict` aller-retour strict, logits identiques au bit près.
8. Surveillance de porte : `mean|g|`, `max|g|` enregistrés par pas ; alerte si
   `mean|g| < 1e-4` après 100 pas (porte morte) ; aucun `aux` (contrairement
   à NAB, pas de perte d'équilibrage).
9. Non-régression : les autres emplacements (`sursaut`, `vital`, `head`,
   `memoire_rapide`) restent non branchés et refusés par `build_layer` s'ils
   sont inconnus.

---

## 5. Protocole apparié proposé (commun aux 3)

### 5.1 Deux niveaux

- **Écran rapide (fidèle aux mesures pont existantes)** : socle
  `base_s{seed}.pt` gelé, 400 pas (`token_batch(batch=8, seq=128, pas
  2801..3200, seed=seed)`), lr pont/couche 3e-3, AdamW wd 0,01, clip 1,0,
  lissage 0,05 (défaut v7), évaluation non lissée. Graines 0..5 (6 graines),
  éventuellement 6..9 en réplication. Bancs `wiki_ext.csv` (critère,
  232 phrases, 10 800 jetons) et `wiki_large.csv` (116 phrases, 4 611 jetons),
  SHA-256 vérifiés, `evaluate_phrases_batched` batch 16, `eval()`,
  `torch.no_grad()`.
- **Confirmation (protocole complet v7 définitif)** : ordre B complet —
  600 pas **conjoints** (batchs 3601..4200, lr socle 1,5e-3, lr pont/couche
  3e-3) puis 800 pas **gelés** (batchs 2801..3600, socle gelé, lr pont/couche
  3e-3), lissage 0,05, graines 0..5. C'est là que `ls005` a montré son gain
  ~10× plus grand que sur 400 pas gelés. Pour GatedV, le socle bouge : les
  deux phases sont obligatoires dans les deux bras (avec/sans GatedV), en
  partant des mêmes `base_s*.pt` et des mêmes lots.

### 5.2 Contrôles et statistiques

- **GatedV** : contrôle = même recette sans `F.silu(v)` (réentraîné, pas les
  checkpoints publiés) sur les mêmes graines/lots/init.
- **LAWA** : contrôle = checkpoint final de la **même** trajectoire ; LAWA ne
  change pas l'entraînement, seulement l'évaluation des poids moyennés.
- **PORTE-DELTA** : contrôle = `layer="none"` (v7 ls005 bit à bit) ; second
  contrôle P4 (même Δ, porte statique) pour séparer « MLP ajouté » de « porte
  dépendant de x ».
- Δ = bras − contrôle apparié par graine (négatif = meilleur). SE appariée
  `ddof=1 / √n`, t de Student bilatéral `df=n−1`, p, graines gagnantes /6.
  Critère de rétention proposé : **Δ ≤ −0,002 bpc (GatedV, PORTE-DELTA) ou
  ≤ −0,003 (LAWA) et ≥ 5/6 graines**, et signe favorable sur le second banc.
  Signaler la multiplicité (3 concepts × 2 bancs) ; une p entre 0,05 et 0,10
  est un signal à répliquer, pas une preuve.
- **Coût** : rapporter params et MACs linéaires / jeton avec la convention v7
  (hors biais/norm/activation/softmax ; backward ≈ ×2), ratio vs v7
  (634 819,5 MACs/jeton, 642 978 p), et temps mural par pas **seulement**
  machine libre ; garde mémoire 5,80 Go ; 1 thread par run.
- **Ordre des runs** : (1) GatedV V1 vs contrôle sur 400 pas gelés + pont,
  graines 0..2 (écran) ; si Δ ≤ −0,003 et ≥ 2/3 → 6 graines puis protocole
  complet. (2) PORTE-DELTA P1 + P4 vs `none`, 400 pas en deux phases
  (200+200) graines 0..2 → 6 graines ; si signal → protocole complet 600+800.
  (3) LAWA : réutiliser les checkpoints du run PORTE-DELTA/v7 complet, zéro
  pas supplémentaire ; fenêtres d'avance, graines 0..3 puis 4..5.

### 5.3 Ce qu'il faut de Timothée

1. **Confirmer la base de la branche** (`freebuff/couche-experimentale`,
   d3a46a1) et le choix GatedV / LAWA / PORTE-DELTA, ou dire lequel des trois
   il veut voir en premier.
2. **Arbitrer GatedV** : un test tourne déjà dans `gatedv-wt`
   (`agents/gatedv/` non commité) ; ne pas lancer un doublon avant de lire ce
   rapport. Dire si V1 est appliqué à DeltaNet `v_proj` ou à une autre
   « valeur ».
3. **Autoriser une fenêtre machine** pour l'écran (GatedV 3 graines × 400 pas,
   PORTE-DELTA 3 graines × 400 pas) et pour les checkpoints LAWA si les runs
   existants n'ont pas été sauvegardés.
4. **Trancher `ema099` vs LAWA** : `ema099` est écarté dans le dépôt ; si
   Timothée juge le résultat `ema099` suffisant, LAWA est une variation sans
   inscrire la piste dans `ajustements-apprentissage`.
5. **Décider de l'insertion de PORTE-DELTA** dans la branche d'intégration
   (`agents/couche-experimentale/src/couche.py`, slot `porte_delta`), et du
   banc de confirmation (100 M jetons / plus long) avant toute adoption.
