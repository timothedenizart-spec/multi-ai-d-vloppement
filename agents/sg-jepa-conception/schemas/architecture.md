# Schéma — couche SG-JEPA pour les mots sur le socle P.U.L.S.E.

```
                        ┌──────────────────────────────────────────────────────┐
                        │  MOT w dans une fenêtre BPE (B, L=128)              │
                        └──────────────────────────────────────────────────────┘
                                          │
   x (B,L) ──► emb(x) ──► + memory(h) ────┤ h_pre (B,L,48)
                                          │
        ┌─────────────────────────────────┼─────────────────────────────────┐
        │                                 ▼                                 │
        │          pool par mot (moyenne des tokens BPE du mot)              │
        │                          s_w (B,W,48)                             │
        │                                 ▼                                 │
        │          Encodeur E_word : LN48 → 48→256 → GELU → 256→256         │
        │                          z_w (B,W,256)                            │
        │                                 ▼                                 │
        │   ┌─────────────────────────────────────────────────────────┐     │
        │   │ Prédicteur P (GRU / SSM / Transformer, d=128, 2 couches)│     │
        │   │  entrée : fenêtre H=16 latents + action a + gravité g   │     │
        │   │  sortie : z_hat_{w+1..w+K}, K=4, récursif, γ=0,9        │     │
        │   └─────────────────────────────────────────────────────────┘     │
        │       │                        │                                  │
        │       ▼                        ▼                                  │
        │   L_rollout (cibles z mêmes  L_comp : T2∘T1, T⁻¹, non-comm.      │
        │   encodeur, sans stop-grad)   SIGReg(z) sur Z (256 proj., 17 nœuds)│
        │                                 │                                 │
        ▼                                 │                                 │
   Injection : h ← h + gate ⊙ W_out(z_w)  │  gate ∈ R^48 initialisée à 0.0  │
        │                                 │                                 │
        ▼                                 │                                 │
   CTM → refine → branches → adapter → norm → head → logits BPE (1024)     │
        │                                                                   │
        └──────────────────► L = L_CE_LM + 1,0·L_rollout + 0,5·L_comp + 0,18·SIGReg
```

## Actions (16 ids one-hot) et gravité (24 valeurs one-hot)

- Action : `genre`, `nombre`, `antonymie`, `synonymie`, `categorie_semantique`,
  `temps_present_futur`, `temps_present_imparfait`, `negation`, `ordre_altere_osv`,
  `ordre_altere_vso`, `ajout_mot`, `suppression_mot`, `categorie_grammaticale`, + 3 méta
  (`inverse`, `identite`, `composition`).
- Gravité : type de relation (8) + famille de mots (8) + registre (4) + schéma de phrase (4)
  = 24, concaténée à l'action (16) → `d_cond = 40` → `Conv1d(k=3)` → `Linear(128→256)` →
  `c_t ∈ R^256`.

## Semigroup

```
z --T1--> z1 --T2--> z12      doit égaler     z --(T2∘T1)--> z_comp
z --T--> zT --T⁻¹--> z       doit revenir à  z
si T1∘T2 ≠ T2∘T1 : z(T2∘T1) doit différer de z(T1∘T2) (marge)
```

## Flux d'entraînement

```
base_s{seed}.pt (2800 pas, 605 538 p)
   │
   ├─ Phase A (conjointe, 600 pas, lots 3601..4200, lr socle 1,5e-3 / couche 3e-3)
   │      L = L_CE_LM + 1,0·L_rollout + 0,5·L_comp + 0,18·SIGReg
   │
   ├─ Phase B (socle gelé, 800 pas, lots 2801..3600, lr couche 3e-3)
   │      même perte, sans gradient sur le socle
   │
   └─ Évaluation : banc propre large/externe + val_full + val_sub256
                  + banc logique (tâches, composition, G1/G2/G3) + coût
```

## Points de contrôle

- `gate` exactement 0 au départ → logits identiques au socle (écart max 0,0).
- Pas de stop-gradient sur les cibles `z` (SIGReg régule).
- Le socle garde sa CE au langage ; la couche n'écrit jamais dans les logits directement.
- Tout est CPU, 1 thread par processus, garde RSS 5,80 Gio, 2 workers max pendant le palier 2.
