# Étape 10 — schéma

## Schéma des paliers

```
Palier 1 par 1 : chaque partie seule, en direct, aucune liaison
  [socle] [r1] [r2] [réseau350] [r5] [mémoire] [s1] [JEPA] [pont]

Palier 2 par 2 : une liaison dans l'état caché entre chaque paire
  [socle]──pont──[r1]    400 pas gelés puis 600 pas conjoints
  [socle]──pont──[r2]    rejeu 20 % + distillation du 1-par-1 + lr liaison 10x
  [socle]──pont──[réseau] ...

Palier 4 par 4 : une liaison par paire interne + une liaison de groupe
  ([A]──[B])──[liaison groupe]──([C]──[D])

Paliers 8, 16, 32 : on double, même règle

Conjoint final : tout dégelé, supervisé par le palier précédent
```

## Règles de liaison
- La liaison vit dans l'état caché, jamais dans les logits de sortie.
- Portes à zéro au départ (delta logits initial = 0,0 vérifié).
- Une liaison = un pont MLP dense (384 unités cachées retenues en v6), sans clé ni mémoire.
- Le socle n'est jamais modifié en dehors des phases conjointes ; pendant les pas « gelés », seules les liaisons reçoivent du gradient.

## Qui utilise les paquets
```
Direct (RAM) : socle, r1, r2 (lot <= 1024), r4, r5, liquid, JEPA, pont, mémoire <= 4096 contextes
Paquets (disque) : réseau 350 à partir de 2x (2x = 5,64 Go > 5,50 Go de budget),
                   routeur > 2,45 M neurones (direct plafonné à 2 097 152)
Borne disque : réseau 16x (36,15 Go) refusé ; 8x (18,07 Go de poids) passe par paquets
```

## Flux d'un palier
```
poids du palier precedent
  -> [parties gelées] -> entraînement de la liaison (400 pas, lr liaison 3e-3)
  -> dégel de tout      -> conjoint (600 pas, lr parties 1,5e-3, lr liaison 3e-3)
  -> évaluation : val_full / test40 / test élargi (24 827 tokens) / test externe (40 620 tokens) / sélection / pic RSS / temps
  -> si delta >= 2 erreurs-types appariées : palier validé, poids conservés
  -> sinon : retenter avec rejeu plus fort ou lr différentielle plus marquée
```
