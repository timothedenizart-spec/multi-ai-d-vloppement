# sg-jepa-conception

Conception et recherche (aucun entraînement lourd) pour ajouter au socle P.U.L.S.E. une couche
inspirée de Semigroup-JEPA (arXiv:2609.10464) adaptée aux **mots** : latents 256-D encodés
depuis les états cachés du socle, actions = transformations logiques sur les mots, gravité =
condition variable (relation, famille, registre, schéma), prédicteur temporel (GRU / SSM /
Transformer) sur fenêtre de latents, rollout récursif K pas avec perte remisée γ, SIGReg et
cohérence de semigroup (composition, inverse, non-commutativité), pont à porte initialisée à 0.

- `PLAN.md` : recherche citée et vérifiée, conception, banc, chiffrage, protocole, 3 agents.
- `schemas/architecture.md` : schéma de la couche.
- `assets/banc_logique_mots.csv` : banc « logique des mots » (524 lignes, 8 778 jetons BPE,
  sha256 `61e0f5e7…`), construit par `src/build_bench.py`.
- `mesures/banc_logique_stats.json` : compteurs, sha256, zéro 8-gramme avec train/val_sub256.
- `chiffrage.csv`, `mesures/chiffrage.json` : paramètres (534 720 p pour la couche GRU) et
  temps mesurés/estimés, produits par `src/chiffrage.py`.
- `vendor/socle_e1/pulse/` : regex/tokeniseur minimal (copie) pour reconstruire le banc.

Repro (depuis ce dossier, données corpus sur le PC dans `fresh/agents/assemblage-v6/work/`) :

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 python src/build_bench.py
PYTHONDONTWRITEBYTECODE=1 python src/chiffrage.py
```

Prochains agents : `sg-jepa-exec-code`, `sg-jepa-exec-runs`, `sg-jepa-verif` (contrats §6 du PLAN).
