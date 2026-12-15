# experiments/

Un script par expérience, un CSV par run dans `results/`. Seeds fixes, CPU seulement, moins de 10 minutes par script.

| script | expérience | cible (`docs/PLAN.md`) |
|---|---|---|
| `e1_generation.py` | E1 — la génération libre suit l'entraînement | génération libre ≥ 0,90, écart ≤ 0,05 |
| `e2_continual.py` | E2 — oubli catastrophique sur 6 tâches enchaînées | rétention ≥ 0,90, +0,30 contre la baseline |
| `e3_flops.py` | E3 — FLOPs par octet, patchs BLT vs octets | réduction ≥ 20 %, ratio ≤ 1,0 |
| `e5_self_improve.py` | E4 — auto-amélioration bornée (18,6 % → 35,5 %) | ±3 points, écart de logits après `grow()` < 1e-6 |
| `e3_flops.py --ablate` | E5 — ablation synchronisation CTM / profondeur | `n_ticks=8` > `n_ticks=1` de +0,05 |
| `run_all.py` | harnais | `results/summary.csv` complet, code 0 |

Aucun script n'est encore écrit : ils correspondent aux tâches T1-08, T1-09 et T1-10 de la campagne `.orch`.
