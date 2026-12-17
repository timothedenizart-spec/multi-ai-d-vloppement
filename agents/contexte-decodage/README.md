# contexte-decodage — MTP récurrent + décodage spéculatif auto-vérifié

Branche `freebuff/contexte-decodage`, depuis `freebuff/assemblage-v6` (`6259629`).
Piste : traiter le **décodage** du socle P.U.L.S.E. (605 538 p, seq 128, CPU) avec une
tête multi-jetons légère (14 448 p) qui propose des brouillons, vérifiés par le socle.
La distribution décodée reste exactement celle du socle (égalité gloutonne vérifiée).

## Protocole

- Socles : `base_s0..2.pt` (2 800 pas, copiés de `assemblage-v7/work/base`, même
  `e10_tok.pt`). Ordre B identique à v6/v7 : 600 pas conjoints (batchs 3601..4200,
  lr socle 1,5e-3) puis 800 pas tête/MLP seule (batchs 2801..3600, socle gelé,
  lr tête 3e-3).
- Quatre bras × 3 graines :
  - `ctrl` = socle seul 600 pas (605 538 p) ;
  - `ref` = référence v6 retenue, MLP dense 48→384→48 seul, sans clé ni mémoire
    (642 978 p) ;
  - `mtp` = socle + tête MTP récurrente partagée (depth 3, hidden 96, 14 448 p),
    `CE_LM + 0,3·CE_MTP` puis `CE_MTP` seul (619 986 p) ;
  - `mtp_detach` = même tête, perte MTP stop-gradient vers tout le socle (ablation :
    le socle reçoit exactement le gradient CE_LM du contrôle).
- Bancs : `val_full`, `val_sub256`, `test40`, test élargi v3 (275 phrases / 24 827
  tokens), test externe v6 (462 phrases / 40 620 tokens, sha256
  `1ee1481996335e327ba8a84088218603fc75c02f763a1427f05c20d96c6fe4c8`), exactitude
  top-1 des jetons, bpc.
- Décodage : 8 prompts fixes (32 jetons) × 48 jetons générés = 384 jetons par bras et
  par graine, batch 1, 1 thread. Glouton (1 jeton/passe) contre spéculatif MTP :
  `spec` en deux passes par tour (4 brouillons dont 1 par le socle, vérification en
  une passe) et `spec_rollforward` en une passe par tour (brouillons autorégressifs
  depuis l'état caché de la vérification, style EAGLE). Mesure du temps mural et du
  temps CPU (process_time), contrôle d'égalité exacte jeton à jeton, acceptation par
  brouillon, jetons/tour, pic RSS.
- Garde mémoire 5,80 Gio par processus, 3 processus max, 1 thread chacun,
  checkpoints reprenables dans `work/ckpt/` tous les 100 pas.

## Fichiers

- `notes/CHOIX.md` : piste en 5 lignes + pré-chiffrage mesuré.
- `notes/RECHERCHE.md` : recherche web (Medusa, EAGLE, MTP DeepSeek-V3, cache KV,
  compression de contexte, StreamingLLM…) et applicabilité au socle.
- `src/ctx_model.py` : `PulseRef` (référence), `MTPHead`, `PulseMTP`,
  `_DetachedBaseView`, `mtp_loss_detached`.
- `src/train_ctx.py` : entraînement ordre B reprenable + orchestration (4 bras).
- `src/eval_ctx.py` : bpc + top-1 sur les 4 bancs.
- `src/decode_bench.py` : banc glouton vs spéculatif (2 variantes, mural + CPU).
- `src/aggregate_ctx.py` : agrégat apparié (SE, graines gagnantes, t, p).
- `mesures/` : JSON committés (`arm_*`, `decode_s*`, `resume_ctx.json`).
- `RAPPORT.md` : rapport final (verdict : partiel).

## Repro

Prérequis non commités dans `work/` : `e10_tok.pt`, `task_labels.npy`,
`test_ext_v6.csv`, `base/base_s0..2.pt` (copiés de `assemblage-v7/work`), et
`assets/*.csv` de phrases (repris de v3/v6, ignorés par git).

```bash
export PYTHONUTF8=1
python src/train_ctx.py --arms mtp,mtp_detach,ref,ctrl --seeds 0,1,2 --max-procs 3 --skip-existing
python src/decode_bench.py --seeds 0,1,2 --arms ctrl,ref,mtp,mtp_detach --skip-existing
python src/aggregate_ctx.py
```

`launch.sh` enchaîne ces trois étapes.
