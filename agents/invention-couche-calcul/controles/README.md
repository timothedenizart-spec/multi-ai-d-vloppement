# Contrôles appariés (copiés pour provenance, non réentraînés)

Protocole commun : socle P.U.L.S.E. `base_s{seed}.pt` (2800 pas) gelé, 400 pas pont seul,
lots 2801..3200, batch 8, séquence 128, lr pont 3e-3, AdamW wd 0,01, clip 1,0, 1 thread CPU.
Évaluation : `clean_large` (116 phrases, 4 207 jetons), `clean_ext` (232 phrases, 10 818 jetons),
`val_sub256` (256 fenêtres).

| fichier | origine | remarque |
|---|---|---|
| `arm_base384_s{0..5}.json` | branche `freebuff/sprint-ponts`, commit `0de584f` (`agents/sprint-ponts/mesures/`) | contrôle apparié principal : `DenseBridgeMLP` 48→384→48, 37 440 p, 36 864 MACs/jeton, 6 graines |
| `proto_dense964_s{0..5}.json` | branche `freebuff/veille-couches-raisonnement`, commit `affb161` (`agents/veille-couches-raisonnement/mesures/`) | contrôle de capacité : `DenseBridgeMLP` 48→964→48, 93 700 p, 92 544 MACs/jeton, 6 graines |
| `proto_moe_s{0..5}.json` | branche `freebuff/veille-couches-raisonnement`, commit `affb161` | référence MoE fin top-1 sur le pont, 93 700 p, 37 104 MACs/jeton, 6 graines (déjà écartée comme piste, sert de point de comparaison) |

Les SHA-256 des bancs propres sont vérifiés par `src/common.py` :
- `test_large_v3_clean.csv` : `db24705829b619412f713804117ae9138e104362aa92f1c323857bf25cd432dd`
- `test_ext_v6_clean.csv` : `c56cb312385b208fed10873f75f9ff4b1c33c1d85ca733526ddf6a530248bf26`

Les checkpoints de base et le corpus tokenisé ne sont pas versionnés (poids) ; ils sont lus
dans `sprint-ponts/agents/sprint-ponts/work/` sur la machine locale via `--work-root` ou
`PULSE_WORK_ROOT`.
