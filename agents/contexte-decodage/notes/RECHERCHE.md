# Notes de recherche — traiter le contexte ou le décodage d'un petit LM

Contexte du modèle : P.U.L.S.E. BPE 1024, d_model 48, seq 128, 605 538 paramètres,
CPU 4 cœurs (8 logiques sur le PC), 7,75 Go de RAM (garde 5,80 Gio), décodage actuel
1 jeton par passe complète (mémoire récurrente DeltaNet + n-grammes + CTM + adaptateur).

## 1. Décodage spéculatif / multi-jetons

| méthode | idée | source | applicabilité ici |
|---|---|---|---|
| Speculative decoding (draft model séparé) | un petit modèle propose k jetons, le grand vérifie en une passe | Leviathan et al. 2023 ; Chen et al. 2023 | un 2e modèle draft coûte cher en RAM/paramètres ; sur petits modèles le surcoût de draft peut annuler le gain (étude EACL 2026 : 0,83× Qwen2.5-1.5B, 0,67× SmolLM2-1.7B) |
| Medusa | k têtes indépendantes sur l'état caché final, arbre de candidats, vérification parallèle | Cai et al., ICML 2024, arXiv 2401.10774 ; github.com/FasterDecoding/Medusa | têtes très peu coûteuses (FFN résiduelle + tête liée) ; mais les têtes sont indépendantes (mean-field), acceptation moindre sur k>1 |
| EAGLE / EAGLE-2 / EAGLE-3 | brouillon autorégressif dans l'espace des caractéristiques : état caché + embedding du jeton suivant, une couche Transformer avec son propre KV | Li et al., ICML 2024, arXiv 2401.15077 ; SafeAILab/EAGLE | forte acceptation, sans second modèle ; EAGLE-2 arbre dynamique, EAGLE-3 prédiction directe de jetons |
| MTP DeepSeek-V3 | modules séquentiels qui prédisent D jetons futurs ; partagent embedding et tête de sortie ; poids λ≈0,3 puis 0,1 ; améliore aussi le modèle principal | DeepSeek-AI, arXiv 2412.19437 §4.2 ; github.com/deepseek-ai/DeepSeek-V3 | directement adaptable : tête partagée légère, entraînée avec CE_LM + λ·CE_MTP, réutilisée comme brouillon pour le décodage spéculatif |
| Spéculatif + MTP sur CPU / petits modèles | sur petits modèles, la vitesse dépend de C_draft/C_vérif et de la longueur moyenne acceptée | survey LLM-academy 2026 ; EACL 2026 « Empirical Study of Speculative Decoding for Small Language Models » ; SGLang docs | ici le socle est séquentiel en longueur (boucle DeltaNet) : une passe de vérification sur L+k coûte ~1 passe de L, donc k jetons par passe ≈ ×(1+acceptés) ; le coût de la tête MTP (3 pas de MLP 96) est négligeable devant le socle |

## 2. Contexte / cache KV / compression

| méthode | principe | source | applicabilité ici |
|---|---|---|---|
| KV cache / PagedAttention | ne recalculer que le jeton nouveau en gardant K,V | vLLM (Kwon et al. 2023) | le socle n'a **pas d'attention** : pas de cache KV ; sa mémoire est un état DeltaNet fixe 48×48. Un cache d'état récurrent serait une optimisation d'inférence (mêmes logits), pas une architecture |
| Attention sink / StreamingLLM | garder quelques jetons initiaux + fenêtre glissante | Xiao et al., ICLR 2024 | pensé pour l'attention à fenêtre finie ; ici la mémoire récurrente n'a pas de mécanisme de sink ; seq 128 est déjà la fenêtre d'entraînement |
| Compression KV (H2O, SnapKV, RocketKV, SpeCache) | éviction/sélection des paires K,V importantes, jusqu'à 10–400× | Zhang et al. 2023 ; Li et al. 2024 ; Behnam et al. ICML 2025 ; Jiang et al. 2025 | sans KV cache ni longue fenêtre (>128), la compression n'a pas de prise : la mémoire est déjà de taille constante |
| Compression de contexte (Gist tokens, AutoCompressors, LLMlingua, Activation Beacon) | résumer le contexte en jetons latents / supprimer des jetons | Mu et al. 2023 ; Chevalier et al. 2023 ; Jiang et al. 2023 ; Zhang et al. 2024 | utile pour des contextes >>128 ; ici la séquence fait 128 jetons et la sortie est mesurée sur ces fenêtres, une compression perdrait de l'information |
| Infini-attention / mémoire compressive | segmenter le contexte et écraser l'ancien dans une mémoire associative | Munkhdalai et al. 2024 | le socle a déjà une mémoire associative récurrente de taille constante ; l'ajout d'une attention serait un module de plus |
| Attention longue fenêtre / positionnement (RoPE, ALiBi, YaRN) | généraliser au-delà de la longueur d'entraînement | Su et al. 2021 ; Press et al. 2021 ; Peng et al. 2023 | le socle n'a pas d'encodage positionnel ni d'attention ; seq fixe 128 |

## 3. Décision

Piste retenue : **MTP récurrente partagée (style DeepSeek-V3/EAGLE) + décodage
spéculatif auto-vérifié**. C'est la seule piste de la liste qui (a) change réellement
la façon dont les jetons sont décodés (plusieurs jetons par passe de vérification),
(b) est mesurable en bpc *et* en jetons/s, (c) reste très légère (14 448 p, +2,39 %)
et (d) garde la distribution du socle exacte (vérification gloutonne identique).
Les pistes de compression/contexte sont écartées pour ce socle : pas d'attention, pas de
KV cache, séquence 128 déjà couverte, donc rien à compresser ni à étendre sans empiler
un mécanisme.

## Sources (URL)

- Medusa : https://arxiv.org/html/2401.10774 ; https://proceedings.mlr.press/v235/cai24b
- EAGLE : https://github.com/SafeAILab/EAGLE ; https://arxiv.org/abs/2401.15077
  (EAGLE-3 NeurIPS 2025, EAGLE-2 EMNLP 2024)
- DeepSeek-V3 MTP : https://github.com/deepseek-ai/DeepSeek-V3 ;
  https://rocm.docs.amd.com/projects/ai-developer-hub/en/latest/notebooks/inference/mtp.html
- Étude petits modèles : https://aclanthology.org/2026.eacl-long.255.pdf
- Comparatif EAGLE-3/MTP : https://llm-academy.dev/optimization/speculative-decoding-variants/
- Speculative decoding : https://proceedings.mlsys.org/paper_files/paper/2026/file/554e056fe2b6d9fd27ffcd3367ae1267-Paper-Conference.pdf
- StreamingLLM : https://proceedings.iclr.cc/paper_files/paper/2024/file/5e5fd18f863cbe6d8ae392a93fd271c9-Paper-Conference.pdf
- RocketKV : https://github.com/NVlabs/RocketKV ; SpeCache : https://proceedings.mlr.press/v267/jie25a.html
- KV compression benchmark : https://arxiv.org/html/2407.01527
- Survey contexte/compression : https://arxiv.org/html/2503.13299 ;
  https://arxiv.org/html/2610.21165v1
- Survey KV cache : https://aclanthology.org/2026.findings-acl.1916.pdf
- On-device LLM survey : https://link.springer.com/article/10.1007/s10462-026-11538-1
