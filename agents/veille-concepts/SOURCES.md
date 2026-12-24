# SOURCES — références de la veille (vérifiées par recherche web le 24/12/2026)

Chaque entrée : titre exact, auteurs/année, lien, ce qu'elle appuie dans ce
dossier, et statut de preuve. Les liens arXiv non répliqués indépendamment
sont signalés. Aucune de ces sources ne mesure exactement le modèle P.U.L.S.E.
(0,6 M, d_model 48, contexte 128, CPU seul).

## 1. Portes sur les valeurs V et attention gatée

1. **GatedV: Self-Gated Values for Transformer Language Models** — Li-Ming Yu,
   Hongyu Zhou, 2026. https://arxiv.org/abs/2611.02145 — code
   https://github.com/yuliming1996/GatedV
   *Appuie C1* : `Ṽ = SiLU(V)` avant agrégation, 0 paramètre ; 2,33 M params
   PPL 59,1→57,9 (−2,0 %, 5/5 graines) ; 26,16 M −2,4 % (3/3). **Préprint très
   récent (nov. 2026), non répliqué.**

2. **Gated Attention for Large Language Models: Non-linearity, Sparsity, and
   Attention-Sink-Free** — Zihan Qiu et al. (Qwen/Alibaba), NeurIPS 2025
   (oral). https://arxiv.org/abs/2505.06708 — code
   https://github.com/qiuzh20/gated_attention
   *Appuie C1b/C1c et C10* : 30 variantes ; G2 `V' = V ⊙ σ(XW_V^g)` (PPL
   6,026→5,820) et G1 sur la sortie SDPA `Y' = Y ⊙ σ(XW_θ)` (5,761) sur MoE
   15B-A2B ; G1 headwise scalaire +1,6 M p, 5,792 ; sink d'attention 46,7 %→4,8 %.
   Suppose une attention softmax, absente du socle PULSE.

3. **Value-State Gated Attention for Mitigating Extreme-Token Phenomena in
   Transformers** — Bu, Zhong, Chen, Li (Ant Group/PKU), 2025.
   https://arxiv.org/abs/2510.09017
   *Appuie C1b* : `g_j = σ(V_j W_g)` avec `W_g ∈ R^{d×1}` par tête, puis
   `v_j ← g_j v_j` avant somme pondérée ; coût `d_h` params/tête (≈24 p/tête
   ici, 2 têtes → 48 p) ; atténue les activations massives (1053→125).

4. **Theory, Analysis, and Best Practices for Sigmoid Self-Attention** — Jason
   Ramapuram et al. (Apple), ICLR 2025. https://arxiv.org/abs/2409.04431
   *Contexte C1c* : remplace softmax par sigmoïde sur les poids d'attention
   (variante différente, non retenue ici, citée pour mémoire).

## 2. Moyenne de poids (LAWA, SWA, EMA, model soups)

5. **Stop Wasting My Time! Saving Days of ImageNet and BERT Training with
   Latest Weight Averaging** — Jean Kaddour, 2022 (NeurIPS HITY workshop).
   https://arxiv.org/abs/2209.14981 — code
   https://github.com/jeankaddour/lawa
   *Appuie C2* : LAWA = moyenne des `k` derniers checkpoints espacés d'une
   époque, `k=6` par défaut, dégradation vers `k>16` ; ~68 GPU-h économisées
   ResNet-50/ImageNet, ~30 GPU-h RoBERTa/WikiText-103.

6. **Early Weight Averaging meets High Learning Rates for LLM Pre-training** —
   Sunny Sanyal, Atula Neerkaje, Jean Kaddour, Abhishek Kumar, Sujay Sanghavi,
   2023 ; COLM 2024. https://arxiv.org/abs/2306.03241
   *Appuie C2* : GPT2-small 125 M val loss 2,963 → EMA 2,949 → SWA 2,952 →
   LAWA 2,917 ; GPT2-medium 2,855→2,819 ; GPT2-large 2,977→2,908 ; fenêtre
   glissante espacée de ν, démarrée à 10–15 % du run, lr élevé.

7. **When, Where and Why to Average Weights?** — Niccolò Ajroldi, Antonio
   Orvieto, Jonas Geiping, ICML 2025, PMLR 267:925-941.
   https://arxiv.org/abs/2502.06761 — https://proceedings.mlr.press/v267/ajroldi25a.html
   *Appuie C2* : benchmark AlgoPerf ; ~30 % de temps en moins pour une perte
   cible ; une EMA bien réglée égale LAWA ; averaging + annealing du lr = optimum.

8. **Averaging Weights Leads to Wider Optima and Better Generalization (SWA)** —
   Pavel Izmailov et al., UAI 2018. https://arxiv.org/abs/1803.05407
   *Appuie C2* : `w_SWA ← (w_SWA·n + w)/(n+1)` ; ImageNet ResNet-50 76,15→76,97
   avec 10 époques SWA ; recette lr cyclique ou constant.

9. **Model soups: averaging weights of multiple fine-tuned models improves
   accuracy without increasing inference time** — Mitchell Wortsman et al.,
   ICML 2022, PMLR 162. https://arxiv.org/abs/2203.05482
   *Appuie C2, risque* : uniform soup s'effondre sur BERT-large/T5-small
   (CoLA 63,1→1,90 ; 42,2→10,4) ; ne pas moyenner des modèles indépendants.

10. **Exponential Moving Average of Weights in Deep Learning: Dynamics and
    Benefits** — 2024. https://arxiv.org/abs/2411.18704
    *Contexte C2* : EMA `θ_EMA ← βθ_EMA + (1−β)θ_t` ; CIFAR-100 ResNet-18
    77,63→78,55 ; utile comme comparaison directe d'`ema099` (déjà mesuré ici).

11. **Practical Guidelines for Model Merging in LLM Pre-Training** — ACL 2026
    Industry. https://aclanthology.org/2026.acl-industry.105.pdf
    *Risque C2* : les gains de moyenne s'effondrent pendant la décroissance du
    lr (checkpoints trop proches).

## 3. Portes résiduelles et delta

12. **ReZero is All You Need: Fast Convergence at Large Depth** — Thomas
    Bachlechner et al., UAI 2021. https://arxiv.org/abs/2003.04887
    *Appuie C4 / C3* : `x_{i+1} = x_i + α_i F(x_i)`, α scalaire init 0 ;
    convergence 56 % plus rapide (Transformer 12 couches, enwiki8).

13. **Highway Networks** — Srivastava, Greff, Schmidhuber, 2015.
    https://arxiv.org/abs/1507.06228
    *Contexte C3* : porte input-dependent `y = H(x)T(x) + xC(x)`, coût
    `2·d²` par couche (à d=48 : 4 608 p), plus chère que ReZero.

14. **Gated Residual Network / Residual Gates** — Savarese et al., 2019.
    https://home.ttic.edu/~savarese/savarese_files/Residual_Gates.pdf
    *Contexte C3* : `u = g(k) f(x) + x`, 1 scalaire par bloc, tendance à la
    porte morte si non bornée.

15. **Gated Delta Networks: Improving Mamba2 with Delta Rule** — Songlin Yang
    et al., ICLR 2025. https://arxiv.org/abs/2412.06464
    *Contexte C3 / socle* : `S_t = S_{t-1}(α_t(I−β_t k_t k_t^T)) + β_t v_t k_t^T` ;
    déjà présent dans le socle (DeltaNet).

16. **Review Residuals: Update-Conditioned Residual Gating for Transformers** —
    2026. https://arxiv.org/abs/2606.31859
    *Risque C3* : aucun avantage de porte résiduelle riche à 60 M (plain
    légèrement meilleur 1,6805 vs 1,6891 nats), gain seulement à ≥590 M.
    **Préprint récent.**

17. **GateSkip** — ICLR 2026.
    https://proceedings.iclr.cc/paper_files/paper/2026/file/7e3491e922bfd199ea34ecafeb7380f0-Paper-Conference.pdf
    *Contexte C3/C4* : gate sigmoïde linéaire sur branches Attn/MLP, jusqu'à
    15 % de calcul économisé ; peu adapté au CPU sans batching hétérogène.

## 4. Régularisation gratuite et apprentissage

18. **Rethinking the Inception Architecture for Computer Vision (label
    smoothing)** — Szegedy et al., 2016. https://arxiv.org/abs/1512.00567
    *Déjà mesuré ici* : `ls005` retenu (10/10 graines, −0,25 % / −0,22 %).

19. **When does label smoothing help?** — Müller, Kornblith, Hinton, NeurIPS
    2019. https://proceedings.neurips.cc/paper/2019/file/f1748d6b0fd9d439f71450117eba2725-Paper.pdf
    *Contexte C5/C7* : LS améliore calibration mais dégrade la distillation ;
    pour petits modèles, LS moins bon que temperature scaling in-domain
    (Findings EMNLP 2021, https://aclanthology.org/2021.findings-emnlp.180.pdf).

20. **Calibrated Language Models and How to Find Them with Label Smoothing** —
    Huang et al., ICML 2025. https://proceedings.mlr.press/v267/huang25w.html
    *Contexte C5* : l'efficacité de LS diminue quand le vocabulaire grandit et
    `d_model` diminue (d=48 ici, mais vocabulaire 1024 seulement).

21. **PaLM: Scaling Language Modeling with Pathways** — Chowdhery et al., 2022.
    https://arxiv.org/abs/2204.02311
    *Appuie C5 (z-loss)* : `L_z = λ log²(Z)`, λ=1e-4.

22. **Gemma 2: Improving the Llm 27b at the cost of matching the cost of 27b** —
    Gemma Team, 2024. https://arxiv.org/abs/2408.00118
    *Appuie C5 (softcap)* : `logits ← 30·tanh(logits/30)`.

23. **Past Decode Regularization for Language Modeling** — ACL 2019.
    https://aclanthology.org/P19-1142.pdf
    *Appuie C6* : prédire le token précédent comme régularisation ; −1,8 PPL
    PTB, −2,3 PPL WikiText-2 sur AWD-LSTM ; coût négligeable.

24. **Using the Output Embedding to Improve Language Models** — Ofir Press,
    Lior Wolf, 2017. https://arxiv.org/abs/1608.05859
    *Appuie C7* : partage entrée/sortie pour petits LM.

25. **Tying Word Vectors and Word Classifiers: A Loss Framework for Language
    Modeling** — Hakan Inan, Khashayar Khosravi, Richard Socher, 2017.
    https://arxiv.org/abs/1611.01462
    *Appuie C7* : partage des poids entrée/sortie.

## 5. Optimiseurs et stabilité

26. **Muon: An optimizer for hidden layers in neural networks** — Keller Jordan,
    2024. https://kellerjordan.github.io/posts/muon/ — suivi
    https://arxiv.org/abs/2509.24406 (*Muon: Training and Trade-offs...*, 30–200 M :
    48–52 % des FLOPs d'AdamW).
    *Appuie C8* : orthogonalisation Newton–Schulz ; surcoût CPU important à
    petite échelle (OptML 2026, https://www.opt-ml.org/papers/2026/paper57.pdf :
    56–70 % du temps d'entraînement en modalité langage).

27. **Grokfast: Accelerated Grokking by Amplifying Slow Gradients** — Lee et
    al., 2024. https://arxiv.org/abs/2405.20233
    *Contexte C10* : accélère le grokking (×22–50) ; sans objet ici.

28. **The Road Less Scheduled (Schedule-Free)** — Defazio et al., NeurIPS 2024.
    https://arxiv.org/abs/2405.15682
    *Contexte C10* : sans schedule de lr ; comparé dans
    https://arxiv.org/abs/2509.01440 (AdamW compétitif aux budgets courts).

## 6. Sources internes du dépôt (mesurées ici)

- `freebuff/confirmation-v7` (a621754), `agents/confirmation-v7/RAPPORT.md` :
  protocole v7, `ls005` retenu, `relu2`/`swiglu256`/`all3`.
- `freebuff/assemblage-v7` (8b81dc4), `agents/assemblage-v7/RAPPORT.md` :
  pont dense 384, 642 978 p, 634 819,5 MACs/jeton, gel prolongé 4000.
- `freebuff/invention-couche-calcul` (00272cb),
  `agents/invention-couche-calcul/RAPPORT.md` : NAB (−0,0069 bpc `wiki_large`,
  p=0,035 ; −0,0058 `wiki_ext`, p=0,10 ; ×2 pont), SURSAUT, VITAL.
- `freebuff/invention-architecture` (1bc24d4),
  `agents/invention-architecture/RAPPORT.md` : BOURGEON neutre, ANTI favorable
  non significatif, CONSOLIDE négligeable.
- `freebuff/couche-experimentale` (d3a46a1),
  `agents/couche-experimentale/RAPPORT.md` et `src/couche.py` : contrat
  `x → delta`, porte à zéro, NAB branché, tests 8/8, protocole 400 pas.
- `freebuff/ajustements-apprentissage`, `RAPPORT.md` et `pistes/ema099`,
  `pistes/cosine`, `pistes/ls005` : `ema099` écarté (+0,0042 / +0,0031),
  `cosine` écarté, `ls005` retenu.
- `freebuff/ajustements-noyau`, `RAPPORT.md` et `pistes/tie`, `pistes/rmsnorm`,
  `pistes/softcap`, `pistes/scalargate` : `tie` et `nobias` écartés,
  `rmsnorm` neutre, `softcap`/`scalargate` non mesurés.
- `freebuff/ajustements-structure`, `pistes/deep2_150`, `pistes/swiglu256` :
  profondeur 150 écartée, SwiGLU 256 retenu puis partiel en confirmation.
- `freebuff/veille-couches-plasticite`, commit `fbdf110` : adaptateur dense
  étroit 48→134→48 écarté (+0,2547 bpc), MoE6 écarté.
- `freebuff/veille-couches-raisonnement`, `RAPPORT.md` : attention causale
  ajoutée nulle, SDM/PKM jouet nul, distillation nulle ; coûts du socle
  (adapter 469 722 p, 77,7 % des MACs).
- `freebuff/axone-boucle`, `agents/axone-boucle/RAPPORT.md` : ancre fixe
  alpha=0,1.
- `freebuff/systeme-deux-phases`, `freebuff/accelerateur-integre` : run lourd
  et accélérateur bit-exact (non touchés ici).
- `gatedv-wt` (non commité au 24/12) : GatedV en cours de test ailleurs ;
  aucun chiffre cité.
