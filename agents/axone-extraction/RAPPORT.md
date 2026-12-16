# AXONE — extraction et mesure

Source : archive `adaptive-expert-ai-architecture.zip` (33 fichiers, 5 809 lignes),
issue #1 de `timothedenizart-spec/multi-ai-d-vloppement`, IA « Muse Spark 1.3 Max »
fournie par Timothée Denizart. Code source rangé sans modification dans
`agents/axone-source/`. Mesures et code de mesure dans `agents/axone-extraction/`.

Tous les chiffres ci-dessous sortent des scripts exécutés et des fichiers
`agents/axone-extraction/mesures/*.json`. Aucun chiffre n'est recopié du README
ou des commentaires d'AXONE.

## 0. Ce qui a réellement tourné

- `model.ts` et `corpus.ts` ont été importés et exécutés directement (tsx installé
  hors livrable dans `/tmp/axone_tools`).
- `engine.ts` dépend de PostgreSQL (`src/db`). Aucun PostgreSQL ni Docker n'est
  disponible sur la machine : la couche base de données, les routes Next.js et
  l'interface n'ont **pas** été lancées, et `next build` / `tsc` n'ont pas été
  lancés (dépendances Next non installées). Les fonctions d'`engine.ts` qui ne
  touchent pas à la base (leçons, seed, `lightScore`, `fullCandidate`, routage,
  finalisation, boucle de génération) ont été recopiées fidèlement dans
  `axone-harness.ts`. L'équivalence est vérifiée pour `trainWeights` :
  `trainConfigurable` avec les options par défaut redonne exactement les mêmes
  poids, la même perte et le même nombre de mises à jour (`seed.json`,
  `verification.trainConfigurableMatchesOriginal: true`).
- Un modèle complet a été entraîné (72 experts + réseau principal, `run-seed.ts`),
  des inférences réelles ont été produites, puis les ablations et baselines ont
  tourné (`run-plain.ts`, `run-ablations.ts`, `run-baselines.ts`,
  `run-encoder.ts`, `run-mechanics.ts`).
- Machine mesurée : Node 24.19.0, Windows x64, CPU i7-4790K ; Node rapporte
  8 CPU logiques et 16 327 Mo de RAM (la consigne en annonçait 4 et 7,75 Go ;
  les mesures CPU sont donc à lire avec cette réserve). Aucun GPU.

## 1. Ce que l'IA fait vraiment

AXONE est un petit modèle de langage statistique à base de traits hachés et de
prédiction du jeton suivant. Il n'y a ni Transformer, ni embeddings appris, ni
raisonnement.

- **Corpus** (`seed.json`) : 72 experts répartis en 5 familles
  (T=24, R=16, C=12, M=10, V=10), 305 leçons, 24 932 jetons, 24 539 caractères,
  1 723 mots de vocabulaire, 22 347 positions entraînables, 11 049 contextes
  (expert + 4-grammes) uniques.
- **Encodeur** : chaque chaîne (mot ou bigramme) est hachée puis transformée par
  `mulberry32` en un vecteur 256-D aléatoire déterministe, normalisé ; un texte
  est la somme pondérée de ces vecteurs. Ce n'est pas un encodage appris : deux
  mots différents sont quasi orthogonaux, même s'ils sont synonymes.
- **Micro-neurones épars** : chaque trait du contexte (1-gramme à 4-gramme,
  jetons -2/-3, sac de mots, mots-clés du signal × dernier jeton, expert ×
  dernier jeton, suffixe/préfixe) est haché vers une adresse modulo 1 000 000
  (expert) ou 4 000 000 (principal). Seuls les micro-neurones touchés existent :
  `[gain, biais, {idJeton: poids}]`. La prédiction est
  `somme(tanh(gain*x + biais) * poids[jeton])` sur les seuls neurones actifs.
- **Routage** : score `0.62 * cosinus(signal, centroïde) + 0.38 * mots-clés
  reconnus`, familles puis voisinage de 3 à 50 experts, softmax de température
  0,07 ; si le meilleur score < 0,1 → généraliste T-0001 avec poids 0,55 ;
  sinon un expert (ou jusqu'à 3 si probabilité < 0,55, poids = probabilité²
  normalisée).
- **Génération** : logits combinés `0.50 * principal + 1.08 * somme(expert_i *
  poids_i)`, puis ajouts non appris (fréquence × 0,03, pénalités de répétition
  et de trigramme, bonus `<fin>`), softmax température 0,6, noyau 90 %,
  échantillonnage. `generateToken` renvoie aussi la trace des micro-neurones.
- **Entraînement** : softmax échantillonnée (1 cible + 12 négatifs durs + 4
  aléatoires), descente de gradient sur les synapses existantes et la cible,
  rétropropagation à travers tanh vers gain et biais (facteur 0,12), élagage
  des poids < 0,006. Seed : 4 époques par expert (lr 0,35), 2 époques pour le
  principal (lr 0,28), mélange Fisher-Yates. Durée mesurée du seed complet :
  **24,4 s** (experts 12,8 s, principal 10,8 s) pour 134 082 pas de mise à jour
  (~5 500 pas/s).
- **Par exemple** (`inference-routing.json`) : « Explique la photosynthèse. »
  route vers T-0009 Biologie (0,65) + R-0005 Causalité (0,35), produit 57 jetons
  en 71,5 ms (1,26 ms/jeton) avec ~15,5 + 19 micro-neurones actifs par jeton et
  386 candidats de vocabulaire considérés, et sort mot pour mot le texte de
  Biologie du corpus (perplexité 1,05). « Quel temps fera-t-il demain à
  Marseille ? » (hors corpus) route vers M-0005 Chronologie (score 0,2509,
  **pas** de repli généraliste) et récite un texte mémorisé sur l'historique
  des versions.

## 2. Ce qui est vrai : nombres et ablations

| Élément annoncé | Mesure | Verdict |
|---|---|---|
| Embeddings 256-D par hachage, non appris | Cosinus de 200 paires de mots aléatoires : moyenne 0, écart-type 0,058, max abs 0,158 ; 6 paires liées (chat/chien, voiture/auto, maison/logement, bonjour/salut, planète/étoile, cuisine/recette) : cosinus entre -0,058 et +0,072. Même mot : 1. | Vrai, et purement lexical |
| Routage par cosinus + mots-clés | Questions du corpus (305, dont 305 distinctes) : famille 95,41 %, top-1 expert 95,08 % (72 experts différents choisis), anchor 94,1 %, repli 1,97 %, incertitude 3,61 %. 8 paraphrases avec synonymes : top-1 **1/8 = 12,5 %** ; les 7 requêtes sans aucun mot-clé reconnu font **0/7**, et 6/8 ne déclenchent pas le repli. Cosinus seul (score de base) 93,77 %, mots-clés seuls 79,02 %. | Vrai sur requêtes à mots-clés ; échoue en paraphrase |
| Voisinage 3 à 50 candidats | Limite 3, 10 ou 50 : top-1 identique **95,08 %** ; l'expert attendu est dans le voisinage 98,03 % (3), 98,69 % (10), 100 % (50). Le voisinage de 50 coûte ~50 × 0,011 ms = 0,54 ms par inférence. | Sans effet mesurable sur le choix final |
| Généraliste à 0,55 | Remplacer l'expert choisi par T-0001 à 0,55 sur tout le corpus : CE 4,218 nats (6,09 bpt), exactitude 96,96 %, contre CE 0,3395 (99,81 %) avec l'expert propre. | Le repli est très dégradé ; de plus son seuil 0,1 laisse passer le hors-corpus |
| Micro-neurones épars, capacité 1 M / 4 M, seuls les touchés matérialisés | Seed : **958 303** paramètres matérialisés (256 819 micro : 163 811 experts [moyenne 2 275/expert, min 1 823, max 6 860] + 93 008 principal ; 444 665 synapses : 272 729 experts + 171 936 principal), soit **1,26 %** des 76 000 000 adresses nominales ; JSON des poids ~12 Mo. Par jeton : 34,5 micro actifs en moyenne, degré sortant moyen 1,66 (expert) et 1,85 (principal) → **60,3 lectures de synapse** ; un modèle dense de même corpus devrait faire 25,3 traits × 1 723 mots = **43 592 produits** par jeton, soit ~**723×** plus. | Vraie économie de calcul et de mémoire ; la capacité 1 M/4 M n'est qu'un plafond anti-collision |
| Capacité 1 M / 4 M comme cause de qualité | Ablation sur 15 experts (vocab 620, 2 606 positions train, 2 146 tenues) : capacité 1 M → CE tenue 2,030 (175 634 params) ; 16 384 → 2,007 (154 252 params) ; 4 096 → **1,958** (129 125 params, 26 % de params en moins). | Non : réduire la capacité ne dégrade pas, améliore même un peu ici |
| `a = tanh(g*x+b)`, gradient sur gain et biais | Gain/biais gelés (g=1, b=0) : CE tenue 2,046 vs 2,030 (2 554 ms vs 2 596 ms). tanh remplacé par l'activité linéaire `g*x+b` : CE tenue **1,648** vs 2,030, CE train 0,039 vs 0,449, 2 781 ms. | Gain/biais : effet nul. tanh : pas une cause du résultat, plutôt nuisible ici |
| Softmax échantillonnée (1 + 12 durs + 4 aléatoires) | Référence : CE tenue 2,030, 2 596 ms. Softmax complète sur tout le vocabulaire : CE tenue **1,639** (mieux de 0,391 nat / 0,564 bpt), 5 561 ms (2,14× plus lent sur ce sous-ensemble à vocab 620 ; l'écart serait plus grand à 1 723 mots). Sans négatifs durs (0 dur + 4 aléatoires) : 2,695. Cible seule (0 + 0) : gradient nul, **0 paramètre appris**, CE = 6,43 = log(620). | Compromis vitesse/qualité réel ; les négatifs durs sont indispensables. Ce n'est pas gratuit en qualité |
| Pondération 0,50 principal + 1,08 expert | Les deux ensemble comptent : sur le split 72 experts, CE tenue 1,963 (défaut) contre 4,098 (principal seul) et 3,477 (expert seul). Mais les coefficients exacts sont surtout une affaire d'échelle : sur le corpus fermé, défaut CE 0,340 ; même échelle égaux (0,79/0,79) 0,365 ; inversé (1,08/0,50) 0,419 (acc 99,23 %) ; ×2 → 0,007 ; ×0,5 → 3,174, avec la même exactitude 99,81 %. | La complémentarité des deux signaux est réelle ; le couple 0,50/1,08 n'est pas une trouvaille fine |
| Ordre du corpus | Sans mélange (ordre fixe) : CE tenue 2,025 vs 2,030, CE train 0,441 vs 0,449, 2 458 ms vs 2 596 ms. | Effet nul sur ce corpus |
| Ordonnanceur par paquets persistants | Durées mesurées sur le vrai code (`mechanics.json`, maxTokens 64, 50 candidats) : encodage 0,058 ms, sélection 0,83 ms, reconnaissance 2,12 ms, candidat 0,011 ms, jeton moyen 1,98 ms, inférence monolithique **118,2 ms**. Simulation exacte des formules de `runNextPacket` (sans I/O PostgreSQL) : à 70 % de puissance, **10 paquets**, calcul 118,2 ms, cooldown 50,7 ms, durée 168,9 ms (+42,9 %) ; à 100 %, **9 paquets**, cooldown 0, durée 118,2 ms. Le `<fin>` élague 6 unités de génération sur 118 planifiées. | Ce n'est pas une économie de calcul : c'est un étranglement volontaire + persistance. Chaque paquet ajoute en plus des requêtes SQL non mesurées |

### Vitesse de convergence

- Sous-ensemble d'ablation : 1 époque expert/1 principale → CE tenue 3,155 ;
  2/1 → 2,565 ; 4/2 → 2,030 (train 0,449, 99,77 %).
- Modèle dense de même taille (`D=512`, 882 176 params) sur l'échantillon tenu :
  époque 1 : 3,426 ; époque 2 : 2,660 ; époque 3 : 2,437 ; époque 4 : 2,322.
  Il converge un peu plus lentement que la référence AXONE du sous-ensemble
  (dont l'époque 4/2 est à 2,030), mais ces deux chiffres ne portent pas sur le
  même vocabulaire (620 vs 1 723) : à comparer comme tendance, pas comme écart exact.

## 3. Qualité contre baselines (split tenu à l'écart, 72 experts)

Split (`baselines.json`) : par expert, leçon 2 (« Que sais-tu sur … ») et leçons
supplémentaires tenues à l'écart ; 17 612 positions d'entraînement, 4 735 tenues,
vocabulaire 1 723. **96,55 % des contextes 4-grammes de la partie tenue
« base-2 » existent déjà dans l'entraînement** (2,15 % seulement pour les
leçons supplémentaires) : la partie tenue n'est pas exempte de fuite.

| Modèle | Params | Temps train | CE train (bpt) | Exactitude train | CE tenue (bpt) | Exactitude tenue | Top-5 tenue |
|---|---:|---:|---:|---:|---:|---:|---:|
| **AXONE** (split) | 859 459 | 29,6 s | 0,412 (0,595) | 99,88 % | **1,963 (2,832)** | **82,15 %** | 86,65 % |
| N-grammes 4 interpolés Witten-Bell | table 17 400 entrées | 1,1 s | 0,095 (0,137) | — | **1,464 (2,112)** | 80,13 % | 85,58 % |
| Dense haché D=512 (même objectif échantillonné) | 882 176 | 30,1 s | 0,440 (0,634) | 96,3 % | 2,208 (3,186) | 73,85 % | — |

Détail de la partie tenue AXONE :
- leçons « base-2 » (3 852 positions, réponses déjà connues) : CE 0,800
  (1,15 bpt), exactitude 98,16 % ;
- leçons supplémentaires (883 positions, texte de réponse jamais vu) : CE
  **7,039 nats (10,15 bpt)**, exactitude **12,34 %**, top-5 28,54 %, pour un
  hasard de vocabulaire à log(1 723) = 7,45 nats. Le n-gramme fait pareil sur
  ces leçons (7,005 nats) : personne ne sait produire de texte nouveau.

Lecture honnête :
- AXONE bat le dense de même taille (1,963 vs 2,208 nats ; +8,3 points
  d'exactitude) : la spécialisation par experts + traits hachés aide un peu.
- Un simple 4-gramme bat AXONE en vraisemblance tenue (1,464 vs 1,963 nats) et
  l'égale presque en exactitude (80,13 % vs 82,15 %), pour 1,1 s contre 29,6 s.
  La « qualité » affichée par AXONE (train CE 0,41, perplexité de génération
  ~1,0-1,1, réponses mot pour mot) est donc surtout de la **mémorisation d'un
  corpus de 24 932 jetons**.
- Aucun jeu de validation séparé n'existe dans l'application : `seed()` entraîne
  sur tout le corpus et l'interface n'affiche que des pertes d'entraînement.

## 4. Ce qui ne tient pas, et les erreurs de code

1. **Perte fausse dans `trainWeights`** (`model.ts`) : la perte est cumulée sur
   toutes les époques puis divisée par `positions.length` et non par le nombre
   de pas. Résultat : `lossLast` est multiplié par le nombre d'époques. Seed :
   experts 0,1723 affiché au lieu de 0,0431 en moyenne par époque ; principal
   0,2624 au lieu de ~0,1312. Notre harnais reproduit le bug pour vérifier
   l'équivalence, et l'évaluation externe recalcule une CE propre.
2. **`mainLoss` stocke la perte des experts**, pas celle du principal :
   `engine.ts` lignes 214-215 et 267 utilisent `lossAfter` (résultat expert)
   pour écrire `modelState.mainLoss` (0,1723 = perte expert).
3. **`confidence` du routeur** utilise ce `lastLoss` gonflé (`fullCandidate`),
   ce qui fausse légèrement le score (poids 0,03 seulement, mais l'entrée est
   fausse).
4. **Hors-corpus non détecté** : le seuil de repli 0,1 est bien trop bas ; un
   prompt sans rapport obtient 0,25 et déclenche un expert au hasard.
5. **Routage sémantique inexistant** : 12,5 % de top-1 quand aucun mot-clé
   n'est partagé ; les synonymes ont un cosinus ~0.
6. **Capacité nominale trompeuse** : 1 M × 72 + 4 M = 76 M d'adresses, mais
   1,26 % seulement sont matérialisées, et réduire à 4 096 ne change rien.
7. **tanh et gain/biais** ne portent pas le résultat (désactiver tanh améliore
   même la CE tenue).
8. **Ordonnanceur** : 9-10 paquets, cooldown jusqu'à +43 % de durée à 70 %,
   aucune baisse du calcul ; la « prévision apprise » ne fait que dimensionner
   le paquet.
9. **Pas de jeu de validation, pas d'embeddings appris, pas d'internet, pas de
   GPU** : tout est sur CPU, et les 24,4 s de seed sont mesurés en Node.
10. **PostgreSQL / Next.js non exécutés** : les routes API, la persistance par
    paquet et l'interface n'ont pas été vérifiées à l'exécution ; le temps réel
    des paquets serait plus élevé que notre simulation (requêtes SQL en plus).

## 5. Ce qui est réutilisable

- **Micro-neurones hachés paresseux** : mémoire ~1,26 % du nominal, ~60 lectures
  de synapse par jeton contre ~43 600 produits pour un dense équivalent
  (~723×), et léger gain contre un dense de même taille (1,96 vs 2,21 nats en
  tenue). C'est l'idée la plus solide d'AXONE.
- **Combinaison principal + expert** : vrai gain de qualité (1,96 nats contre
  4,10 principal seul et 3,48 expert seul en tenue), même si les coefficients
  exacts importent peu.
- **Négatifs durs dans la softmax échantillonnée** : +0,665 nat en tenue par
  rapport à 4 négatifs aléatoires seuls ; sans négatifs, aucun apprentissage.
  La softmax complète reste supérieure si le budget le permet.
- **Routeur lexical cosinus + mots-clés** : utile et très bon marché pour
  diriger une requête qui contient des mots du domaine (95 % sur les questions
  du corpus), à condition d'ajouter : embeddings appris ou sémantiques, seuil
  d'abstention calibré, et un test sur paraphrases sans mots-clés.
- **À ne pas reprendre** : la capacité 1 M/4 M comme argument, le gain/biais
  tanh, le voisinage à 50, l'ordonnanceur comme performance, les affirmations
  de perte affichée. Toute évaluation sur petit corpus doit inclure un n-gramme
  comme baseline (ici il gagne en CE tenue).

## 6. Livrables et reproduction

```
pulse-essaim-axone-extraction/
  RAPPORT.md
  agents/axone-source/          # 33 fichiers d'origine + README.md d'origine
  agents/axone-extraction/
    axone-harness.ts            # copie fidèle de engine.ts (sans DB) + variantes
    run-seed.ts                 # seed complet, stats, vérifie l'équivalence
    run-plain.ts                # inférences, routage, pondération
    run-ablations.ts            # 9 variantes sur 15 experts
    run-baselines.ts            # split 72 experts, n-grammes, dense D=512
    run-encoder.ts              # dimensions d'encodeur, propriétés du hachage
    run-mechanics.ts            # ordonnanceur, coût épars vs dense
    mesures/{seed,inference-routing,ablations,baselines,encoder,mechanics}.json
```

Reproduction (depuis `agents/axone-extraction/`) : avec `tsx` installé, exécuter
dans l'ordre `run-seed.ts` (écrit `/tmp/axone_seed.json`), puis `run-plain.ts`,
`run-ablations.ts`, `run-baselines.ts`, `run-encoder.ts`, `run-mechanics.ts`.
Aucun `node_modules` ni poids lourds ne sont livrés ; l'instantané
`/tmp/axone_seed.json` (~12 Mo) reste hors du dossier.

Dépôt Git : aucun clone de `multi-ai-d-vloppement`, aucune clé SSH ni variable
`MULTI_AI_DEPLOY_KEY` n'étaient présents dans le dossier de travail ; rien n'a
été poussé. Tout est dans `pulse-essaim-axone-extraction/`.
