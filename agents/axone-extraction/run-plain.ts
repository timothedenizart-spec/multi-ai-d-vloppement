/**
 * Étape 2 : inférence réelle, routage (questions du corpus et paraphrases
 * nouvelles), évaluation en vraisemblance complète et ablation de la
 * pondération principal/expert.
 */
import fs from "node:fs";
import {
  MAIN_MICRO_CAPACITY,
  activate,
  buildSeedCorpus,
  contextFeatures,
  encodeSignal,
  encodeWeighted,
  evalGenerationLogits,
  forward,
  infer,
  keywordsOf,
  lightScore,
  route,
  round,
  tokenize,
  type EvalStats,
  type ExpertMeta,
  type PreparedExpert,
  type SeedResult,
} from "./axone-harness";

type Snapshot = {
  vocab: string[];
  frequencies: number[];
  mainWeights: Record<string, [number, number, Record<string, number>]>;
  mainTrainedTokens: number;
  mainLoss: number;
  experts: { stableId: string; meta: ExpertMeta; weights: Record<string, [number, number, Record<string, number>]> }[];
};

function loadSeed(): { seed: SeedResult; prepared: PreparedExpert[] } {
  const snap = JSON.parse(fs.readFileSync("/tmp/axone_seed.json", "utf8")) as Snapshot;
  const corpus = buildSeedCorpus();
  const byId = new Map(snap.experts.map((e) => [e.stableId, e]));
  const prepared = corpus.prepared.map((p) => {
    const e = byId.get(p.stableId)!;
    p.meta = e.meta;
    p.weights = e.weights as SeedResult["model"]["mainWeights"];
    return p;
  });
  const seed: SeedResult = {
    model: {
      vocab: snap.vocab,
      vocabIndex: new Map(snap.vocab.map((v, i) => [v, i])),
      frequencies: snap.frequencies,
      mainWeights: snap.mainWeights as SeedResult["model"]["mainWeights"],
      mainTrainedTokens: snap.mainTrainedTokens,
      mainLoss: snap.mainLoss,
    },
    metaByStableId: new Map(prepared.map((p) => [p.stableId, p.meta!])),
    experts: prepared,
    trainingMs: 0,
    expertTrainingMs: 0,
    mainTrainingMs: 0,
    expertLossBefore: 0,
    expertLossAfter: 0,
    totalExpertTokens: 0,
    mainStats: { activeMicro: 0, synapses: 0 },
    mainTrainDetails: { tokens: 0, lossFirst: 0, lossLast: 0, updates: 0 },
  };
  return { seed, prepared };
}

const { seed, prepared } = loadSeed();
const metas = prepared.map((p) => p.meta!);

// --- 1. Inférences réelles -------------------------------------------------
const prompts = [
  { label: "question du corpus (vue)", prompt: "Explique la photosynthèse." },
  { label: "question du corpus (vue)", prompt: "Quels sont les principes de la cuisine ?" },
  { label: "question du corpus (vue)", prompt: "Comment fonctionne un ordinateur ?" },
  { label: "paraphrase nouvelle", prompt: "Parle-moi de la photosynthèse." },
  { label: "paraphrase nouvelle", prompt: "Comment faire cuire un gâteau au chocolat ?" },
  { label: "paraphrase nouvelle", prompt: "Comment corrige-t-on un bug dans un programme informatique ?" },
  { label: "sujet hors corpus", prompt: "Quel temps fera-t-il demain à Marseille ?" },
];
const inferences = prompts.map((p) => {
  const r = infer(p.prompt, seed, { maxTokens: 64, temperature: 0.6, candidateLimit: 50 });
  return {
    label: p.label,
    prompt: p.prompt,
    text: r.text,
    generatedTokens: r.generated.length,
    family: r.routing.family,
    anchor: r.routing.anchorId,
    anchorScore: r.routing.anchorScore.score,
    fallback: r.routing.fallback,
    uncertain: r.routing.uncertain,
    chosen: r.routing.chosen,
    routingNote: r.routing.routingNote,
    meanProb: r.meanProb,
    perplexity: r.perplexity,
    expertShare: r.expertShare,
    meanMainActive: r.meanMainActive,
    meanExpertActive: r.meanExpertActive,
    meanCandidatesConsidered: r.decisions.length ? round(r.decisions.reduce((n, d) => n + d.candidatesConsidered, 0) / r.decisions.length, 1) : 0,
    durationMs: r.durationMs,
    msPerToken: r.decisions.length ? round(r.durationMs / r.decisions.length, 3) : null,
    finishReason: r.finishReason,
    sampleDecision: r.decisions[0]
      ? {
          token: r.decisions[0].token,
          probability: r.decisions[0].probability,
          mainLogit: r.decisions[0].mainLogit,
          expertLogit: r.decisions[0].expertLogit,
          activatedMain: r.decisions[0].activatedMain,
          activatedExpert: r.decisions[0].activatedExpert,
          topAlternatives: r.decisions[0].alternatives.slice(0, 3),
          topContributions: r.decisions[0].contributions.slice(0, 3),
        }
      : null,
  };
});
console.log("Inférences:");
for (const i of inferences) console.log(`  [${i.label}] ${i.prompt}\n    -> ${i.text}\n    famille=${i.family} expert=${i.chosen.map((c) => c.stableId + ":" + c.weight).join(",")} fallback=${i.fallback} ppl=${i.perplexity} tok=${i.generatedTokens} ${i.durationMs}ms actifs=${i.meanMainActive}+${i.meanExpertActive}`);

// --- 2. Routage sur toutes les questions du corpus -------------------------
const templateQuestions = prepared.flatMap((p) => p.lessons.map((l) => ({
  prompt: l.tokens.slice(1, l.tokens.indexOf("<reponse>")).join(" "),
  expectedExpert: p.stableId,
  expectedFamily: p.functionCode,
})));
const templateResults = templateQuestions.map((q) => {
  const r = route(q.prompt, metas, { candidateLimit: 50 });
  return {
    expectedExpert: q.expectedExpert,
    expectedFamily: q.expectedFamily,
    family: r.family,
    anchor: r.anchorId,
    top1: r.chosen[0].stableId,
    top1Weight: r.chosen[0].weight,
    fallback: r.fallback,
    uncertain: r.uncertain,
    anchorScore: r.anchorScore.score,
    candidateCount: r.candidateIds.length,
    top1InCandidates: r.candidateIds.includes(r.chosen[0].stableId),
    expectedInCandidates: r.candidateIds.includes(q.expectedExpert),
    expectedScore: r.ranked.find((x) => x.stableId === q.expectedExpert)?.score ?? null,
    expectedCosine: r.ranked.find((x) => x.stableId === q.expectedExpert)?.cosine ?? null,
    topCosine: r.anchorScore.cosine,
  };
});
const rate = (arr: boolean[]) => round(arr.filter(Boolean).length / Math.max(1, arr.length), 4);

// --- 3. Routage sur des paraphrases nouvelles (hors corpus) ----------------
const novel = [
  { prompt: "Comment faire cuire un gâteau au chocolat ?", expected: "T-0018" },
  { prompt: "Explique-moi comment fonctionne une cellule vivante.", expected: "T-0009" },
  { prompt: "Pourquoi le ciel est-il bleu et comment voyage la lumière ?", expected: "T-0010" },
  { prompt: "Qu'est-ce qu'une étoile et comment naît une galaxie ?", expected: "T-0012" },
  { prompt: "Comment corrige-t-on un bug dans un programme informatique ?", expected: "C-0007" },
  { prompt: "Comment écrire une requête SQL sur une base de données ?", expected: "C-0005" },
  { prompt: "Comment réviser un examen sans relire ses cours ?", expected: "T-0023" },
  { prompt: "Quelle est la différence entre une cause et une corrélation ?", expected: "R-0005" },
  { prompt: "Comment vérifier qu'un calcul est juste ?", expected: "V-0003" },
  { prompt: "Comment découper un gros projet en étapes ?", expected: "R-0004" },
  { prompt: "Comment retenir une information dans le long terme ?", expected: "M-0001" },
  { prompt: "Parle-moi de la photosynthèse.", expected: "T-0009" },
  { prompt: "Parle-moi des trous noirs.", expected: "T-0012" },
  { prompt: "Quel temps fera-t-il demain à Marseille ?", expected: null },
];
const novelResults = novel.map((n) => {
  const r = route(n.prompt, metas, { candidateLimit: 50 });
  const expectedMeta = n.expected ? metas.find((m) => m.stableId === n.expected) : null;
  const tokens = tokenize(n.prompt);
  const signal = encodeSignal(tokens);
  const keywords = keywordsOf(tokens);
  const all = metas
    .map((m) => ({ id: m.stableId, ...lightScore(signal, keywords, m) }))
    .sort((a, b) => b.base - a.base);
  const rankOfExpected = n.expected ? all.findIndex((x) => x.id === n.expected) + 1 : null;
  return {
    prompt: n.prompt,
    expected: n.expected,
    expectedName: expectedMeta?.name ?? null,
    top1: r.chosen[0].stableId,
    top1Name: r.chosen[0].name,
    family: r.family,
    fallback: r.fallback,
    uncertain: r.uncertain,
    chosen: r.chosen,
    anchorScore: r.anchorScore.score,
    expectedRank: rankOfExpected,
    expectedScore: n.expected ? all.find((x) => x.id === n.expected)?.base ?? null : null,
    expectedKeywordsMatched: n.expected ? all.find((x) => x.id === n.expected)?.matched ?? [] : [],
  };
});
import { stem as stemFn } from "./axone-harness";

// Paraphrases sans aucun mot-clé de l'identité de l'expert attendu (synonymes).
const novelHard = [
  { prompt: "Pourquoi les objets tombent-ils vers le sol ?", expected: "T-0010" },
  { prompt: "Comment conserver des aliments au froid ?", expected: "T-0018" },
  { prompt: "Comment soigner une grippe ?", expected: "T-0017" },
  { prompt: "Comment débuter un instrument à cordes ?", expected: "T-0019" },
  { prompt: "Comment ranger ses pensées par écrit dans des fiches ?", expected: "M-0008" },
  { prompt: "Comment expliquer un phénomène à quelqu'un qui doute ?", expected: "R-0001" },
  { prompt: "Comment faire pour qu'un programme aille plus vite ?", expected: "C-0012" },
  { prompt: "Comment s'assurer qu'une affirmation est vraie ?", expected: "V-0001" },
];
const novelHardResults = novelHard.map((n) => {
  const r = route(n.prompt, metas, { candidateLimit: 50 });
  const tokens = tokenize(n.prompt);
  const signal = encodeSignal(tokens);
  const keywords = keywordsOf(tokens);
  const all = metas
    .map((m) => ({ id: m.stableId, ...lightScore(signal, keywords, m) }))
    .sort((a, b) => b.base - a.base);
  const expected = all.find((x) => x.id === n.expected);
  return {
    prompt: n.prompt,
    expected: n.expected,
    expectedName: metas.find((m) => m.stableId === n.expected)!.name,
    top1: r.chosen[0].stableId,
    top1Name: r.chosen[0].name,
    family: r.family,
    fallback: r.fallback,
    uncertain: r.uncertain,
    anchorScore: r.anchorScore.score,
    expectedRank: all.findIndex((x) => x.id === n.expected) + 1,
    expectedKeywordsMatched: expected?.matched ?? [],
    expectedScore: round(expected?.base ?? 0, 4),
  };
});

// --- 4. Vraisemblance complète (softmax sur tout le vocabulaire) ------------
// Évalue le modèle de seed sur toutes les leçons, en logits purs (sans les
// heuristiques de génération). Calcule les logits principal + expert une fois,
// puis applique plusieurs pondérations.
const coefficientPairs: { name: string; mainCoef: number; expertCoef: number; useGeneralist?: boolean }[] = [
  { name: "défaut 0.50 principal + 1.08 expert", mainCoef: 0.5, expertCoef: 1.08 },
  { name: "défaut × 2 (échelle)", mainCoef: 1, expertCoef: 2.16 },
  { name: "défaut × 0.5 (échelle)", mainCoef: 0.25, expertCoef: 0.54 },
  { name: "principal seul (1, 0)", mainCoef: 1, expertCoef: 0 },
  { name: "expert seul (0, 1)", mainCoef: 0, expertCoef: 1 },
  { name: "même échelle, égaux (0.79, 0.79)", mainCoef: 0.79, expertCoef: 0.79 },
  { name: "même échelle, égaux (0.50, 0.50)", mainCoef: 0.5, expertCoef: 0.5 },
  { name: "égaux (1, 1)", mainCoef: 1, expertCoef: 1 },
  { name: "même échelle, principal dominant (1.08, 0.50)", mainCoef: 1.08, expertCoef: 0.5 },
  { name: "généraliste 0.55 (0.50 + 0.594 sur T-0001)", mainCoef: 0.5, expertCoef: 0.594, useGeneralist: true },
];
const V = seed.model.vocab.length;
const aggreg = coefficientPairs.map((c) => ({ ...c, loss: 0, correct: 0, n: 0 }));
const generalistWeights = prepared.find((p) => p.stableId === "T-0001")!.weights!;
const evalStart = performance.now();
for (const p of prepared) {
  const expertWeights = p.weights!;
  for (const lesson of p.lessons) {
    for (let index = Math.max(1, lesson.trainFrom); index < lesson.tokens.length; index++) {
      const target = seed.model.vocabIndex.get(lesson.tokens[index]);
      if (target === undefined) continue;
      const context = lesson.tokens.slice(Math.max(0, index - 40), index);
      const features = contextFeatures(context, lesson.condition, p.stableId, false);
      const mainLogits = forward(seed.model.mainWeights, activate(seed.model.mainWeights, features, MAIN_MICRO_CAPACITY));
      const expertLogitsById = new Map<string, Map<number, number>>();
      const getExpert = (id: string) => {
        let m = expertLogitsById.get(id);
        if (!m) {
          const w = id === "T-0001" ? generalistWeights : id === p.stableId ? expertWeights : null;
          m = w ? forward(w, activate(w, features, 1_000_000)) : new Map();
          expertLogitsById.set(id, m);
        }
        return m;
      };
      for (const agg of aggreg) {
        const combined = new Map<number, number>();
        if (agg.mainCoef) for (const [id, v] of mainLogits) combined.set(id, (combined.get(id) ?? 0) + v * agg.mainCoef);
        const expMap = getExpert(agg.useGeneralist ? "T-0001" : p.stableId);
        if (agg.expertCoef) for (const [id, v] of expMap) combined.set(id, (combined.get(id) ?? 0) + v * agg.expertCoef);
        let max = 0;
        for (const [, v] of combined) if (v > max) max = v;
        let denom = (V - combined.size) * Math.exp(-max);
        for (const [, v] of combined) denom += Math.exp(v - max);
        const targetLogit = combined.get(target) ?? 0;
        agg.loss += -Math.log(Math.max(1e-12, Math.exp(targetLogit - max) / denom));
        let rank = 0;
        for (const [id, v] of combined) if (id !== target && v > targetLogit) rank++;
        if (rank === 0) agg.correct++;
        agg.n++;
      }
    }
  }
}
const coefficientEval = aggreg.map((a) => ({
  name: a.name,
  mainCoef: a.mainCoef,
  expertCoef: a.expertCoef,
  useGeneralist: a.useGeneralist ?? false,
  positions: a.n,
  lossNats: round(a.loss / Math.max(1, a.n), 4),
  bitsPerToken: round(a.loss / Math.max(1, a.n) / Math.LN2, 4),
  accuracy: round(a.correct / Math.max(1, a.n), 4),
}));
console.log("Pondération (vraisemblance complète sur 22 347 positions):");
for (const c of coefficientEval) console.log(`  ${c.name}: CE=${c.lossNats} nats (${c.bitsPerToken} bpt) acc=${c.accuracy}`);

// Routage : familles / experts / voisinage 3 vs 50 ; cosinus vs mots-clés
const routingSummary = {
  templateQuestions: templateQuestions.length,
  familyAccuracy: rate(templateResults.map((r) => r.family === r.expectedFamily)),
  anchorTop1Accuracy: rate(templateResults.map((r) => r.anchor === r.expectedExpert)),
  chosenTop1Accuracy: rate(templateResults.map((r) => r.top1 === r.expectedExpert)),
  expectedInCandidates50: rate(templateResults.map((r) => r.expectedInCandidates)),
  fallbackRate: rate(templateResults.map((r) => r.fallback)),
  uncertainRate: rate(templateResults.map((r) => r.uncertain)),
  candidateCountMean: round(templateResults.reduce((n, r) => n + r.candidateCount, 0) / templateResults.length, 1),
  uniquePrompts: new Set(templateQuestions.map((q) => q.prompt)).size,
  uniqueChosenExperts: new Set(templateResults.map((r) => r.top1)).size,
  byExpert: Object.fromEntries(
    [...new Set(templateResults.map((r) => r.expectedExpert))].map((id) => [
      id,
      {
        name: metas.find((m) => m.stableId === id)!.name,
        family: metas.find((m) => m.stableId === id)!.functionCode,
        n: templateResults.filter((r) => r.expectedExpert === id).length,
        familyOk: rate(templateResults.filter((r) => r.expectedExpert === id).map((r) => r.family === r.expectedFamily)),
        top1Ok: rate(templateResults.filter((r) => r.expectedExpert === id).map((r) => r.top1 === r.expectedExpert)),
        chosen: [...new Set(templateResults.filter((r) => r.expectedExpert === id).map((r) => r.top1))],
      },
    ]),
  ),
};

// Ablation du nombre de candidats : 3, 10, 50
const candidateLimitAblation = [3, 10, 50].map((limit) => {
  const res = templateQuestions.map((q) => {
    const r = route(q.prompt, metas, { candidateLimit: limit });
    return { ok: r.chosen[0].stableId === q.expectedExpert, inCands: r.candidateIds.includes(q.expectedExpert), fallback: r.fallback };
  });
  const novelRes = novel.filter((n) => n.expected).map((n) => {
    const r = route(n.prompt, metas, { candidateLimit: limit });
    return r.chosen[0].stableId === n.expected;
  });
  return {
    candidateLimit: limit,
    chosenTop1Accuracy: rate(res.map((r) => r.ok)),
    expectedInCandidates: rate(res.map((r) => r.inCands)),
    fallbackRate: rate(res.map((r) => r.fallback)),
    novelTop1Accuracy: rate(novelRes),
  };
});

// Ablation des composantes du score de routage : cosinus seul, mots-clés seuls, combiné
function evaluateScoreAblation(weightCos: number, weightKw: number) {
  const scorePrompt = (q: string) => {
    const tokens = tokenize(q);
    const signal = encodeSignal(tokens);
    const keywords = keywordsOf(tokens);
    const scored = metas.map((m) => {
      const idSet = new Set([...m.keywords, ...tokenize(m.name)].map(stemFn));
      const matched = keywords.filter((k) => idSet.has(stemFn(k)));
      const kw = Math.min(1, matched.length / Math.sqrt(Math.max(1, keywords.length)));
      const cos = signal.reduce((n, v, i) => n + v * m.centroid[i], 0);
      return { id: m.stableId, base: weightCos * cos + weightKw * kw };
    });
    scored.sort((a, b) => b.base - a.base);
    return scored[0].id;
  };
  const famOk: boolean[] = [];
  for (const q of templateQuestions) {
    const top = scorePrompt(q.prompt);
    famOk.push(metas.find((m) => m.stableId === top)!.functionCode === q.expectedFamily);
  }
  return {
    cosineWeight: weightCos,
    keywordWeight: weightKw,
    templateTop1Accuracy: rate(templateQuestions.map((q) => scorePrompt(q.prompt) === q.expectedExpert)),
    templateFamilyAccuracy: rate(famOk),
    novelTop1Accuracy: rate(novel.filter((n) => n.expected).map((n) => scorePrompt(n.prompt) === n.expected)),
  };
}
const scoreComponentAblation = [evaluateScoreAblation(1, 0), evaluateScoreAblation(0, 1), evaluateScoreAblation(0.62, 0.38)];

const out = {
  generatedAt: new Date().toISOString(),
  inferences,
  routing: {
    summary: routingSummary,
    novel: novelResults,
    novelHard: novelHardResults,
    novelSummary: {
      prompts: novelResults.length,
      withExpected: novelResults.filter((r) => r.expected).length,
      top1Accuracy: rate(novelResults.filter((r) => r.expected).map((r) => r.top1 === r.expected)),
      familyAccuracy: rate(
        novelResults
          .filter((r) => r.expected)
          .map((r) => r.family === metas.find((m) => m.stableId === r.expected)!.functionCode),
      ),
      fallbackCount: novelResults.filter((r) => r.fallback).length,
      expectedRankMedian: novelResults.filter((r) => r.expectedRank).map((r) => r.expectedRank).sort((a, b) => (a ?? 0) - (b ?? 0)),
    },
    novelHardSummary: {
      prompts: novelHardResults.length,
      top1Accuracy: rate(novelHardResults.map((r) => r.top1 === r.expected)),
      familyAccuracy: rate(
        novelHardResults.map((r) => r.family === metas.find((m) => m.stableId === r.expected)!.functionCode),
      ),
      countWithZeroKeywordMatch: novelHardResults.filter((r) => r.expectedKeywordsMatched.length === 0).length,
      advancedPastGeneralist: novelHardResults.filter((r) => !r.fallback).length,
    },
    candidateLimitAblation,
    scoreComponentAblation,
  },
  coefficientEval: { positions: aggreg[0].n, results: coefficientEval, evalMs: round(performance.now() - evalStart, 1) },
};
fs.writeFileSync(new URL("./mesures/inference-routing.json", import.meta.url), JSON.stringify(out, null, 2));
console.log(`Routage questions corpus: famille=${routingSummary.familyAccuracy} top1=${routingSummary.chosenTop1Accuracy} fallback=${routingSummary.fallbackRate} incert=${routingSummary.uncertainRate}`);
console.log(`Routage nouveaux: top1=${out.routing.novelSummary.top1Accuracy} famille=${out.routing.novelSummary.familyAccuracy}`);
console.log(`Routage nouveaux sans mot-clé: top1=${out.routing.novelHardSummary.top1Accuracy} famille=${out.routing.novelHardSummary.familyAccuracy} fallback=${novelHardResults.filter((r) => r.fallback).length}/${novelHardResults.length}`);
for (const n of novelHardResults) console.log(`  "${n.prompt}" -> ${n.top1} (${n.top1Name}) attendu=${n.expected} (${n.expectedName}) rang=${n.expectedRank} mots=${JSON.stringify(n.expectedKeywordsMatched)}`);
for (const n of novelResults) console.log(`  "${n.prompt}" -> ${n.top1} (${n.top1Name}) attendu=${n.expected ?? "-"} rang=${n.expectedRank ?? "-"} score=${n.anchorScore} fallback=${n.fallback}`);
console.log("Ablation candidats:", JSON.stringify(candidateLimitAblation));
console.log("Ablation score:", JSON.stringify(scoreComponentAblation));
void evalGenerationLogits;
void encodeWeighted;
