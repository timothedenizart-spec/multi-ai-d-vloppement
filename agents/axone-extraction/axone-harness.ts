/**
 * Harnais de mesure d'AXONE.
 *
 * Il importe directement le code source d'AXONE (model.ts, corpus.ts) sans
 * le modifier, et reproduit les fonctions d'engine.ts qui ne dépendent pas de
 * PostgreSQL (leçons, seed, routage, finalisation). Les variantes d'ablation
 * sont des copies paramétrées de trainWeights / generateToken qui redonnent
 * exactement le résultat d'origine avec les options par défaut (vérifié par
 * run-checks).
 */
import {
  EXPERT_MICRO_CAPACITY,
  MAIN_MICRO_CAPACITY,
  Rng,
  SPECIALS,
  activate,
  cleanupWeights,
  contextFeatures,
  cosine,
  countWeights,
  detokenize,
  encodeSignal,
  encodeWeighted,
  formatKey,
  forward,
  generateToken,
  hashString,
  keywordsOf,
  normalize,
  softmax,
  stableIdOf,
  stem,
  tokenize,
  trainWeights,
  updateCentroid,
  type ActiveNeuron,
  type Feature,
  type Lesson,
  type SparseWeights,
  type TokenDecision,
} from "../axone-source/src/lib/model";
import { EXTRA_LESSONS, SEED_EXPERTS, lessonsFor, type SeedExpert } from "../axone-source/src/lib/corpus";

export const round = (n: number, d = 4) => Math.round(n * 10 ** d) / 10 ** d;
export { EXPERT_MICRO_CAPACITY, MAIN_MICRO_CAPACITY, SPECIALS, stem, tokenize, detokenize };

// ---------------------------------------------------------------------------
// Leçons et seed : copie fidèle d'engine.ts
// ---------------------------------------------------------------------------

export function qaLesson(question: string, answer: string, conditionExtra: string[] = []): Lesson {
  const q = tokenize(question);
  const a = tokenize(answer);
  return {
    tokens: ["<bos>", ...q, "<reponse>", ...a, "<fin>"],
    trainFrom: q.length + 2,
    condition: [...new Set([...keywordsOf(q), ...conditionExtra])].slice(0, 12),
  };
}

export function ensureVocab(
  model: { vocab: string[]; vocabIndex: Map<string, number>; frequencies: number[] },
  tokens: string[],
  count = true,
) {
  for (const tok of tokens) {
    let id = model.vocabIndex.get(tok);
    if (id === undefined) {
      id = model.vocab.length;
      model.vocab.push(tok);
      model.vocabIndex.set(tok, id);
      model.frequencies.push(0);
    }
    if (count) model.frequencies[id]++;
  }
}

export type PreparedExpert = {
  seed: SeedExpert;
  stableId: string;
  number: number;
  functionCode: string;
  lessons: Lesson[];
  extraQuestions: string[];
  centroid: number[];
  meta?: ExpertMeta;
  weights?: SparseWeights;
};

export type ExpertMeta = {
  stableId: string;
  functionCode: string;
  number: number;
  name: string;
  specialty: string;
  keywords: string[];
  currentKey: string;
  version: number;
  centroid: number[];
  microCapacity: number;
  activeMicro: number;
  synapses: number;
  trainedTokens: number;
  documentsCount: number;
  uses: number;
  successes: number;
  feedbackCount: number;
  totalLatencyMs: number;
  lastLoss: number;
};

export function buildSeedCorpus() {
  const vocab = [...SPECIALS];
  const vocabIndex = new Map(vocab.map((v, i) => [v, i]));
  const frequencies = SPECIALS.map(() => 0);
  const counters: Record<string, number> = {};
  const prepared: PreparedExpert[] = SEED_EXPERTS.map((e) => {
    counters[e.code] = (counters[e.code] ?? 0) + 1;
    const stableId = stableIdOf(e.code, counters[e.code]);
    const lessons = lessonsFor(e).map((l) =>
      l.question ? qaLesson(l.question, l.answer, l.condition) : qaLesson(l.answer, l.answer, l.condition),
    );
    for (const lesson of lessons) ensureVocab({ vocab, vocabIndex, frequencies }, lesson.tokens.filter((t) => !SPECIALS.includes(t)));
    const extraQuestions = (EXTRA_LESSONS[e.name] ?? []).map(([q]) => q).join(" ");
    const centroid = encodeWeighted([
      { tokens: tokenize(`${e.name} ${e.phrase}`), weight: 5 },
      { tokens: e.keywords, weight: 4 },
      { tokens: tokenize(extraQuestions), weight: 2.5 },
      { tokens: tokenize(e.specialty), weight: 1 },
      { tokens: tokenize(e.knowledge), weight: 0.55 },
    ]).map((v) => round(v, 6));
    return {
      seed: e,
      stableId,
      number: counters[e.code],
      functionCode: e.code,
      lessons,
      extraQuestions,
      centroid,
    };
  });
  return {
    model: { vocab, vocabIndex, frequencies },
    counters,
    prepared,
  };
}

export type SeedResult = {
  model: {
    vocab: string[];
    vocabIndex: Map<string, number>;
    frequencies: number[];
    mainWeights: SparseWeights;
    mainTrainedTokens: number;
    mainLoss: number;
  };
  metaByStableId: Map<string, ExpertMeta>;
  experts: PreparedExpert[];
  trainingMs: number;
  expertTrainingMs: number;
  mainTrainingMs: number;
  expertLossBefore: number;
  expertLossAfter: number;
  totalExpertTokens: number;
  mainStats: { activeMicro: number; synapses: number };
  mainTrainDetails: { tokens: number; lossFirst: number; lossLast: number; updates: number };
};

export function trainSeed(opts: { onExpert?: (p: PreparedExpert, i: number) => void } = {}): SeedResult {
  const { model, prepared } = buildSeedCorpus();
  const mainWeights: SparseWeights = {};
  let mainTokens = 0;
  let lossBefore = 0;
  let lossAfter = 0;
  let tokenTotal = 0;
  let expertTrainingMs = 0;
  let mainTrainingMs = 0;
  let mainFirst = 0;
  let mainLast = 0;
  let mainUpdates = 0;
  const t0 = performance.now();

  for (let idx = 0; idx < prepared.length; idx++) {
    const item = prepared[idx];
    const weights: SparseWeights = {};
    const t1 = performance.now();
    const result = trainWeights(weights, item.lessons, {
      epochs: 4,
      learningRate: 0.35,
      capacity: EXPERT_MICRO_CAPACITY,
      expertId: item.stableId,
      vocabIndex: model.vocabIndex,
      vocabSize: model.vocab.length,
      seed: hashString(item.stableId),
    });
    expertTrainingMs += performance.now() - t1;
    const stats = cleanupWeights(weights);
    const t2 = performance.now();
    const mainResult = trainWeights(mainWeights, item.lessons, {
      epochs: 2,
      learningRate: 0.28,
      capacity: MAIN_MICRO_CAPACITY,
      expertId: item.stableId,
      vocabIndex: model.vocabIndex,
      vocabSize: model.vocab.length,
      seed: 987654,
    });
    mainTrainingMs += performance.now() - t2;
    mainTokens += mainResult.tokens;
    lossBefore += result.lossFirst * result.tokens;
    lossAfter += result.lossLast * result.tokens;
    tokenTotal += result.tokens;
    mainFirst += mainResult.lossFirst * mainResult.tokens;
    mainLast += mainResult.lossLast * mainResult.tokens;
    mainUpdates += mainResult.updates;

    const key = formatKey(item.stableId, 0, "B0001", prepared.length);
    item.meta = {
      stableId: item.stableId,
      functionCode: item.functionCode,
      number: item.number,
      name: item.seed.name,
      specialty: item.seed.specialty,
      keywords: item.seed.keywords,
      currentKey: key,
      version: 0,
      centroid: item.centroid,
      microCapacity: EXPERT_MICRO_CAPACITY,
      activeMicro: stats.activeMicro,
      synapses: stats.synapses,
      trainedTokens: result.tokens,
      documentsCount: 1,
      uses: 0,
      successes: 0,
      feedbackCount: 0,
      totalLatencyMs: 0,
      lastLoss: round(result.lossLast),
    };
    item.weights = weights;
    opts.onExpert?.(item, idx);
  }
  const mainStats = cleanupWeights(mainWeights);
  return {
    model: {
      vocab: model.vocab,
      vocabIndex: model.vocabIndex,
      frequencies: model.frequencies,
      mainWeights,
      mainTrainedTokens: mainTokens,
      mainLoss: round(lossAfter / Math.max(1, tokenTotal)),
    },
    experts: prepared,
    trainingMs: performance.now() - t0,
    expertTrainingMs,
    mainTrainingMs,
    expertLossBefore: lossBefore / Math.max(1, tokenTotal),
    expertLossAfter: lossAfter / Math.max(1, tokenTotal),
    totalExpertTokens: tokenTotal,
    mainStats,
    mainTrainDetails: {
      tokens: mainTokens,
      lossFirst: mainFirst / Math.max(1, mainTokens),
      lossLast: mainLast / Math.max(1, mainTokens),
      updates: mainUpdates,
    },
  };
}

// ---------------------------------------------------------------------------
// Routage : copie fidèle d'engine.ts
// ---------------------------------------------------------------------------

export type CandidateScore = {
  stableId: string;
  name: string;
  functionCode: string;
  currentKey: string;
  version: number;
  cosine: number;
  keywordScore: number;
  matched: string[];
  performance: number;
  confidence: number;
  latencyPenalty: number;
  loadPenalty: number;
  familyBonus: number;
  score: number;
  probability?: number;
};

export function lightScore(signal: number[], keywords: string[], meta: ExpertMeta) {
  const identity = new Set([...meta.keywords, ...tokenize(meta.name)].map(stem));
  const matched = keywords.filter((k) => identity.has(stem(k)));
  const cos = cosine(signal, meta.centroid);
  const keywordScore = Math.min(1, matched.length / Math.sqrt(Math.max(1, keywords.length)));
  return { cos, matched, keywordScore, base: 0.62 * cos + 0.38 * keywordScore };
}

export function fullCandidate(
  signal: number[],
  keywords: string[],
  meta: ExpertMeta,
  family: string,
  loadByExpert = new Map<string, number>(),
): CandidateScore {
  const light = lightScore(signal, keywords, meta);
  const performance = (meta.successes + 1) / (meta.feedbackCount + 2);
  const confidence = Math.max(0, Math.min(1, (1 - Math.exp(-meta.trainedTokens / 2200)) * Math.exp(-meta.lastLoss * 0.35)));
  const avgLatency = meta.uses ? meta.totalLatencyMs / meta.uses : 0;
  const latencyPenalty = Math.min(0.05, avgLatency / 4000);
  const loadPenalty = (loadByExpert.get(meta.stableId) ?? 0) * 0.04;
  const familyBonus = meta.functionCode === family ? 0.015 : 0;
  const score =
    light.base + (performance - 0.5) * 0.09 + (confidence - 0.5) * 0.03 - latencyPenalty - loadPenalty + familyBonus;
  return {
    stableId: meta.stableId,
    name: meta.name,
    functionCode: meta.functionCode,
    currentKey: meta.currentKey,
    version: meta.version,
    cosine: round(light.cos),
    keywordScore: round(light.keywordScore),
    matched: light.matched,
    performance: round(performance, 3),
    confidence: round(confidence, 3),
    latencyPenalty: round(latencyPenalty),
    loadPenalty: round(loadPenalty),
    familyBonus,
    score: round(score),
  };
}

export const FUNCTION_INFO: Record<string, { label: string }> = {
  T: { label: "Texte" },
  R: { label: "Raisonnement" },
  C: { label: "Code" },
  M: { label: "Mémoire" },
  V: { label: "Vérification" },
};

export type RoutingResult = {
  family: string;
  familyScores: { code: string; score: number; bestExpertId: string }[];
  firstCandidateId: string;
  anchorId: string;
  anchorScore: CandidateScore;
  candidateIds: string[];
  ranked: CandidateScore[];
  chosen: { stableId: string; name: string; weight: number; probability: number; score: number }[];
  fallback: boolean;
  uncertain: boolean;
  routingNote: string;
};

export function route(
  prompt: string,
  metas: ExpertMeta[],
  opts: {
    candidateLimit?: number;
    forcedExpertId?: string | null;
    centroidOverride?: (m: ExpertMeta) => number[];
    signalOverride?: number[];
  } = {},
): RoutingResult {
  const tokens = tokenize(prompt).slice(0, 400);
  const signal = opts.signalOverride ?? encodeSignal(tokens);
  const keywords = keywordsOf(tokens);
  const metasForScore = opts.centroidOverride ? metas.map((m) => ({ ...m, centroid: opts.centroidOverride!(m) })) : metas;
  const candidateLimit = Math.min(opts.candidateLimit ?? 50, metas.length);
  const scored = metasForScore.map((m) => ({ meta: m, ...lightScore(signal, keywords, m) }));
  const families = Object.keys(FUNCTION_INFO).map((code) => {
    const members = scored.filter((s) => s.meta.functionCode === code).sort((a, b) => b.base - a.base);
    const top = members[0]?.base ?? -1;
    const meanTop3 = members.slice(0, 3).reduce((n, s) => n + s.base, 0) / Math.max(1, Math.min(3, members.length));
    return { code, score: round(0.72 * top + 0.28 * meanTop3), bestExpertId: members[0]?.meta.stableId ?? "" };
  });
  families.sort((a, b) => b.score - a.score);
  let family = families[0].code;
  const forced = opts.forcedExpertId ? metasForScore.find((m) => m.stableId === opts.forcedExpertId) : undefined;
  if (forced) family = forced.functionCode;
  const first = forced ?? metasForScore.find((m) => m.stableId === families[0].bestExpertId) ?? metasForScore[0];
  const firstCandidate = fullCandidate(signal, keywords, first, family);
  const sorted = [...scored].sort((a, b) => b.base - a.base);
  const anchor = forced ?? sorted[0].meta;
  const anchorScore = fullCandidate(signal, keywords, anchor, family);
  const neighbourhood = metasForScore
    .map((m) => {
      const light = scored.find((s) => s.meta.stableId === m.stableId);
      return { meta: m, proximity: 0.72 * (light?.base ?? 0) + 0.28 * cosine(anchor.centroid, m.centroid) };
    })
    .sort((a, b) => b.proximity - a.proximity)
    .slice(0, candidateLimit)
    .map((x) => x.meta.stableId);
  for (const id of [anchor.stableId, firstCandidate.stableId]) {
    if (id && !neighbourhood.includes(id)) neighbourhood[neighbourhood.length - 1] = id;
  }
  const candidateIds = [...new Set(neighbourhood)];
  const scores = candidateIds.map((id) => {
    const meta = metasForScore.find((m) => m.stableId === id)!;
    return fullCandidate(signal, keywords, meta, family);
  });
  const ranked = [...scores].sort((a, b) => b.score - a.score);
  const probs = softmax(ranked.map((r) => r.score), 0.07);
  ranked.forEach((r, i) => (r.probability = round(probs[i], 4)));
  const top = ranked[0];
  let chosen: RoutingResult["chosen"];
  let fallback = false;
  let uncertain = false;
  let routingNote = "";
  if (!top || top.score < 0.1) {
    const generalist = metasForScore.find((m) => m.stableId === "T-0001") ?? metasForScore.find((m) => m.functionCode === "T") ?? metasForScore[0];
    fallback = true;
    chosen = [{ stableId: generalist.stableId, name: generalist.name, weight: 0.55, probability: top?.probability ?? 0, score: top?.score ?? 0 }];
    routingNote = `fallback generaliste score=${top?.score ?? 0}`;
  } else {
    uncertain = (top.probability ?? 0) < 0.55;
    const selected = uncertain
      ? ranked.filter((r, i) => i === 0 || ((r.probability ?? 0) >= 0.1 && top.score - r.score < 0.12)).slice(0, 3)
      : [top];
    const total = selected.reduce((n, r) => n + (r.probability ?? 0.01) ** 2, 0);
    chosen = selected.map((r) => ({
      stableId: r.stableId,
      name: r.name,
      weight: round((r.probability ?? 0.01) ** 2 / total, 3),
      probability: r.probability ?? 0,
      score: r.score,
    }));
    routingNote = uncertain ? `${selected.length} experts` : `seul ${top.stableId}`;
  }
  return {
    family,
    familyScores: families,
    firstCandidateId: firstCandidate.stableId,
    anchorId: anchor.stableId,
    anchorScore,
    candidateIds,
    ranked,
    chosen,
    fallback,
    uncertain,
    routingNote,
  };
}

// ---------------------------------------------------------------------------
// Inférence : boucle de generateToken d'engine.ts
// ---------------------------------------------------------------------------

export type InferenceResult = {
  prompt: string;
  routing: RoutingResult;
  text: string;
  generated: string[];
  decisions: (TokenDecision & { index: number; durationMs: number })[];
  meanProb: number;
  perplexity: number;
  expertShare: number;
  meanMainActive: number;
  meanExpertActive: number;
  durationMs: number;
  finishReason: string;
};

export function infer(
  prompt: string,
  seed: SeedResult,
  opts: { maxTokens?: number; temperature?: number; candidateLimit?: number; rngSeed?: number; forcedExpertId?: string | null } = {},
): InferenceResult {
  const metas = seed.experts.map((e) => e.meta!);
  const routing = route(prompt, metas, { candidateLimit: opts.candidateLimit ?? 50, forcedExpertId: opts.forcedExpertId });
  const tokens = tokenize(prompt).slice(0, 400);
  const keywords = keywordsOf(tokens);
  const context = ["<bos>", ...tokens, "<reponse>"];
  const generated: string[] = [];
  const decisions: (TokenDecision & { index: number; durationMs: number })[] = [];
  const rng = new Rng(opts.rngSeed ?? hashString(prompt));
  const maxTokens = opts.maxTokens ?? 64;
  const temperature = opts.temperature ?? 0.6;
  const channels = routing.chosen.map((c) => ({
    stableId: c.stableId,
    weights: seed.experts.find((e) => e.stableId === c.stableId)!.weights!,
    weight: c.weight,
  }));
  let finishReason = `plafond ${maxTokens}`;
  const started = performance.now();
  for (let i = 0; i < maxTokens; i++) {
    const t0 = performance.now();
    const decision = generateToken({
      context,
      generated,
      condition: keywords,
      vocab: seed.model.vocab,
      frequencies: seed.model.frequencies,
      mainWeights: seed.model.mainWeights,
      experts: channels,
      temperature,
      maxTokens,
      rng,
    });
    if (decision.token === "<fin>") {
      finishReason = "<fin>";
      break;
    }
    generated.push(decision.token);
    context.push(decision.token);
    decisions.push({ ...decision, index: i, durationMs: round(performance.now() - t0, 3) });
  }
  const durationMs = performance.now() - started;
  const meanProb = decisions.length ? decisions.reduce((n, d) => n + d.probability, 0) / decisions.length : 0;
  const perplexity = decisions.length
    ? Math.exp(decisions.reduce((n, d) => n - Math.log(Math.max(1e-6, d.probability)), 0) / decisions.length)
    : 0;
  const expertShare = decisions.length
    ? decisions.reduce((n, d) => n + Math.abs(d.expertLogit) / Math.max(0.001, Math.abs(d.expertLogit) + Math.abs(d.mainLogit)), 0) /
      decisions.length
    : 0;
  const meanMainActive = decisions.length ? decisions.reduce((n, d) => n + d.activatedMain, 0) / decisions.length : 0;
  const meanExpertActive = decisions.length ? decisions.reduce((n, d) => n + d.activatedExpert, 0) / decisions.length : 0;
  return {
    prompt,
    routing,
    text: detokenize(generated),
    generated,
    decisions,
    meanProb: round(meanProb, 4),
    perplexity: round(perplexity, 2),
    expertShare: round(expertShare, 3),
    meanMainActive: round(meanMainActive, 1),
    meanExpertActive: round(meanExpertActive, 1),
    durationMs: round(durationMs, 2),
    finishReason,
  };
}

// ---------------------------------------------------------------------------
// Évaluation : softmax complète sur tout le vocabulaire (pas échantillonnée)
// ---------------------------------------------------------------------------

export type EvalStats = {
  positions: number;
  lossNats: number;
  bitsPerToken: number;
  accuracy: number;
  top5: number;
};

export function evalTeacherForced(
  weights: SparseWeights,
  lessons: Lesson[],
  opts: { capacity: number; expertId: string; vocab: string[]; vocabIndex: Map<string, number>; mainWeights?: SparseWeights; mainCapacity?: number; mainCoef?: number; expertCoef?: number },
): EvalStats {
  const V = opts.vocab.length;
  let loss = 0;
  let correct = 0;
  let top5 = 0;
  let n = 0;
  for (const lesson of lessons) {
    for (let index = Math.max(1, lesson.trainFrom); index < lesson.tokens.length; index++) {
      const target = opts.vocabIndex.get(lesson.tokens[index]);
      if (target === undefined) continue;
      const context = lesson.tokens.slice(Math.max(0, index - 40), index);
      const features = contextFeatures(context, lesson.condition, opts.expertId, false);
      const active = activate(weights, features, opts.capacity);
      const logits = forward(weights, active);
      const combined = new Map<number, number>();
      for (const [id, v] of logits) combined.set(id, (combined.get(id) ?? 0) * (opts.mainWeights ? opts.mainCoef ?? 0.5 : 1));
      if (opts.mainWeights) {
        const mainActive = activate(opts.mainWeights, features, opts.mainCapacity ?? MAIN_MICRO_CAPACITY);
        for (const [id, v] of forward(opts.mainWeights, mainActive)) {
          combined.set(id, (combined.get(id) ?? 0) + v * (opts.mainCoef ?? 0.5));
        }
      }
      let max = -Infinity;
      for (const [id, v] of combined) if (v > max) max = v;
      if (max < 0) max = 0;
      let denom = 0;
      for (let id = 0; id < V; id++) {
        const v = combined.get(id) ?? 0;
        denom += Math.exp(v - max);
      }
      const targetLogit = combined.get(target) ?? 0;
      const p = Math.exp(targetLogit - max) / denom;
      loss += -Math.log(Math.max(1e-12, p));
      let rank = 0;
      for (const [id, v] of combined) {
        if (id !== target && v > targetLogit) rank++;
      }
      if (rank === 0) correct++;
      if (rank < 5) top5++;
      n++;
    }
  }
  return {
    positions: n,
    lossNats: round(loss / Math.max(1, n), 4),
    bitsPerToken: round(loss / Math.max(1, n) / Math.LN2, 4),
    accuracy: round(correct / Math.max(1, n), 4),
    top5: round(top5 / Math.max(1, n), 4),
  };
}

export function evalGenerationLogits(
  lessons: Lesson[],
  opts: {
    mainWeights: SparseWeights;
    mainCapacity: number;
    expertWeights: SparseWeights;
    expertCapacity: number;
    expertId: string;
    vocab: string[];
    vocabIndex: Map<string, number>;
    mainCoef: number;
    expertCoef: number;
  },
): EvalStats {
  const V = opts.vocab.length;
  let loss = 0;
  let correct = 0;
  let top5 = 0;
  let n = 0;
  for (const lesson of lessons) {
    for (let index = Math.max(1, lesson.trainFrom); index < lesson.tokens.length; index++) {
      const target = opts.vocabIndex.get(lesson.tokens[index]);
      if (target === undefined) continue;
      const context = lesson.tokens.slice(Math.max(0, index - 40), index);
      const features = contextFeatures(context, lesson.condition, opts.expertId, false);
      const mainLogits = forward(opts.mainWeights, activate(opts.mainWeights, features, opts.mainCapacity));
      const expLogits = forward(opts.expertWeights, activate(opts.expertWeights, features, opts.expertCapacity));
      const combined = new Map<number, number>();
      for (const [id, v] of mainLogits) combined.set(id, (combined.get(id) ?? 0) + v * opts.mainCoef);
      for (const [id, v] of expLogits) combined.set(id, (combined.get(id) ?? 0) + v * opts.expertCoef);
      let max = -Infinity;
      for (const [id, v] of combined) if (v > max) max = v;
      if (max < 0) max = 0;
      let denom = 0;
      for (let id = 0; id < V; id++) denom += Math.exp((combined.get(id) ?? 0) - max);
      const targetLogit = combined.get(target) ?? 0;
      loss += -Math.log(Math.max(1e-12, Math.exp(targetLogit - max) / denom));
      let rank = 0;
      for (const [id, v] of combined) if (id !== target && v > targetLogit) rank++;
      if (rank === 0) correct++;
      if (rank < 5) top5++;
      n++;
    }
  }
  return {
    positions: n,
    lossNats: round(loss / Math.max(1, n), 4),
    bitsPerToken: round(loss / Math.max(1, n) / Math.LN2, 4),
    accuracy: round(correct / Math.max(1, n), 4),
    top5: round(top5 / Math.max(1, n), 4),
  };
}

// ---------------------------------------------------------------------------
// Entraîneur paramétrable pour les ablations (copie de trainWeights)
// ---------------------------------------------------------------------------

export type TrainConfig = {
  epochs: number;
  learningRate: number;
  capacity: number;
  expertId: string | null;
  vocabIndex: Map<string, number>;
  vocabSize: number;
  seed?: number;
  shuffle?: boolean;
  sampledSoftmax?: boolean;
  updateGainBias?: boolean;
  useTanh?: boolean;
  negativeHard?: number;
  negativeRandom?: number;
};

export function activateCfg(weights: SparseWeights, features: Feature[], capacity: number, createMissing: boolean, useTanh: boolean): ActiveNeuron[] {
  const byAddress = new Map<number, { x: number; labels: string[] }>();
  for (const f of features) {
    const address = hashString(f.key) % capacity;
    const cur = byAddress.get(address);
    if (cur) {
      cur.x += f.x;
      cur.labels.push(f.label);
    } else byAddress.set(address, { x: f.x, labels: [f.label] });
  }
  const active: ActiveNeuron[] = [];
  for (const [address, { x, labels }] of byAddress) {
    let neuron = weights[address];
    if (!neuron) {
      if (!createMissing) continue;
      neuron = [1, 0, {}];
      weights[address] = neuron;
    }
    const z = neuron[0] * x + neuron[1];
    active.push({ address, x, activation: useTanh ? Math.tanh(z) : z, labels });
  }
  return active;
}

export function trainConfigurable(weights: SparseWeights, lessons: Lesson[], opts: TrainConfig) {
  const rng = new Rng(opts.seed ?? 1234567);
  const positions: { lesson: Lesson; index: number }[] = [];
  for (const lesson of lessons) {
    for (let i = Math.max(1, lesson.trainFrom); i < lesson.tokens.length; i++) positions.push({ lesson, index: i });
  }
  if (!positions.length) return { tokens: 0, lossFirst: 0, lossLast: 0, updates: 0, steps: 0 };
  const shuffle = opts.shuffle ?? true;
  const sampled = opts.sampledSoftmax ?? true;
  const updateGB = opts.updateGainBias ?? true;
  const useTanh = opts.useTanh ?? true;
  const NEG_HARD = opts.negativeHard ?? 12;
  const NEG_RAND = opts.negativeRandom ?? 4;
  let lossFirst = 0;
  let lossLast = 0;
  let lossMeanAllEpochs = 0;
  let updates = 0;
  let steps = 0;
  const V = opts.vocabSize;
  const ALL = Array.from({ length: V }, (_, i) => i);
  for (let epoch = 0; epoch < opts.epochs; epoch++) {
    if (shuffle) {
      for (let i = positions.length - 1; i > 0; i--) {
        const j = rng.int(i + 1);
        [positions[i], positions[j]] = [positions[j], positions[i]];
      }
    }
    const lr = opts.learningRate / (1 + epoch * 0.4);
    let loss = 0;
    let lossEpoch = 0;
    for (const { lesson, index } of positions) {
      const target = opts.vocabIndex.get(lesson.tokens[index]);
      if (target === undefined) continue;
      const context = lesson.tokens.slice(Math.max(0, index - 40), index);
      const features = contextFeatures(context, lesson.condition, opts.expertId, false);
      const active = activateCfg(weights, features, opts.capacity, true, useTanh);
      const logits = forward(weights, active);
      let ids: number[];
      if (sampled) {
        const candidates = new Set<number>([target]);
        if (NEG_HARD > 0) {
          const hardest: [number, number][] = [];
          for (const entry of logits) {
            if (hardest.length < NEG_HARD) hardest.push(entry);
            else {
              let worst = 0;
              for (let i = 1; i < hardest.length; i++) if (hardest[i][1] < hardest[worst][1]) worst = i;
              if (entry[1] > hardest[worst][1]) hardest[worst] = entry;
            }
          }
          for (const [id] of hardest) candidates.add(id);
        }
        for (let i = 0; i < NEG_RAND; i++) {
          const id = SPECIALS.length + rng.int(Math.max(1, V - SPECIALS.length));
          if (id < V) candidates.add(id);
        }
        ids = [...candidates];
      } else {
        ids = ALL;
      }
      let max = -Infinity;
      for (const id of ids) {
        const v = logits.get(id) ?? 0;
        if (v > max) max = v;
      }
      if (max < 0) max = 0;
      let denom = 0;
      if (sampled) {
        for (const id of ids) denom += Math.exp((logits.get(id) ?? 0) - max);
      } else {
        for (let id = 0; id < V; id++) denom += Math.exp((logits.get(id) ?? 0) - max);
      }
      const pTarget = Math.exp((logits.get(target) ?? 0) - max) / denom;
      loss += -Math.log(Math.max(1e-9, pTarget));
      lossEpoch += -Math.log(Math.max(1e-9, pTarget));
      const prob = (id: number) => Math.exp((logits.get(id) ?? 0) - max) / denom;
      const grads = new Map<number, number>();
      if (sampled) for (const id of ids) grads.set(id, prob(id) - (id === target ? 1 : 0));
      else for (let id = 0; id < V; id++) grads.set(id, prob(id) - (id === target ? 1 : 0));
      for (const a of active) {
        const neuron = weights[a.address];
        if (!neuron) continue;
        const out = neuron[2];
        let dActivation = 0;
        if (sampled) {
          for (const [id, grad] of grads) dActivation += grad * (out[id] ?? 0);
          for (const [id, grad] of grads) {
            if (id !== target && out[id] === undefined) continue;
            if (Math.abs(grad) < 0.002 && id !== target) continue;
            const old = out[id] ?? 0;
            const next = old - lr * (grad * a.activation + 0.0004 * old);
            if (Math.abs(next) < 0.004 && id !== target) delete out[id];
            else out[id] = Math.max(-6, Math.min(6, next));
            updates++;
          }
        } else {
          for (const id in out) {
            const g = (grads.get(Number(id)) ?? 0) * out[id];
            dActivation += g;
          }
          if (out[target] === undefined) dActivation += 0;
          const idsToUpdate = new Set<number>(Object.keys(out).map(Number));
          idsToUpdate.add(target);
          for (const numId of idsToUpdate) {
            const grad = grads.get(numId) ?? 0;
            if (Math.abs(grad) < 0.002 && numId !== target) continue;
            const old = out[numId] ?? 0;
            const next = old - lr * (grad * a.activation + 0.0004 * old);
            if (Math.abs(next) < 0.004 && numId !== target) delete out[numId];
            else out[numId] = Math.max(-6, Math.min(6, next));
            updates++;
          }
        }
        if (updateGB) {
          const dz = useTanh ? dActivation * (1 - a.activation * a.activation) : dActivation;
          neuron[0] = Math.max(0.2, Math.min(2.5, neuron[0] - lr * 0.12 * dz * a.x));
          neuron[1] = Math.max(-1, Math.min(1, neuron[1] - lr * 0.12 * dz));
        }
      }
      steps++;
      void lossEpoch;
    }
    // Comme dans model.ts : la perte est cumulée sur toutes les époques puis
    // divisée par positions.length (et non par le nombre de pas).
    const mean = loss / Math.max(1, positions.length);
    if (epoch === 0) lossFirst = mean;
    lossLast = mean;
    void steps;
  }
  lossMeanAllEpochs = lossLast / Math.max(1, opts.epochs);
  return { tokens: positions.length, lossFirst, lossLast, lossMeanAllEpochs, updates, steps };
}

export { activate, cleanupWeights, contextFeatures, countWeights, encodeSignal, encodeWeighted, forward, generateToken, hashString, keywordsOf, cosine, normalize, updateCentroid, stableIdOf, trainWeights, Rng };

// ---------------------------------------------------------------------------
// Encodeur pseudo-aléatoire de dimension variable (pour l'ablation de l'encodeur)
// ---------------------------------------------------------------------------

export function tokenEmbeddingDim(token: string, dim: number): number[] {
  const rng = new Rng(hashString(token));
  const vec = new Array<number>(dim);
  let norm = 0;
  for (let i = 0; i < dim; i++) {
    vec[i] = rng.next() + rng.next() - 1;
    norm += vec[i] * vec[i];
  }
  norm = Math.sqrt(norm) || 1;
  for (let i = 0; i < dim; i++) vec[i] /= norm;
  return vec;
}

export function encodeSignalDim(tokens: string[], dim: number): number[] {
  const vec = new Array<number>(dim).fill(0);
  const recent = tokens.filter((t) => !SPECIALS.includes(t)).slice(-96);
  const add = (key: string, weight: number) => {
    const e = tokenEmbeddingDim(key, dim);
    for (let i = 0; i < dim; i++) vec[i] += e[i] * weight;
  };
  recent.forEach((tok, i) => {
    if (!/[a-zàâäéèêëîïôöùûüç0-9]/.test(tok)) return;
    const recency = 0.65 + 0.35 * (i / Math.max(1, recent.length - 1 || 1));
    add(stem(tok), (STOPWORDS_LOCAL.has(tok) ? 0.1 : 1) * recency);
  });
  for (let i = 0; i + 1 < recent.length; i++) {
    if (isContentTokenLocal(recent[i]) || isContentTokenLocal(recent[i + 1])) add(`~${stem(recent[i])} ${stem(recent[i + 1])}`, 0.4);
  }
  return normalize(vec);
}

export function encodeWeightedDim(parts: { tokens: string[]; weight: number }[], dim: number): number[] {
  const vec = new Array<number>(dim).fill(0);
  for (const part of parts) {
    const seen = new Map<string, number>();
    for (const tok of part.tokens) {
      if (!/[a-zàâäéèêëîïôöùûüç0-9]/.test(tok) || SPECIALS.includes(tok)) continue;
      seen.set(tok, (seen.get(tok) ?? 0) + 1);
    }
    for (const [tok, count] of seen) {
      const e = tokenEmbeddingDim(stem(tok), dim);
      const w = part.weight * (STOPWORDS_LOCAL.has(tok) ? 0.08 : 1) * Math.min(2, 0.7 + count * 0.3);
      for (let i = 0; i < dim; i++) vec[i] += e[i] * w;
    }
    for (let i = 0; i + 1 < part.tokens.length; i++) {
      if (isContentTokenLocal(part.tokens[i]) && isContentTokenLocal(part.tokens[i + 1])) {
        const e = tokenEmbeddingDim(`~${stem(part.tokens[i])} ${stem(part.tokens[i + 1])}`, dim);
        for (let j = 0; j < dim; j++) vec[j] += e[j] * part.weight * 0.3;
      }
    }
  }
  return normalize(vec);
}

const STOPWORDS_LOCAL = new Set(
  `le la les un une des du de d à au aux en et ou mais donc car ni que qui quoi dont où ce cet cette ces il elle ils elles on nous vous je tu me te se lui leur y est sont suis es sommes êtes être avoir ai as a avons avez ont faire fait pour par avec sans sur sous dans vers chez entre comme plus moins très trop peu aussi alors ainsi peut veux veut voudrais peux doit faut ça cela c n s l j m t qu ne pas jamais toujours déjà encore bien mal même tout tous toute toutes autre autres chaque aucun ma mon mes ta ton tes sa son ses notre nos votre vos si quand comment pourquoi quel quelle quels quelles combien est-ce`.split(/\s+/),
);
function isContentTokenLocal(tok: string): boolean {
  return tok.length > 1 && !STOPWORDS_LOCAL.has(tok) && !SPECIALS.includes(tok) && /[a-zàâäéèêëîïôöùûüç0-9]/.test(tok);
}

export function routeWithDim(prompt: string, metas: ExpertMeta[], prepared: PreparedExpert[], dim: number) {
  const tokens = tokenize(prompt);
  const signal = encodeSignalDim(tokens, dim);
  const keywords = keywordsOf(tokens);
  // Recalcule les centroïdes à la dimension demandée avec les mêmes parts que le seed.
  const centroids = new Map<string, number[]>();
  for (const p of prepared) {
    const c = encodeWeightedDim(
      [
        { tokens: tokenize(`${p.seed.name} ${p.seed.phrase}`), weight: 5 },
        { tokens: p.seed.keywords, weight: 4 },
        { tokens: tokenize(p.extraQuestions), weight: 2.5 },
        { tokens: tokenize(p.seed.specialty), weight: 1 },
        { tokens: tokenize(p.seed.knowledge), weight: 0.55 },
      ],
      dim,
    );
    centroids.set(p.stableId, c);
  }
  return route(prompt, metas, { centroidOverride: (m) => centroids.get(m.stableId) ?? m.centroid, signalOverride: signal });
}
