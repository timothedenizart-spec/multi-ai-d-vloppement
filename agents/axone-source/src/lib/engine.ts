import os from "node:os";
import { and, asc, desc, eq, sql } from "drizzle-orm";
import { db } from "../db";
import {
  computePackets,
  documents,
  expertVersions,
  experts,
  inferenceJobs,
  modelState,
  trainingSessions,
  workUnits,
} from "../db/schema";
import {
  EXPERT_MICRO_CAPACITY,
  FUNCTION_INFO,
  MAIN_MICRO_CAPACITY,
  Rng,
  SPECIALS,
  cleanupWeights,
  cosine,
  countWeights,
  detokenize,
  encodeSignal,
  encodeWeighted,
  formatKey,
  generateToken,
  hashString,
  keywordsOf,
  sessionCodeOf,
  softmax,
  stableIdOf,
  stem,
  tokenize,
  trainWeights,
  updateCentroid,
  type Lesson,
  type SparseWeights,
  type TokenDecision,
} from "./model";
import { EXTRA_LESSONS, SEED_EXPERTS, lessonsFor } from "./corpus";

/**
 * Le moteur d'AXONE : initialisation par entraînement réel, routage, et
 * surtout l'ordonnanceur qui découpe chaque inférence en paquets de calcul.
 *
 * Principe de l'ordonnanceur
 * --------------------------
 * Une inférence n'est jamais une grosse fonction qu'on laisse tourner. À la
 * création du job, tout le travail est écrit en mémoire longue sous forme
 * d'unités atomiques (encoder, sélectionner, reconnaître, évaluer chacun
 * des candidats, générer chaque jeton, évaluer). L'ordonnanceur mesure
 * ensuite la puissance réellement disponible — charge du système, cœurs,
 * mémoire libre, débit étalonné de la machine, jobs concurrents et plafond
 * choisi par l'utilisateur — et n'exécute qu'un paquet dimensionné pour
 * cette puissance. Le reste attend en base, intact, jusqu'au paquet suivant.
 */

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
  createdAt: Date;
  updatedAt: Date;
};

type ModelCache = {
  vocab: string[];
  vocabIndex: Map<string, number>;
  frequencies: number[];
  mainWeights: SparseWeights;
  mainStats: { activeMicro: number; synapses: number };
  mainTrainedTokens: number;
  mainLoss: number;
  sessionCounter: number;
  expertCounters: Record<string, number>;
  computeProfile: Record<string, { unitsPerMs: number; samples: number }>;
  revision: number;
};

type GlobalCache = {
  model: ModelCache | null;
  metas: ExpertMeta[] | null;
  weights: Map<string, SparseWeights>;
  seeding: Promise<void> | null;
  running: Set<number>;
  benchmark: { at: number; opsPerMs: number } | null;
};

const globalForAxone = globalThis as typeof globalThis & { __axone?: GlobalCache };
const cache: GlobalCache =
  globalForAxone.__axone ??
  (globalForAxone.__axone = {
    model: null,
    metas: null,
    weights: new Map(),
    seeding: null,
    running: new Set(),
    benchmark: null,
  });

const round = (n: number, d = 4) => Math.round(n * 10 ** d) / 10 ** d;
const clamp = (n: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, n));

// ---------------------------------------------------------------------------
// Vocabulaire et leçons
// ---------------------------------------------------------------------------

function ensureVocab(model: { vocab: string[]; vocabIndex: Map<string, number>; frequencies: number[] }, tokens: string[], count = true) {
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

function qaLesson(question: string, answer: string, conditionExtra: string[] = []): Lesson {
  const q = tokenize(question);
  const a = tokenize(answer);
  return {
    tokens: ["<bos>", ...q, "<reponse>", ...a, "<fin>"],
    trainFrom: q.length + 2,
    condition: [...new Set([...keywordsOf(q), ...conditionExtra])].slice(0, 12),
  };
}

function textLessons(content: string, condition: string[]): Lesson[] {
  const tokens = tokenize(content);
  const lessons: Lesson[] = [];
  for (let i = 0; i < tokens.length; i += 260) {
    const chunk = tokens.slice(i, i + 300);
    lessons.push({ tokens: ["<bos>", ...chunk, "<fin>"], trainFrom: 1, condition });
  }
  return lessons;
}

// ---------------------------------------------------------------------------
// Initialisation : le modèle s'entraîne pour de vrai, une seule fois
// ---------------------------------------------------------------------------

async function seed() {
  const vocab = [...SPECIALS];
  const model = {
    vocab,
    vocabIndex: new Map(vocab.map((v, i) => [v, i])),
    frequencies: SPECIALS.map(() => 0),
  };
  const counters: Record<string, number> = {};
  const prepared = SEED_EXPERTS.map((e) => {
    counters[e.code] = (counters[e.code] ?? 0) + 1;
    const stableId = stableIdOf(e.code, counters[e.code]);
    const lessons = lessonsFor(e).map((l) =>
      l.question ? qaLesson(l.question, l.answer, l.condition) : textLessons(l.answer, l.condition)[0],
    );
    for (const lesson of lessons) ensureVocab(model, lesson.tokens.filter((t) => !SPECIALS.includes(t)));
    return { seed: e, stableId, lessons, number: counters[e.code] };
  });

  const sessionCode = sessionCodeOf(1);
  const modified = prepared.length;
  const mainWeights: SparseWeights = {};
  let mainTokens = 0;
  let lossBefore = 0;
  let lossAfter = 0;
  let tokenTotal = 0;
  const rows: (typeof experts.$inferInsert)[] = [];
  const versionRows: (typeof expertVersions.$inferInsert)[] = [];

  for (const item of prepared) {
    const weights: SparseWeights = {};
    const result = trainWeights(weights, item.lessons, {
      epochs: 4,
      learningRate: 0.35,
      capacity: EXPERT_MICRO_CAPACITY,
      expertId: item.stableId,
      vocabIndex: model.vocabIndex,
      vocabSize: model.vocab.length,
      seed: hashString(item.stableId),
    });
    const stats = cleanupWeights(weights);
    // Le réseau principal apprend tout le corpus, mais avec l'identifiant de
    // l'expert en entrée : c'est son interface avec les macro-neurones.
    const mainResult = trainWeights(mainWeights, item.lessons, {
      epochs: 2,
      learningRate: 0.28,
      capacity: MAIN_MICRO_CAPACITY,
      expertId: item.stableId,
      vocabIndex: model.vocabIndex,
      vocabSize: model.vocab.length,
      seed: 987654,
    });
    mainTokens += mainResult.tokens;
    lossBefore += result.lossFirst * result.tokens;
    lossAfter += result.lossLast * result.tokens;
    tokenTotal += result.tokens;

    const extraQuestions = (EXTRA_LESSONS[item.seed.name] ?? []).map(([q]) => q).join(" ");
    const centroid = encodeWeighted([
      { tokens: tokenize(`${item.seed.name} ${item.seed.phrase}`), weight: 5 },
      { tokens: item.seed.keywords, weight: 4 },
      { tokens: tokenize(extraQuestions), weight: 2.5 },
      { tokens: tokenize(item.seed.specialty), weight: 1 },
      { tokens: tokenize(item.seed.knowledge), weight: 0.55 },
    ]).map((v) => round(v, 6));
    const key = formatKey(item.stableId, 0, sessionCode, modified);
    rows.push({
      stableId: item.stableId,
      functionCode: item.seed.code,
      number: item.number,
      name: item.seed.name,
      specialty: item.seed.specialty,
      keywords: item.seed.keywords,
      currentKey: key,
      version: 0,
      centroid,
      weights,
      microCapacity: EXPERT_MICRO_CAPACITY,
      activeMicro: stats.activeMicro,
      synapses: stats.synapses,
      trainedTokens: result.tokens,
      documentsCount: 1,
      lastLoss: round(result.lossLast),
    });
    versionRows.push({
      stableId: item.stableId,
      key,
      version: 0,
      sessionCode,
      modifiedCount: modified,
      note: "Naissance de l'expert pendant l'entraînement initial du corpus.",
      weights,
      centroid,
      activeMicro: stats.activeMicro,
      synapses: stats.synapses,
      loss: round(result.lossLast),
    });
  }

  const mainStats = cleanupWeights(mainWeights);
  await db.insert(modelState).values({
    id: 1,
    vocab: model.vocab,
    tokenFrequencies: model.frequencies,
    mainWeights,
    mainTrainedTokens: mainTokens,
    mainLoss: round(lossAfter / Math.max(1, tokenTotal)),
    sessionCounter: 1,
    expertCounters: counters,
    computeProfile: {},
    revision: 1,
  });
  // Insertions par lots : les poids pèsent leur poids, justement.
  for (let i = 0; i < rows.length; i += 8) await db.insert(experts).values(rows.slice(i, i + 8));
  for (let i = 0; i < versionRows.length; i += 8) await db.insert(expertVersions).values(versionRows.slice(i, i + 8));
  await db.insert(documents).values(
    prepared.map((p) => ({
      title: `Corpus initial — ${p.seed.name}`,
      stableId: p.stableId,
      content: `${p.seed.specialty} ${p.seed.knowledge}`,
      source: "corpus initial",
      tokenCount: tokenize(p.seed.knowledge).length,
      sessionCode,
    })),
  );
  await db.insert(trainingSessions).values({
    code: sessionCode,
    kind: "initialisation",
    modifiedCount: modified,
    expertIds: rows.map((r) => r.stableId),
    keys: rows.map((r) => r.currentKey),
    epochs: 4,
    tokens: tokenTotal,
    lossBefore: round(lossBefore / Math.max(1, tokenTotal)),
    lossAfter: round(lossAfter / Math.max(1, tokenTotal)),
    note: `Entraînement initial : ${modified} macro-neurones créés en v00, ${mainStats.activeMicro.toLocaleString("fr-FR")} micro-neurones du réseau principal matérialisés.`,
  });
}

export async function ensureModel(): Promise<ModelCache> {
  const [existing] = await db.select({ revision: modelState.revision }).from(modelState).where(eq(modelState.id, 1));
  if (!existing) {
    cache.seeding ??= seed().finally(() => (cache.seeding = null));
    await cache.seeding;
  } else if (cache.model && cache.model.revision !== existing.revision) {
    cache.model = null;
    cache.metas = null;
    cache.weights.clear();
  }
  if (!cache.model) {
    const [row] = await db.select().from(modelState).where(eq(modelState.id, 1));
    if (!row) throw new Error("Le modèle n'a pas pu être initialisé.");
    cache.model = {
      vocab: row.vocab,
      vocabIndex: new Map(row.vocab.map((v, i) => [v, i])),
      frequencies: row.tokenFrequencies,
      mainWeights: row.mainWeights as SparseWeights,
      mainStats: countWeights(row.mainWeights as SparseWeights),
      mainTrainedTokens: row.mainTrainedTokens,
      mainLoss: row.mainLoss,
      sessionCounter: row.sessionCounter,
      expertCounters: row.expertCounters,
      computeProfile: row.computeProfile ?? {},
      revision: row.revision,
    };
  }
  return cache.model;
}

export async function getMetas(force = false): Promise<ExpertMeta[]> {
  await ensureModel();
  if (cache.metas && !force) return cache.metas;
  const rows = await db
    .select({
      stableId: experts.stableId,
      functionCode: experts.functionCode,
      number: experts.number,
      name: experts.name,
      specialty: experts.specialty,
      keywords: experts.keywords,
      currentKey: experts.currentKey,
      version: experts.version,
      centroid: experts.centroid,
      microCapacity: experts.microCapacity,
      activeMicro: experts.activeMicro,
      synapses: experts.synapses,
      trainedTokens: experts.trainedTokens,
      documentsCount: experts.documentsCount,
      uses: experts.uses,
      successes: experts.successes,
      feedbackCount: experts.feedbackCount,
      totalLatencyMs: experts.totalLatencyMs,
      lastLoss: experts.lastLoss,
      createdAt: experts.createdAt,
      updatedAt: experts.updatedAt,
    })
    .from(experts)
    .orderBy(asc(experts.functionCode), asc(experts.number));
  cache.metas = rows as ExpertMeta[];
  return cache.metas;
}

async function getWeights(stableId: string): Promise<SparseWeights> {
  const hit = cache.weights.get(stableId);
  if (hit) return hit;
  const [row] = await db.select({ weights: experts.weights }).from(experts).where(eq(experts.stableId, stableId));
  if (!row) throw new Error(`Expert ${stableId} introuvable.`);
  const weights = row.weights as SparseWeights;
  cache.weights.set(stableId, weights);
  return weights;
}

export function publicMeta(m: ExpertMeta) {
  const { centroid, ...rest } = m;
  void centroid;
  return {
    ...rest,
    createdAt: m.createdAt.toISOString(),
    updatedAt: m.updatedAt.toISOString(),
    averageLatencyMs: m.uses ? round(m.totalLatencyMs / m.uses, 1) : 0,
    performance: round((m.successes + 1) / (m.feedbackCount + 2), 3),
  };
}

// ---------------------------------------------------------------------------
// Puissance de calcul disponible : on mesure, on ne devine pas
// ---------------------------------------------------------------------------

function benchmark(): number {
  const now = Date.now();
  if (cache.benchmark && now - cache.benchmark.at < 4000) return cache.benchmark.opsPerMs;
  // Noyau représentatif du vrai travail : produits scalaires et tanh.
  const a = new Float64Array(256);
  const b = new Float64Array(256);
  for (let i = 0; i < 256; i++) {
    a[i] = Math.sin(i) * 0.5;
    b[i] = Math.cos(i * 1.7) * 0.5;
  }
  const rounds = 1400;
  let acc = 0;
  const start = performance.now();
  for (let r = 0; r < rounds; r++) {
    let dot = 0;
    for (let i = 0; i < 256; i++) dot += a[i] * b[i];
    acc += Math.tanh(dot + r * 0.000001);
  }
  const elapsed = Math.max(0.01, performance.now() - start);
  const opsPerMs = Math.round((rounds * 256) / elapsed);
  if (!Number.isFinite(acc)) throw new Error("Étalonnage impossible");
  cache.benchmark = { at: now, opsPerMs };
  return opsPerMs;
}

export async function measureCompute(excludeJobId?: number) {
  const cores = Math.max(1, os.cpus().length);
  const load = os.loadavg()[0] ?? 0;
  const loadRatio = load / cores;
  const cpuAvailability = load === 0 ? 1 : clamp(1 - loadRatio * 0.75, 0.15, 1);
  const freeRatio = os.freemem() / Math.max(1, os.totalmem());
  const memoryFactor = clamp(freeRatio / 0.22, 0.35, 1);
  const activeRows = await db
    .select({ id: inferenceJobs.id })
    .from(inferenceJobs)
    .where(eq(inferenceJobs.status, "en_cours"));
  const concurrent = Math.max(1, activeRows.filter((r) => r.id !== excludeJobId).length + 1);
  const systemAvailability = clamp((cpuAvailability * memoryFactor) / concurrent, 0.04, 1);
  return {
    cores,
    load: round(load, 2),
    loadRatio: round(loadRatio, 3),
    cpuAvailability: round(cpuAvailability, 3),
    memoryFreeMb: Math.round(os.freemem() / 1048576),
    memoryTotalMb: Math.round(os.totalmem() / 1048576),
    processMemoryMb: Math.round(process.memoryUsage().heapUsed / 1048576),
    memoryFactor: round(memoryFactor, 3),
    concurrentJobs: concurrent,
    systemAvailability: round(systemAvailability, 3),
    benchmarkOpsPerMs: benchmark(),
    platform: `${os.platform()} ${os.arch()}`,
    cpuModel: os.cpus()[0]?.model ?? "inconnu",
  };
}

// ---------------------------------------------------------------------------
// Routage : sélection, reconnaissance, puis voisinage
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

function lightScore(signal: number[], keywords: string[], meta: ExpertMeta) {
  const identity = new Set([...meta.keywords, ...tokenize(meta.name)].map(stem));
  const matched = keywords.filter((k) => identity.has(stem(k)));
  const cos = cosine(signal, meta.centroid);
  const keywordScore = Math.min(1, matched.length / Math.sqrt(Math.max(1, keywords.length)));
  return { cos, matched, keywordScore, base: 0.62 * cos + 0.38 * keywordScore };
}

function fullCandidate(
  signal: number[],
  keywords: string[],
  meta: ExpertMeta,
  family: string,
  loadByExpert: Map<string, number>,
): CandidateScore {
  const light = lightScore(signal, keywords, meta);
  // Performance bayésienne : un expert sans historique n'est ni récompensé ni puni.
  const performance = (meta.successes + 1) / (meta.feedbackCount + 2);
  const confidence = clamp((1 - Math.exp(-meta.trainedTokens / 2200)) * Math.exp(-meta.lastLoss * 0.35), 0, 1);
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

// ---------------------------------------------------------------------------
// Jobs et unités de travail
// ---------------------------------------------------------------------------

export type JobParams = {
  mode: "reponse" | "continuer";
  maxTokens: number;
  temperature: number;
  powerPercent: number;
  candidateLimit: number;
  priority: number;
  forcedExpertId: string | null;
};

type JobState = {
  rngState: number;
  tokens?: string[];
  signal?: number[];
  keywords?: string[];
  unknownTokens?: string[];
  family?: string;
  familyScores?: { code: string; label: string; score: number; bestExpertId: string }[];
  firstCandidate?: CandidateScore;
  anchor?: CandidateScore;
  candidateIds?: string[];
  scores?: CandidateScore[];
  ranked?: CandidateScore[];
  chosen?: { stableId: string; name: string; currentKey: string; weight: number; probability: number; score: number }[];
  routingNote?: string;
  fallback?: boolean;
  context?: string[];
  generated?: string[];
  decisions?: (TokenDecision & { index: number; durationMs: number })[];
  generationDone?: boolean;
  finishReason?: string;
  evaluation?: Record<string, unknown>;
  feedback?: { rating: string; at: string; note: string; sessionCode?: string; key?: string };
  computeMsTotal?: number;
};

export async function createJob(prompt: string, raw: Partial<JobParams>) {
  await ensureModel();
  const metas = await getMetas();
  const params: JobParams = {
    mode: raw.mode === "continuer" ? "continuer" : "reponse",
    maxTokens: clamp(Math.round(raw.maxTokens ?? 64), 8, 220),
    temperature: clamp(raw.temperature ?? 0.6, 0.15, 1.4),
    powerPercent: clamp(Math.round(raw.powerPercent ?? 70), 5, 100),
    candidateLimit: clamp(Math.round(raw.candidateLimit ?? 50), 3, 50),
    priority: clamp(Math.round(raw.priority ?? 5), 1, 9),
    forcedExpertId: raw.forcedExpertId && metas.some((m) => m.stableId === raw.forcedExpertId) ? raw.forcedExpertId : null,
  };
  const candidates = Math.min(params.candidateLimit, metas.length);
  const state: JobState = { rngState: hashString(`${prompt}:${Date.now()}:${Math.random()}`), computeMsTotal: 0 };
  const [job] = await db
    .insert(inferenceJobs)
    .values({
      prompt: prompt.trim(),
      mode: params.mode,
      status: "en_attente",
      priority: params.priority,
      params: params as unknown as Record<string, unknown>,
      state: state as unknown as Record<string, unknown>,
      totalUnits: 3 + candidates + params.maxTokens + 1,
    })
    .returning();

  const units: (typeof workUnits.$inferInsert)[] = [];
  let seq = 0;
  const add = (phase: string, kind: string, label: string, payload: Record<string, unknown> = {}) =>
    units.push({ jobId: job.id, seq: seq++, phase, kind, label, payload });
  add("signal", "encodage", "Encoder le signal textuel");
  add("signal", "selection", "Sélectionner la famille de tâche et un premier macro-neurone");
  add("signal", "reconnaissance", "Reconnaître la clé de l'expert et désigner le voisinage");
  for (let i = 0; i < candidates; i++) add("voisinage", "candidat", `Évaluer le candidat ${i + 1} du voisinage`, { index: i });
  for (let i = 0; i < params.maxTokens; i++) add("generation", "token", `Générer le jeton ${i + 1}`, { index: i });
  add("evaluation", "evaluation", "Évaluer le résultat et enregistrer l'apprentissage du routeur");
  await db.insert(workUnits).values(units);
  return job.id;
}

/** Exécute une unité. Purement en mémoire : la persistance se fait par paquet. */
function executeUnit(args: {
  kind: string;
  payload: Record<string, unknown>;
  state: JobState;
  params: JobParams;
  prompt: string;
  model: ModelCache;
  metas: ExpertMeta[];
  channels: { stableId: string; weights: SparseWeights; weight: number }[];
  loadByExpert: Map<string, number>;
  effects: { designateCandidates?: boolean; pruneGeneration?: boolean };
}): Record<string, unknown> {
  const { kind, payload, state, params, model, metas } = args;

  if (kind === "encodage") {
    const tokens = tokenize(args.prompt).slice(0, 400);
    state.tokens = tokens;
    state.signal = encodeSignal(tokens).map((v) => round(v, 6));
    state.keywords = keywordsOf(tokens);
    state.unknownTokens = [...new Set(tokens.filter((t) => !model.vocabIndex.has(t)))].slice(0, 20);
    state.context = params.mode === "reponse" ? ["<bos>", ...tokens, "<reponse>"] : ["<bos>", ...tokens];
    state.generated = [];
    state.decisions = [];
    return {
      jetons: tokens.length,
      dimensions: state.signal.length,
      motsCles: state.keywords,
      jetonsInconnus: state.unknownTokens,
      norme: round(Math.sqrt(state.signal.reduce((n, v) => n + v * v, 0))),
    };
  }

  if (kind === "selection") {
    const signal = state.signal ?? [];
    const keywords = state.keywords ?? [];
    const scored = metas.map((m) => ({ meta: m, ...lightScore(signal, keywords, m) }));
    const families = Object.keys(FUNCTION_INFO).map((code) => {
      const members = scored.filter((s) => s.meta.functionCode === code).sort((a, b) => b.base - a.base);
      const top = members[0]?.base ?? -1;
      const meanTop3 = members.slice(0, 3).reduce((n, s) => n + s.base, 0) / Math.max(1, Math.min(3, members.length));
      return {
        code,
        label: FUNCTION_INFO[code].label,
        score: round(0.72 * top + 0.28 * meanTop3),
        bestExpertId: members[0]?.meta.stableId ?? "",
      };
    });
    families.sort((a, b) => b.score - a.score);
    state.familyScores = families;
    state.family = families[0].code;
    // Un expert imposé court-circuite le choix de famille, pas le reste du parcours.
    const forced = params.forcedExpertId ? metas.find((m) => m.stableId === params.forcedExpertId) : undefined;
    if (forced) state.family = forced.functionCode;
    const first = forced ?? metas.find((m) => m.stableId === families[0].bestExpertId) ?? metas[0];
    state.firstCandidate = fullCandidate(signal, keywords, first, state.family, args.loadByExpert);
    return {
      famille: state.family,
      familles: families,
      premierMacroNeurone: first.stableId,
      nom: first.name,
      score: state.firstCandidate.score,
    };
  }

  if (kind === "reconnaissance") {
    const signal = state.signal ?? [];
    const keywords = state.keywords ?? [];
    const scored = metas.map((m) => ({ meta: m, ...lightScore(signal, keywords, m) })).sort((a, b) => b.base - a.base);
    const forced = params.forcedExpertId ? metas.find((m) => m.stableId === params.forcedExpertId) : undefined;
    const anchor = forced ?? scored[0].meta;
    state.anchor = fullCandidate(signal, keywords, anchor, state.family ?? anchor.functionCode, args.loadByExpert);
    const limit = Math.min(params.candidateLimit, metas.length);
    // Le voisinage : proches du signal, mais aussi proches de l'expert reconnu.
    const neighbourhood = metas
      .map((m) => {
        const light = scored.find((s) => s.meta.stableId === m.stableId);
        return { meta: m, proximity: 0.72 * (light?.base ?? 0) + 0.28 * cosine(anchor.centroid, m.centroid) };
      })
      .sort((a, b) => b.proximity - a.proximity)
      .slice(0, limit)
      .map((x) => x.meta.stableId);
    for (const id of [anchor.stableId, state.firstCandidate?.stableId]) {
      if (id && !neighbourhood.includes(id)) neighbourhood[neighbourhood.length - 1] = id;
    }
    state.candidateIds = [...new Set(neighbourhood)];
    state.scores = [];
    args.effects.designateCandidates = true;
    return {
      cleReconnue: anchor.currentKey,
      identiteStable: anchor.stableId,
      nom: anchor.name,
      cosinus: state.anchor.cosine,
      motsRencontres: state.anchor.matched,
      voisins: state.candidateIds.length,
      note: "Le routeur apprise l'identité stable ; la clé retrouve la version.",
    };
  }

  if (kind === "candidat") {
    const index = Number(payload.index ?? 0);
    const stableId = (payload.stableId as string) ?? state.candidateIds?.[index];
    const meta = metas.find((m) => m.stableId === stableId) ?? metas[index % metas.length];
    const candidate = fullCandidate(state.signal ?? [], state.keywords ?? [], meta, state.family ?? "T", args.loadByExpert);
    state.scores = [...(state.scores ?? []).filter((s) => s.stableId !== candidate.stableId), candidate];
    if (state.scores.length >= (state.candidateIds?.length ?? 0)) finalizeRouting(state, params, metas);
    return {
      expert: candidate.stableId,
      nom: candidate.name,
      score: candidate.score,
      cosinus: candidate.cosine,
      motsCles: candidate.matched,
      performance: candidate.performance,
      confiance: candidate.confidence,
    };
  }

  if (kind === "token") {
    if (state.generationDone) return { ignore: true };
    const rng = new Rng(state.rngState);
    const started = performance.now();
    const decision = generateToken({
      context: state.context ?? [],
      generated: state.generated ?? [],
      condition: state.keywords ?? [],
      vocab: model.vocab,
      frequencies: model.frequencies,
      mainWeights: model.mainWeights,
      experts: args.channels,
      temperature: params.temperature,
      maxTokens: params.maxTokens,
      rng,
    });
    state.rngState = rng.state;
    const index = state.decisions?.length ?? 0;
    if (decision.token === "<fin>") {
      state.generationDone = true;
      state.finishReason = "Le réseau a produit <fin> : il estime la réponse terminée.";
      args.effects.pruneGeneration = true;
      return { jeton: "<fin>", probabilite: decision.probability, microActives: decision.activatedMain + decision.activatedExpert };
    }
    state.generated = [...(state.generated ?? []), decision.token];
    state.context = [...(state.context ?? []), decision.token];
    state.decisions = [...(state.decisions ?? []), { ...decision, index, durationMs: round(performance.now() - started, 3) }];
    if (state.generated.length >= params.maxTokens) {
      state.generationDone = true;
      state.finishReason = `Plafond de ${params.maxTokens} jetons atteint.`;
    }
    return {
      jeton: decision.token,
      probabilite: decision.probability,
      microActives: decision.activatedMain + decision.activatedExpert,
      candidatsVocabulaire: decision.candidatesConsidered,
    };
  }

  // Évaluation : ce que le système apprend sur son propre routage.
  const decisions = state.decisions ?? [];
  const generated = state.generated ?? [];
  const meanProb = decisions.length ? decisions.reduce((n, d) => n + d.probability, 0) / decisions.length : 0;
  const perplexity = decisions.length
    ? Math.exp(decisions.reduce((n, d) => n - Math.log(Math.max(1e-6, d.probability)), 0) / decisions.length)
    : 0;
  const unique = new Set(generated).size;
  const expertShare = decisions.length
    ? decisions.reduce((n, d) => n + Math.abs(d.expertLogit) / Math.max(0.001, Math.abs(d.expertLogit) + Math.abs(d.mainLogit)), 0) / decisions.length
    : 0;
  state.evaluation = {
    jetons: generated.length,
    probabiliteMoyenne: round(meanProb, 3),
    perplexite: round(perplexity, 2),
    diversite: generated.length ? round(unique / generated.length, 3) : 0,
    partExpert: round(expertShare, 3),
    microNeuronesActivesParJeton: decisions.length
      ? round(decisions.reduce((n, d) => n + d.activatedMain + d.activatedExpert, 0) / decisions.length, 1)
      : 0,
    jetonsInconnusDansLeSignal: state.unknownTokens?.length ?? 0,
    confiance: round(clamp(meanProb * 1.15, 0, 1), 3),
    raison: state.finishReason ?? "",
  };
  return state.evaluation;
}

function finalizeRouting(state: JobState, params: JobParams, metas: ExpertMeta[]) {
  const ranked = [...(state.scores ?? [])].sort((a, b) => b.score - a.score);
  const probs = softmax(ranked.map((r) => r.score), 0.07);
  ranked.forEach((r, i) => (r.probability = round(probs[i], 4)));
  state.ranked = ranked;
  const top = ranked[0];

  if (params.forcedExpertId) {
    const meta = metas.find((m) => m.stableId === params.forcedExpertId);
    const found = ranked.find((r) => r.stableId === params.forcedExpertId);
    state.chosen = meta
      ? [{ stableId: meta.stableId, name: meta.name, currentKey: meta.currentKey, weight: 1, probability: found?.probability ?? 0, score: found?.score ?? 0 }]
      : [];
    state.routingNote = `Expert imposé par vous (${params.forcedExpertId}) : le voisinage a quand même été évalué pour comparaison.`;
    return;
  }

  if (!top || top.score < 0.1) {
    const generalist = metas.find((m) => m.stableId === "T-0001") ?? metas.find((m) => m.functionCode === "T") ?? metas[0];
    state.fallback = true;
    state.chosen = [
      { stableId: generalist.stableId, name: generalist.name, currentKey: generalist.currentKey, weight: 0.55, probability: top?.probability ?? 0, score: top?.score ?? 0 },
    ];
    state.routingNote = `Aucun voisin n'est assez fiable (meilleur score ${top?.score ?? 0}). Le système consulte le généraliste ${generalist.stableId} et laisse le réseau principal décider davantage. Entraînez un expert sur ce sujet pour changer cela.`;
    return;
  }

  const uncertain = (top.probability ?? 0) < 0.55;
  const selected = uncertain
    ? ranked.filter((r, i) => i === 0 || ((r.probability ?? 0) >= 0.1 && top.score - r.score < 0.12)).slice(0, 3)
    : [top];
  // Vote affûté : l'expert principal garde la main, les autres orientent.
  const total = selected.reduce((n, r) => n + (r.probability ?? 0.01) ** 2, 0);
  state.chosen = selected.map((r) => ({
    stableId: r.stableId,
    name: r.name,
    currentKey: r.currentKey,
    weight: round((r.probability ?? 0.01) ** 2 / total, 3),
    probability: r.probability ?? 0,
    score: r.score,
  }));
  state.routingNote = uncertain
    ? `Signal incertain : ${selected.length} experts travaillent ensemble, pondérés par la probabilité que le routeur leur accorde.`
    : `Signal net : seul ${top.stableId} est activé. Les ${ranked.length - 1} autres voisins ont été évalués sans exécuter leurs micro-neurones.`;
}

// ---------------------------------------------------------------------------
// L'ordonnanceur : un paquet à la fois, dimensionné à la machine
// ---------------------------------------------------------------------------

// Coût initial estimé en opérations étalons, avant que le profil appris ne prenne le relais.
const OPS_PER_UNIT: Record<string, number> = {
  signal: 45_000,
  voisinage: 1_600,
  generation: 28_000,
  evaluation: 9_000,
};

export async function runNextPacket(jobId: number) {
  const model = await ensureModel();
  if (cache.running.has(jobId)) return { status: "occupe" as const, retryAfterMs: 40 };
  const [job] = await db.select().from(inferenceJobs).where(eq(inferenceJobs.id, jobId));
  if (!job) throw new Error("Job introuvable.");
  if (["termine", "annule", "pause", "erreur"].includes(job.status)) return { status: job.status, retryAfterMs: 0 };
  if (job.nextAvailableAt && job.nextAvailableAt.getTime() > Date.now()) {
    return { status: "refroidissement" as const, retryAfterMs: job.nextAvailableAt.getTime() - Date.now() };
  }

  const params = job.params as unknown as JobParams;
  const state = job.state as unknown as JobState;
  const waiting = await db
    .select()
    .from(workUnits)
    .where(and(eq(workUnits.jobId, jobId), eq(workUnits.status, "en_attente")))
    .orderBy(asc(workUnits.seq));
  if (!waiting.length) {
    await db
      .update(inferenceJobs)
      .set({ status: "termine", completedAt: job.completedAt ?? new Date(), updatedAt: new Date() })
      .where(eq(inferenceJobs.id, jobId));
    return { status: "termine" as const, retryAfterMs: 0 };
  }

  cache.running.add(jobId);
  try {
    await db.update(inferenceJobs).set({ status: "en_cours", updatedAt: new Date() }).where(eq(inferenceJobs.id, jobId));
    const phase = waiting[0].phase;
    // Barrière de phase : un paquet ne mélange jamais le routage et la génération,
    // puisque la seconde dépend entièrement du résultat du premier.
    const phaseUnits = waiting.filter((u) => u.phase === phase);
    const compute = await measureCompute(jobId);
    const powerCap = params.powerPercent / 100;
    const effectivePower = clamp(powerCap * compute.systemAvailability, 0.02, 1);
    const budgetMs = round(3 + 17 * effectivePower, 2);

    const profile = model.computeProfile[phase];
    const predicted = clamp(
      Math.round(
        profile && profile.samples >= 1
          ? budgetMs * profile.unitsPerMs * (0.6 + 0.4 * compute.systemAvailability)
          : (budgetMs * compute.benchmarkOpsPerMs) / (OPS_PER_UNIT[phase] ?? 500_000),
      ),
      1,
      phaseUnits.length,
    );

    // Chargement hors quantum : les poids, eux, viennent de la mémoire longue
    // vers la mémoire de travail, et seul l'expert choisi est monté en RAM.
    const metas = phase === "generation" || phase === "evaluation" ? [] : await getMetas();
    const channels =
      phase === "generation"
        ? await Promise.all(
            (state.chosen ?? []).map(async (c) => ({ stableId: c.stableId, weights: await getWeights(c.stableId), weight: c.weight })),
          )
        : [];
    const loadByExpert = new Map<string, number>();
    if (phase === "voisinage" || phase === "signal") {
      const active = await db
        .select({ chosenExpertId: inferenceJobs.chosenExpertId })
        .from(inferenceJobs)
        .where(eq(inferenceJobs.status, "en_cours"));
      for (const row of active) if (row.chosenExpertId) loadByExpert.set(row.chosenExpertId, (loadByExpert.get(row.chosenExpertId) ?? 0) + 1);
    }

    const effects: { designateCandidates?: boolean; pruneGeneration?: boolean } = {};
    const executed: { unit: (typeof phaseUnits)[number]; result: Record<string, unknown>; durationMs: number }[] = [];
    const started = performance.now();
    let stoppedEarly = false;
    for (const unit of phaseUnits) {
      // Le budget est vérifié entre les unités : si la machine a ralenti,
      // le paquet rend la main et le reste attend en mémoire longue.
      if (executed.length && performance.now() - started >= budgetMs) {
        stoppedEarly = true;
        break;
      }
      const unitStart = performance.now();
      const result = executeUnit({
        kind: unit.kind,
        payload: unit.payload as Record<string, unknown>,
        state,
        params,
        prompt: job.prompt,
        model,
        metas,
        channels,
        loadByExpert,
        effects,
      });
      executed.push({ unit, result, durationMs: round(performance.now() - unitStart, 3) });
      if (effects.pruneGeneration) break;
    }
    const computeMs = round(Math.max(0.01, performance.now() - started), 3);
    state.computeMsTotal = round((state.computeMsTotal ?? 0) + computeMs, 3);

    // Cycle de travail : un plafond de puissance n'est réel que si le système
    // laisse aussi la machine respirer entre deux paquets.
    const duty = clamp(powerCap * (0.5 + 0.5 * compute.cpuAvailability), 0.05, 1);
    const cooldownMs = duty >= 0.985 ? 0 : round(computeMs * (1 / duty - 1), 1);

    const remainingInPhase = phaseUnits.length - executed.length;
    const reason = [
      profile ? `prévision apprise (${round(profile.unitsPerMs, 2)} unités/ms)` : "prévision par étalonnage de la machine",
      effects.pruneGeneration
        ? "le réseau a produit <fin> : les unités de génération restantes deviennent inutiles"
        : stoppedEarly
          ? `budget de ${budgetMs} ms atteint, ${remainingInPhase} unité(s) rendues à la mémoire longue`
          : remainingInPhase === 0
          ? "phase terminée avant l'épuisement du budget"
          : "paquet élargi : la machine allait plus vite que prévu",
      compute.concurrentJobs > 1 ? `puissance partagée entre ${compute.concurrentJobs} jobs` : "",
      cooldownMs ? `pause de ${cooldownMs} ms pour tenir le plafond de ${params.powerPercent} %` : "",
    ]
      .filter(Boolean)
      .join(" · ");

    const [packet] = await db
      .insert(computePackets)
      .values({
        jobId,
        number: job.packetCount + 1,
        phase,
        unitCount: executed.length,
        unitSeqs: executed.map((e) => e.unit.seq),
        unitLabels: executed.map((e) => e.unit.label).slice(0, 12),
        budgetMs,
        computeMs,
        cooldownMs,
        predictedUnits: predicted,
        availablePower: round(effectivePower, 3),
        benchmarkOpsPerMs: compute.benchmarkOpsPerMs,
        systemLoad: compute.load,
        cores: compute.cores,
        memoryMb: compute.processMemoryMb,
        reason,
      })
      .returning();

    for (const item of executed) {
      await db
        .update(workUnits)
        .set({ status: "termine", result: item.result, packetId: packet.id, durationMs: item.durationMs, updatedAt: new Date() })
        .where(eq(workUnits.id, item.unit.id));
    }

    if (effects.designateCandidates && state.candidateIds) {
      const metasById = new Map((await getMetas()).map((m) => [m.stableId, m]));
      const pending = waiting.filter((u) => u.phase === "voisinage");
      for (let i = 0; i < pending.length; i++) {
        const stableId = state.candidateIds[i];
        if (!stableId) {
          await db.update(workUnits).set({ status: "ignore", updatedAt: new Date() }).where(eq(workUnits.id, pending[i].id));
          continue;
        }
        const meta = metasById.get(stableId);
        await db
          .update(workUnits)
          .set({
            label: `Évaluer ${stableId} — ${meta?.name ?? ""}`,
            payload: { index: i, stableId },
            updatedAt: new Date(),
          })
          .where(eq(workUnits.id, pending[i].id));
      }
    }
    if (effects.pruneGeneration) {
      await db
        .update(workUnits)
        .set({ status: "ignore", updatedAt: new Date() })
        .where(and(eq(workUnits.jobId, jobId), eq(workUnits.phase, "generation"), eq(workUnits.status, "en_attente")));
    }

    const stillWaiting = await db
      .select({ n: sql<number>`count(*)::int` })
      .from(workUnits)
      .where(and(eq(workUnits.jobId, jobId), eq(workUnits.status, "en_attente")));
    const done = (stillWaiting[0]?.n ?? 0) === 0;

    // Le profil de débit s'apprend : le prochain paquet sera mieux dimensionné.
    const observed = executed.length / computeMs;
    const old = model.computeProfile[phase];
    model.computeProfile[phase] = old
      ? { unitsPerMs: round(old.unitsPerMs * 0.65 + observed * 0.35, 4), samples: old.samples + 1 }
      : { unitsPerMs: round(observed, 4), samples: 1 };
    await db.update(modelState).set({ computeProfile: model.computeProfile }).where(eq(modelState.id, 1));

    if (done && state.chosen?.length) {
      for (const chosen of state.chosen) {
        await db
          .update(experts)
          .set({
            uses: sql`${experts.uses} + 1`,
            totalLatencyMs: sql`${experts.totalLatencyMs} + ${state.computeMsTotal ?? computeMs}`,
            updatedAt: new Date(),
          })
          .where(eq(experts.stableId, chosen.stableId));
      }
      cache.metas = null;
    }

    await db
      .update(inferenceJobs)
      .set({
        status: done ? "termine" : "en_cours",
        state: state as unknown as Record<string, unknown>,
        result: detokenize(state.generated ?? []),
        doneUnits: done ? job.totalUnits : sql`${inferenceJobs.doneUnits} + ${executed.length}`,
        packetCount: job.packetCount + 1,
        chosenExpertId: state.chosen?.[0]?.stableId ?? job.chosenExpertId,
        nextAvailableAt: done || !cooldownMs ? null : new Date(Date.now() + cooldownMs),
        completedAt: done ? new Date() : null,
        updatedAt: new Date(),
      })
      .where(eq(inferenceJobs.id, jobId));

    return {
      status: done ? ("termine" as const) : ("en_cours" as const),
      retryAfterMs: done ? 0 : cooldownMs,
      packet: serializePacket(packet),
      waitingUnits: stillWaiting[0]?.n ?? 0,
      result: detokenize(state.generated ?? []),
      phase,
    };
  } catch (error) {
    await db
      .update(inferenceJobs)
      .set({ status: "erreur", error: error instanceof Error ? error.message : String(error), updatedAt: new Date() })
      .where(eq(inferenceJobs.id, jobId));
    throw error;
  } finally {
    cache.running.delete(jobId);
  }
}

function serializePacket(p: typeof computePackets.$inferSelect) {
  return { ...p, createdAt: p.createdAt.toISOString() };
}

// ---------------------------------------------------------------------------
// Entraînement versionné
// ---------------------------------------------------------------------------

export type TrainDocumentInput = {
  title: string;
  question?: string;
  content: string;
  target: string; // "auto" | stableId | "nouveau"
  functionCode?: string;
  name?: string;
  specialty?: string;
  keywords?: string[];
};

export async function trainSession(args: {
  documents: TrainDocumentInput[];
  epochs: number;
  learningRate?: number;
  kind?: string;
  note?: string;
  source?: string;
}) {
  const model = await ensureModel();
  const metas = await getMetas();
  const epochs = clamp(Math.round(args.epochs), 1, 12);
  const lr = args.learningRate ?? 0.35;
  const inputs = args.documents.filter((d) => d.content.trim().length >= 8).slice(0, 12);
  if (!inputs.length) throw new Error("Donnez au moins un document avec un peu de texte.");
  const totalChars = inputs.reduce((n, d) => n + d.content.length, 0);
  if (totalChars > 90_000) throw new Error("Session trop grosse pour un entraînement synchrone : 90 000 caractères maximum.");

  // 1) On décide d'abord de toutes les destinations. C'est indispensable :
  //    le suffixe modNN doit connaître le nombre total d'experts modifiés
  //    avant qu'on écrive la moindre clé.
  type Assignment = { input: TrainDocumentInput; stableId: string; isNew: boolean; routing?: { score: number; name: string }; newMeta?: ExpertMeta };
  const assignments: Assignment[] = [];
  const counters = { ...model.expertCounters };
  const newMetas: ExpertMeta[] = [];

  for (const input of inputs) {
    if (input.target === "nouveau") {
      const code = FUNCTION_INFO[input.functionCode ?? "T"] ? (input.functionCode as string) : "T";
      counters[code] = (counters[code] ?? 0) + 1;
      const stableId = stableIdOf(code, counters[code]);
      const name = input.name?.trim() || input.title.trim() || "Nouvel expert";
      const keywords = [...new Set([...(input.keywords ?? []).map((k) => k.toLowerCase()), ...keywordsOf(tokenize(`${name} ${input.content}`), 12)])].slice(0, 24);
      const meta: ExpertMeta = {
        stableId,
        functionCode: code,
        number: counters[code],
        name,
        specialty: input.specialty?.trim() || `Expert créé par l'utilisateur : ${name}.`,
        keywords,
        currentKey: "",
        version: 0,
        centroid: encodeWeighted([
          { tokens: tokenize(name), weight: 5 },
          { tokens: keywords, weight: 4 },
          { tokens: tokenize(input.content), weight: 0.6 },
        ]).map((v) => round(v, 6)),
        microCapacity: EXPERT_MICRO_CAPACITY,
        activeMicro: 0,
        synapses: 0,
        trainedTokens: 0,
        documentsCount: 0,
        uses: 0,
        successes: 0,
        feedbackCount: 0,
        totalLatencyMs: 0,
        lastLoss: 0,
        createdAt: new Date(),
        updatedAt: new Date(),
      };
      newMetas.push(meta);
      assignments.push({ input, stableId, isNew: true, newMeta: meta });
    } else if (input.target !== "auto" && metas.some((m) => m.stableId === input.target)) {
      assignments.push({ input, stableId: input.target, isNew: false });
    } else {
      const tokens = tokenize(`${input.title} ${input.question ?? ""} ${input.content.slice(0, 2500)}`);
      const signal = encodeSignal(tokens);
      const keywords = keywordsOf(tokens);
      const ranked = metas.map((m) => ({ meta: m, base: lightScore(signal, keywords, m).base })).sort((a, b) => b.base - a.base);
      assignments.push({
        input,
        stableId: ranked[0].meta.stableId,
        isNew: false,
        routing: { score: round(ranked[0].base), name: ranked[0].meta.name },
      });
    }
  }

  const modifiedIds = [...new Set(assignments.map((a) => a.stableId))];
  const modified = modifiedIds.length;
  const sessionCode = sessionCodeOf(model.sessionCounter + 1);

  // 2) Vocabulaire : un mot nouveau doit avoir un identifiant avant d'être appris.
  for (const a of assignments) {
    ensureVocab(model, tokenize(`${a.input.title} ${a.input.question ?? ""}`), false);
    ensureVocab(model, tokenize(a.input.content));
  }

  const keys: string[] = [];
  const details: Record<string, unknown>[] = [];
  let lossBefore = 0;
  let lossAfter = 0;
  let tokensTotal = 0;

  for (const stableId of modifiedIds) {
    const mine = assignments.filter((a) => a.stableId === stableId);
    const isNew = mine.some((a) => a.isNew);
    const meta = newMetas.find((m) => m.stableId === stableId) ?? metas.find((m) => m.stableId === stableId)!;
    const weights = isNew ? {} : await getWeights(stableId);
    const lessons: Lesson[] = [];
    for (const a of mine) {
      const condition = keywordsOf(tokenize(`${a.input.title} ${meta.name}`), 6);
      if (a.input.question?.trim()) lessons.push(qaLesson(a.input.question.trim(), a.input.content, condition));
      else {
        if (a.input.title.trim()) lessons.push(qaLesson(a.input.title.trim(), a.input.content, condition));
        lessons.push(...textLessons(a.input.content, [...new Set([...condition, ...keywordsOf(tokenize(a.input.content), 6)])].slice(0, 12)));
      }
    }
    const result = trainWeights(weights, lessons, {
      epochs,
      learningRate: lr,
      capacity: EXPERT_MICRO_CAPACITY,
      expertId: stableId,
      vocabIndex: model.vocabIndex,
      vocabSize: model.vocab.length,
      seed: hashString(`${stableId}:${sessionCode}`),
    });
    const stats = cleanupWeights(weights);
    const mainResult = trainWeights(model.mainWeights, lessons, {
      epochs: Math.max(1, Math.round(epochs / 2)),
      learningRate: lr * 0.8,
      capacity: MAIN_MICRO_CAPACITY,
      expertId: stableId,
      vocabIndex: model.vocabIndex,
      vocabSize: model.vocab.length,
      seed: hashString(`principal:${sessionCode}`),
    });
    model.mainTrainedTokens += mainResult.tokens;
    lossBefore += result.lossFirst * result.tokens;
    lossAfter += result.lossLast * result.tokens;
    tokensTotal += result.tokens;

    // La reconnaissance apprend aussi : le centroïde bouge et les mots du
    // document entrent dans l'identité de l'expert.
    let centroid = meta.centroid;
    let keywords = [...meta.keywords];
    for (const a of mine) {
      const tokens = tokenize(`${a.input.title} ${a.input.question ?? ""} ${a.input.content}`);
      centroid = updateCentroid(centroid, encodeSignal(tokens), clamp(0.08 + tokens.length / 4000, 0.08, 0.35));
      for (const k of keywordsOf(tokens, 14)) if (!keywords.includes(k)) keywords.push(k);
    }
    keywords = keywords.slice(0, 90);
    centroid = centroid.map((v) => round(v, 6));

    const version = isNew ? 0 : meta.version + 1;
    const key = formatKey(stableId, version, sessionCode, modified);
    keys.push(key);
    const values = {
      currentKey: key,
      version,
      centroid,
      weights,
      keywords,
      activeMicro: stats.activeMicro,
      synapses: stats.synapses,
      trainedTokens: meta.trainedTokens + result.tokens,
      documentsCount: meta.documentsCount + mine.length,
      lastLoss: round(result.lossLast),
      updatedAt: new Date(),
    };
    if (isNew) {
      await db.insert(experts).values({
        stableId,
        functionCode: meta.functionCode,
        number: meta.number,
        name: meta.name,
        specialty: meta.specialty,
        microCapacity: EXPERT_MICRO_CAPACITY,
        ...values,
      });
    } else {
      await db.update(experts).set(values).where(eq(experts.stableId, stableId));
    }
    cache.weights.set(stableId, weights);
    await db.insert(expertVersions).values({
      stableId,
      key,
      version,
      sessionCode,
      modifiedCount: modified,
      note: isNew
        ? `Création de l'expert et premier entraînement (${mine.length} document(s)).`
        : `${args.note ?? "Session d'entraînement validée"} — ${mine.length} document(s), ${epochs} époques.`,
      weights,
      centroid,
      activeMicro: stats.activeMicro,
      synapses: stats.synapses,
      loss: round(result.lossLast),
    });
    details.push({
      stableId,
      name: meta.name,
      key,
      previousKey: isNew ? null : meta.currentKey,
      isNew,
      documents: mine.length,
      tokens: result.tokens,
      updates: result.updates,
      lossFirst: round(result.lossFirst, 3),
      lossLast: round(result.lossLast, 3),
      activeMicro: stats.activeMicro,
      synapses: stats.synapses,
      routing: mine.find((a) => a.routing)?.routing ?? null,
    });
  }

  model.mainStats = cleanupWeights(model.mainWeights);
  model.sessionCounter += 1;
  model.expertCounters = counters;
  model.revision += 1;
  await db
    .update(modelState)
    .set({
      vocab: model.vocab,
      tokenFrequencies: model.frequencies,
      mainWeights: model.mainWeights,
      mainTrainedTokens: model.mainTrainedTokens,
      mainLoss: round(lossAfter / Math.max(1, tokensTotal)),
      sessionCounter: model.sessionCounter,
      expertCounters: counters,
      revision: model.revision,
      updatedAt: new Date(),
    })
    .where(eq(modelState.id, 1));
  await db.insert(documents).values(
    assignments.map((a) => ({
      title: a.input.title.trim() || a.input.question?.trim() || "Sans titre",
      stableId: a.stableId,
      content: a.input.question ? `Question : ${a.input.question}\n\n${a.input.content}` : a.input.content,
      source: args.source ?? "utilisateur",
      tokenCount: tokenize(a.input.content).length,
      sessionCode,
    })),
  );
  const [session] = await db
    .insert(trainingSessions)
    .values({
      code: sessionCode,
      kind: args.kind ?? "corpus",
      modifiedCount: modified,
      expertIds: modifiedIds,
      keys,
      epochs,
      tokens: tokensTotal,
      lossBefore: round(lossBefore / Math.max(1, tokensTotal), 3),
      lossAfter: round(lossAfter / Math.max(1, tokensTotal), 3),
      note: args.note ?? "",
    })
    .returning();
  cache.metas = null;
  return {
    session: { ...session, createdAt: session.createdAt.toISOString() },
    details,
    vocabulary: model.vocab.length,
  };
}

export async function applyFeedback(jobId: number, rating: "up" | "down", correction?: string) {
  await ensureModel();
  const [job] = await db.select().from(inferenceJobs).where(eq(inferenceJobs.id, jobId));
  if (!job) throw new Error("Job introuvable.");
  const state = job.state as unknown as JobState;
  if (state.feedback) throw new Error("Un retour a déjà été enregistré pour cette réponse.");
  const chosenId = state.chosen?.[0]?.stableId;
  if (!chosenId) throw new Error("Aucun expert ne peut être crédité pour cette réponse.");

  await db
    .update(experts)
    .set({
      feedbackCount: sql`${experts.feedbackCount} + 1`,
      successes: sql`${experts.successes} + ${rating === "up" && !correction ? 1 : 0}`,
      updatedAt: new Date(),
    })
    .where(eq(experts.stableId, chosenId));
  cache.metas = null;

  let trained: Awaited<ReturnType<typeof trainSession>> | null = null;
  let note = "";
  if (correction?.trim()) {
    trained = await trainSession({
      documents: [{ title: job.prompt.slice(0, 90), question: job.prompt, content: correction.trim(), target: chosenId }],
      epochs: 5,
      learningRate: 0.4,
      kind: "correction",
      note: "Correction humaine d'une réponse",
      source: "correction",
    });
    note = "Votre correction est devenue une session validée : l'expert a une nouvelle version et répondra autrement la prochaine fois.";
  } else if (rating === "up" && job.result.trim()) {
    trained = await trainSession({
      documents: [{ title: job.prompt.slice(0, 90), question: job.prompt, content: job.result, target: chosenId }],
      epochs: 2,
      learningRate: 0.16,
      kind: "renforcement",
      note: "Réponse approuvée par l'utilisateur",
      source: "renforcement",
    });
    note = "Réponse renforcée par une vraie passe de gradient, à faible taux d'apprentissage, et le routeur créditera cet expert sur les signaux voisins.";
  } else {
    note = "Retour négatif enregistré sur les performances du routeur. Sans correction, il n'y a rien de validé à apprendre, donc aucune version n'est créée.";
  }

  state.feedback = {
    rating: correction ? "correction" : rating,
    at: new Date().toISOString(),
    note,
    sessionCode: trained?.session.code,
    key: trained?.session.keys[0],
  };
  await db
    .update(inferenceJobs)
    .set({ state: state as unknown as Record<string, unknown>, updatedAt: new Date() })
    .where(eq(inferenceJobs.id, jobId));
  return { note, key: trained?.session.keys[0] ?? null, sessionCode: trained?.session.code ?? null, expertId: chosenId };
}

export async function rollbackExpert(stableId: string, versionId: number) {
  const model = await ensureModel();
  const [version] = await db.select().from(expertVersions).where(eq(expertVersions.id, versionId));
  const [expert] = await db.select().from(experts).where(eq(experts.stableId, stableId));
  if (!version || !expert || version.stableId !== stableId) throw new Error("Version introuvable.");
  const sessionCode = sessionCodeOf(model.sessionCounter + 1);
  const nextVersion = expert.version + 1;
  const key = formatKey(stableId, nextVersion, sessionCode, 1);
  // Un retour en arrière est lui-même une version : on n'efface jamais l'histoire.
  await db
    .update(experts)
    .set({
      currentKey: key,
      version: nextVersion,
      weights: version.weights,
      centroid: version.centroid,
      activeMicro: version.activeMicro,
      synapses: version.synapses,
      lastLoss: version.loss,
      updatedAt: new Date(),
    })
    .where(eq(experts.stableId, stableId));
  await db.insert(expertVersions).values({
    stableId,
    key,
    version: nextVersion,
    sessionCode,
    modifiedCount: 1,
    note: `Retour aux poids de ${version.key}.`,
    weights: version.weights,
    centroid: version.centroid,
    activeMicro: version.activeMicro,
    synapses: version.synapses,
    loss: version.loss,
  });
  model.sessionCounter += 1;
  model.revision += 1;
  await db
    .update(modelState)
    .set({ sessionCounter: model.sessionCounter, revision: model.revision, updatedAt: new Date() })
    .where(eq(modelState.id, 1));
  await db.insert(trainingSessions).values({
    code: sessionCode,
    kind: "restauration",
    modifiedCount: 1,
    expertIds: [stableId],
    keys: [key],
    epochs: 0,
    tokens: 0,
    note: `Restauration de ${version.key}`,
  });
  cache.metas = null;
  cache.weights.delete(stableId);
  return { key, restoredFrom: version.key };
}

// ---------------------------------------------------------------------------
// Lectures pour l'interface
// ---------------------------------------------------------------------------

export async function getState() {
  const model = await ensureModel();
  const metas = await getMetas();
  const [jobs, sessions, docs, waiting, packetRows] = await Promise.all([
    db.select().from(inferenceJobs).orderBy(desc(inferenceJobs.id)).limit(30),
    db.select().from(trainingSessions).orderBy(desc(trainingSessions.id)).limit(24),
    db.select().from(documents).orderBy(desc(documents.id)).limit(36),
    db.select({ n: sql<number>`count(*)::int` }).from(workUnits).where(eq(workUnits.status, "en_attente")),
    db.select({ n: sql<number>`count(*)::int`, ms: sql<number>`coalesce(sum(${computePackets.computeMs}),0)` }).from(computePackets),
  ]);
  return {
    model: {
      vocabulary: model.vocab.length,
      mainActiveMicro: model.mainStats.activeMicro,
      mainSynapses: model.mainStats.synapses,
      mainCapacity: MAIN_MICRO_CAPACITY,
      expertCapacity: EXPERT_MICRO_CAPACITY,
      mainTrainedTokens: model.mainTrainedTokens,
      mainLoss: model.mainLoss,
      sessionCounter: model.sessionCounter,
      revision: model.revision,
      computeProfile: model.computeProfile,
      embeddingDim: 256,
    },
    experts: metas.map(publicMeta),
    jobs: jobs.map((j) => ({
      id: j.id,
      prompt: j.prompt,
      mode: j.mode,
      status: j.status,
      priority: j.priority,
      params: j.params,
      result: j.result,
      totalUnits: j.totalUnits,
      doneUnits: j.doneUnits,
      packetCount: j.packetCount,
      chosenExpertId: j.chosenExpertId,
      error: j.error,
      createdAt: j.createdAt.toISOString(),
      completedAt: j.completedAt?.toISOString() ?? null,
    })),
    sessions: sessions.map((s) => ({ ...s, createdAt: s.createdAt.toISOString() })),
    documents: docs.map((d) => ({
      id: d.id,
      title: d.title,
      stableId: d.stableId,
      preview: d.content.slice(0, 240),
      source: d.source,
      tokenCount: d.tokenCount,
      sessionCode: d.sessionCode,
      createdAt: d.createdAt.toISOString(),
    })),
    queue: {
      waitingUnits: waiting[0]?.n ?? 0,
      packetsExecuted: packetRows[0]?.n ?? 0,
      computeMsTotal: round(Number(packetRows[0]?.ms ?? 0), 1),
    },
    compute: await measureCompute(),
  };
}

export async function getJobDetail(jobId: number) {
  await ensureModel();
  const [job] = await db.select().from(inferenceJobs).where(eq(inferenceJobs.id, jobId));
  if (!job) return null;
  const [units, packets] = await Promise.all([
    db.select().from(workUnits).where(eq(workUnits.jobId, jobId)).orderBy(asc(workUnits.seq)),
    db.select().from(computePackets).where(eq(computePackets.jobId, jobId)).orderBy(asc(computePackets.number)),
  ]);
  return {
    job: {
      id: job.id,
      prompt: job.prompt,
      mode: job.mode,
      status: job.status,
      priority: job.priority,
      params: job.params,
      state: job.state,
      result: job.result,
      error: job.error,
      totalUnits: job.totalUnits,
      doneUnits: job.doneUnits,
      packetCount: job.packetCount,
      chosenExpertId: job.chosenExpertId,
      nextAvailableAt: job.nextAvailableAt?.toISOString() ?? null,
      createdAt: job.createdAt.toISOString(),
      completedAt: job.completedAt?.toISOString() ?? null,
    },
    units: units.map((u) => ({
      id: u.id,
      seq: u.seq,
      phase: u.phase,
      kind: u.kind,
      label: u.label,
      status: u.status,
      packetId: u.packetId,
      durationMs: u.durationMs,
      result: u.result,
    })),
    packets: packets.map(serializePacket),
  };
}

export async function controlJob(jobId: number, action: string) {
  await ensureModel();
  if (action === "supprimer") {
    await db.delete(workUnits).where(eq(workUnits.jobId, jobId));
    await db.delete(computePackets).where(eq(computePackets.jobId, jobId));
    await db.delete(inferenceJobs).where(eq(inferenceJobs.id, jobId));
    return { deleted: true, status: "supprime" };
  }
  const status = action === "pause" ? "pause" : action === "reprendre" ? "en_attente" : action === "annuler" ? "annule" : null;
  if (!status) throw new Error("Action inconnue.");
  await db
    .update(inferenceJobs)
    .set({ status, nextAvailableAt: null, updatedAt: new Date() })
    .where(eq(inferenceJobs.id, jobId));
  return { deleted: false, status };
}

export async function getExpertDetail(stableId: string) {
  const model = await ensureModel();
  const metas = await getMetas();
  const meta = metas.find((m) => m.stableId === stableId);
  if (!meta) return null;
  const [versions, docs, weights] = await Promise.all([
    db
      .select({
        id: expertVersions.id,
        key: expertVersions.key,
        version: expertVersions.version,
        sessionCode: expertVersions.sessionCode,
        modifiedCount: expertVersions.modifiedCount,
        note: expertVersions.note,
        activeMicro: expertVersions.activeMicro,
        synapses: expertVersions.synapses,
        loss: expertVersions.loss,
        createdAt: expertVersions.createdAt,
      })
      .from(expertVersions)
      .where(eq(expertVersions.stableId, stableId))
      .orderBy(desc(expertVersions.version)),
    db.select().from(documents).where(eq(documents.stableId, stableId)).orderBy(desc(documents.id)).limit(20),
    getWeights(stableId),
  ]);
  // Un échantillon de vrais micro-neurones, avec leurs vraies synapses.
  const sample = Object.entries(weights)
    .map(([address, neuron]) => ({
      address: Number(address),
      gain: neuron[0],
      bias: neuron[1],
      synapses: Object.entries(neuron[2])
        .map(([id, weight]) => ({ token: model.vocab[Number(id)] ?? `#${id}`, weight }))
        .sort((a, b) => Math.abs(b.weight) - Math.abs(a.weight)),
    }))
    .sort((a, b) => b.synapses.length - a.synapses.length)
    .slice(0, 24)
    .map((n) => ({ ...n, synapseCount: n.synapses.length, synapses: n.synapses.slice(0, 8) }));
  return {
    expert: publicMeta(meta),
    versions: versions.map((v) => ({ ...v, createdAt: v.createdAt.toISOString() })),
    documents: docs.map((d) => ({ ...d, preview: d.content.slice(0, 400), createdAt: d.createdAt.toISOString(), content: undefined })),
    microSample: sample,
  };
}

export async function exportModel() {
  const model = await ensureModel();
  const rows = await db.select().from(experts);
  return {
    format: "axone-modele-v1",
    exportedAt: new Date().toISOString(),
    note: "Poids épars réels. Chaque micro-neurone est [gain, biais, {idDuJeton: poids}] et son adresse a été obtenue en hachant un trait du contexte.",
    vocab: model.vocab,
    frequencies: model.frequencies,
    main: { capacity: MAIN_MICRO_CAPACITY, weights: model.mainWeights },
    experts: rows.map((r) => ({
      stableId: r.stableId,
      key: r.currentKey,
      name: r.name,
      functionCode: r.functionCode,
      keywords: r.keywords,
      centroid: r.centroid,
      capacity: r.microCapacity,
      weights: r.weights,
    })),
  };
}

export async function resetModel() {
  await db.delete(workUnits);
  await db.delete(computePackets);
  await db.delete(inferenceJobs);
  await db.delete(documents);
  await db.delete(trainingSessions);
  await db.delete(expertVersions);
  await db.delete(experts);
  await db.delete(modelState);
  cache.model = null;
  cache.metas = null;
  cache.weights.clear();
  return { reset: true };
}
