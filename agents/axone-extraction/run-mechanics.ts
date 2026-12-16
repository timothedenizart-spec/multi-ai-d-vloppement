/**
 * Étape 6 : ordonnanceur (formules exactes d'engine.ts, durées d'unités
 * mesurées réellement), coût par jeton épars vs dense.
 */
import fs from "node:fs";
import os from "node:os";
import {
  MAIN_MICRO_CAPACITY,
  activate,
  buildSeedCorpus,
  contextFeatures,
  encodeSignal,
  forward,
  fullCandidate,
  hashString,
  infer,
  keywordsOf,
  lightScore,
  round,
  route,
  tokenize,
  type ExpertMeta,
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
const snap = JSON.parse(fs.readFileSync("/tmp/axone_seed.json", "utf8")) as Snapshot;
const corpus = buildSeedCorpus();
const prepared = corpus.prepared.map((p) => {
  const e = snap.experts.find((x) => x.stableId === p.stableId)!;
  p.meta = e.meta;
  p.weights = e.weights as SeedResult["model"]["mainWeights"];
  return p;
});
const metas = prepared.map((p) => p.meta!);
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

// Copie exacte de benchmark() d'engine.ts.
function benchmark(): number {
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
  return opsPerMs;
}
const benchmarks = Array.from({ length: 5 }, () => benchmark());

// Copie exacte de measureCompute() sans la requête DB sur les jobs en cours (concurrent = 1).
function measureCompute() {
  const cores = Math.max(1, os.cpus().length);
  const load = os.loadavg()[0] ?? 0;
  const loadRatio = load / cores;
  const clamp = (n: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, n));
  const cpuAvailability = load === 0 ? 1 : clamp(1 - loadRatio * 0.75, 0.15, 1);
  const freeRatio = os.freemem() / Math.max(1, os.totalmem());
  const memoryFactor = clamp(freeRatio / 0.22, 0.35, 1);
  const concurrent = 1;
  const systemAvailability = clamp((cpuAvailability * memoryFactor) / concurrent, 0.04, 1);
  return {
    cores,
    load: round(load, 2),
    loadRatio: round(loadRatio, 3),
    cpuAvailability: round(cpuAvailability, 3),
    memoryFreeMb: Math.round(os.freemem() / 1048576),
    memoryTotalMb: Math.round(os.totalmem() / 1048576),
    memoryFactor: round(memoryFactor, 3),
    concurrentJobs: concurrent,
    systemAvailability: round(systemAvailability, 3),
    benchmarkOpsPerMs: benchmarks[benchmarks.length - 1],
    platform: `${os.platform()} ${os.arch()}`,
    cpuModel: os.cpus()[0]?.model ?? "inconnu",
  };
}
const compute = measureCompute();

// Durées réelles des unités (moyennes sur répétitions).
const prompt = "Explique la photosynthèse.";
const tokens = tokenize(prompt);
let t0 = performance.now();
for (let i = 0; i < 200; i++) {
  encodeSignal(tokens);
  keywordsOf(tokens);
}
const encodeMs = (performance.now() - t0) / 200;
t0 = performance.now();
for (let i = 0; i < 200; i++) {
  const signal = encodeSignal(tokens);
  const keywords = keywordsOf(tokens);
  for (const m of metas) lightScore(signal, keywords, m);
}
const selectionMs = (performance.now() - t0) / 200;
t0 = performance.now();
for (let i = 0; i < 20; i++) route(prompt, metas, { candidateLimit: 50 });
const routeTotalMs = (performance.now() - t0) / 20;
const reconnaissanceMs = Math.max(0.005, routeTotalMs - encodeMs - selectionMs);
const signal = encodeSignal(tokens);
const keywords = keywordsOf(tokens);
t0 = performance.now();
for (let i = 0; i < 5000; i++) fullCandidate(signal, keywords, metas[i % metas.length], "T");
const candidateMs = (performance.now() - t0) / 5000;
void reconnaissanceMs;

const inf = infer(prompt, seed, { maxTokens: 64, temperature: 0.6, candidateLimit: 50 });
const tokenDurations = inf.decisions.map((d) => d.durationMs);
const meanTokenMs = tokenDurations.reduce((a, b) => a + b, 0) / tokenDurations.length;
const generationMs = tokenDurations.reduce((a, b) => a + b, 0);
const evaluationMs = 0.02;

// Simulation exacte de la boucle de paquets de runNextPacket avec les durées mesurées.
type Unit = { phase: string; label: string; ms: number };
function buildUnits(): Unit[] {
  const units: Unit[] = [];
  units.push({ phase: "signal", label: "encodage", ms: encodeMs });
  units.push({ phase: "signal", label: "selection", ms: selectionMs });
  units.push({ phase: "signal", label: "reconnaissance", ms: reconnaissanceMs });
  for (let i = 0; i < 50; i++) units.push({ phase: "voisinage", label: `candidat ${i + 1}`, ms: candidateMs });
  inf.decisions.forEach((_, i) => units.push({ phase: "generation", label: `jeton ${i + 1}`, ms: tokenDurations[i] }));
  // Le jeton <fin> a été exécuté aussi (unité supplémentaire) ; les unités restantes sont ignorées (pruneGeneration).
  units.push({ phase: "generation", label: "jeton <fin>", ms: meanTokenMs });
  units.push({ phase: "evaluation", label: "evaluation", ms: evaluationMs });
  return units;
}
const units = buildUnits();
const phaseOrder = ["signal", "voisinage", "generation", "evaluation"];

function simulate(powerPercent: number) {
  const powerCap = powerPercent / 100;
  const effectivePower = Math.max(0.02, Math.min(1, powerCap * compute.systemAvailability));
  const budgetMs = round(3 + 17 * effectivePower, 2);
  const duty = Math.max(0.05, Math.min(1, powerCap * (0.5 + 0.5 * compute.cpuAvailability)));
  const done = new Set<number>();
  let packets = 0;
  let computeTotal = 0;
  let cooldownTotal = 0;
  let packetIndex = 0;
  const packetsDetail: { phase: string; units: number; computeMs: number; cooldownMs: number; budgetMs: number }[] = [];
  for (const phase of phaseOrder) {
    const phaseUnits = units.map((u, i) => ({ u, i })).filter((x) => x.u.phase === phase);
    let cursor = 0;
    while (cursor < phaseUnits.length) {
      packets++;
      packetIndex++;
      let executed = 0;
      let elapsed = 0;
      while (cursor < phaseUnits.length) {
        if (executed > 0 && elapsed >= budgetMs) break;
        const unit = phaseUnits[cursor].u;
        elapsed += unit.ms;
        done.add(phaseUnits[cursor].i);
        cursor++;
        executed++;
      }
      const computeMs = round(elapsed, 3);
      const cooldownMs = duty >= 0.985 ? 0 : round(computeMs * (1 / duty - 1), 1);
      computeTotal += computeMs;
      cooldownTotal += cooldownMs;
      packetsDetail.push({ phase, units: executed, computeMs, cooldownMs, budgetMs });
    }
  }
  return {
    powerPercent,
    effectivePower: round(effectivePower, 3),
    budgetMs,
    duty: round(duty, 3),
    packets,
    computeMsTotal: round(computeTotal, 2),
    cooldownMsTotal: round(cooldownTotal, 2),
    wallMsWithCooldown: round(computeTotal + cooldownTotal, 2),
    cooldownOverheadRatio: round(cooldownTotal / Math.max(0.001, computeTotal), 3),
    packetsDetail,
  };
}
const monolithicMs = round(encodeMs + selectionMs + reconnaissanceMs + 50 * candidateMs + generationMs + meanTokenMs + evaluationMs, 2);
const scheduler70 = simulate(70);
const scheduler100 = simulate(100);

// Coût épars vs dense par jeton (à l'inférence) et par pas (à l'entraînement).
const seedStats = JSON.parse(fs.readFileSync(new URL("./mesures/seed.json", import.meta.url), "utf8"));
const baselines = JSON.parse(fs.readFileSync(new URL("./mesures/baselines.json", import.meta.url), "utf8"));
const expertOutDeg = seedStats.seedRun.expertSynapsesTotal / seedStats.seedRun.expertActiveMicroTotal;
const mainOutDeg = seedStats.seedRun.mainSynapses / seedStats.seedRun.mainActiveMicro;
const meanMainActive = inf.meanMainActive;
const meanExpertActive = inf.meanExpertActive;
const sparseSynapseReadsPerToken = round(meanMainActive * mainOutDeg + meanExpertActive * expertOutDeg, 1);
// Un modèle dense haché doit parcourir ses D dimensions actives pour chaque jeton du vocabulaire.
let featureCount = 0;
let positions = 0;
const buckets512 = new Set<string>();
for (const p of prepared.slice(0, 12)) {
  for (const l of p.lessons) {
    for (let i = Math.max(1, l.trainFrom); i < l.tokens.length; i++) {
      const ctx = l.tokens.slice(Math.max(0, i - 40), i);
      const fs = contextFeatures(ctx, l.condition, p.stableId, false);
      featureCount += fs.length;
      positions++;
      for (const f of fs) buckets512.add(String(hashString(f.key) % 512));
    }
  }
}
const meanFeaturesPerPosition = round(featureCount / positions, 1);
const vocabSize = snap.vocab.length;
const denseOutputOpsPerToken = round(meanFeaturesPerPosition * vocabSize, 0);
void activate;
void forward;
void MAIN_MICRO_CAPACITY;

const out = {
  generatedAt: new Date().toISOString(),
  machine: compute,
  benchmarksOpsPerMs: benchmarks,
  unitTimings: {
    encodeMs: round(encodeMs, 4),
    selectionMs: round(selectionMs, 4),
    reconnaissanceMs: round(reconnaissanceMs, 4),
    candidateMs: round(candidateMs, 5),
    meanTokenMs: round(meanTokenMs, 3),
    generationMs: round(generationMs, 2),
    generatedTokens: inf.decisions.length + 1,
    evaluationMs,
    monolithicInferenceMs: monolithicMs,
    note: "durées mesurées en mémoire sur le vrai code ; la persistance PostgreSQL par paquet n'est pas incluse",
  },
  scheduler: {
    engineSource: "formules copiées de engine.ts (runNextPacket) : budgetMs=3+17*effectivePower, cooldown=duty>=0.985?0:computeMs*(1/duty-1), barrière de phase",
    job: { prompt, maxTokens: 64, candidateLimit: 50, totalUnitsPlanned: 3 + 50 + 64 + 1, executedUnits: units.length },
    power70: scheduler70,
    power100: scheduler100,
  },
  sparseVsDense: {
    expertMicroMean: seedStats.seedRun.expertActiveMicroMean,
    expertAvgOutDegree: round(expertOutDeg, 2),
    mainMicroActive: seedStats.seedRun.mainActiveMicro,
    mainAvgOutDegree: round(mainOutDeg, 2),
    meanActiveMicroPerToken: round(meanMainActive + meanExpertActive, 1),
    sparseSynapseReadsPerToken,
    denseActiveBucketsPerPosition: meanFeaturesPerPosition,
    vocabSize,
    denseOutputOpsPerToken,
    sparseOverDenseOutputOpsRatio: round(denseOutputOpsPerToken / Math.max(1, sparseSynapseReadsPerToken), 1),
    axoneMeanExpertSynapseUpdatesPerStep: baselines.axoneSplit.meanExpertSynapseUpdatesPerStep,
    densMeanWeightUpdatesPerStep: baselines.dense.meanWeightUpdatesPerStep,
    axoneMaterializedParamsFull: seedStats.seedRun.materializedParams,
    nominalAddressSlots: seedStats.seedRun.nominalAddressSlots,
    materializedShareOfNominal: seedStats.seedRun.materializedShareOfNominal,
  },
};
fs.writeFileSync(new URL("./mesures/mechanics.json", import.meta.url), JSON.stringify(out, null, 2));
console.log("Machine:", JSON.stringify(compute));
console.log("Durées:", JSON.stringify(out.unitTimings));
console.log(`Ordonnanceur 70%: ${scheduler70.packets} paquets, calcul=${scheduler70.computeMsTotal}ms, cooldown=${scheduler70.cooldownMsTotal}ms, total=${scheduler70.wallMsWithCooldown}ms (monolithique ${monolithicMs}ms)`);
console.log(`Ordonnanceur 100%: ${scheduler100.packets} paquets, calcul=${scheduler100.computeMsTotal}ms, cooldown=${scheduler100.cooldownMsTotal}ms, total=${scheduler100.wallMsWithCooldown}ms`);
console.log("Épars vs dense:", JSON.stringify(out.sparseVsDense));
void buckets512;
