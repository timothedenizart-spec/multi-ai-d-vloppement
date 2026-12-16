/**
 * Étape 1 : entraînement complet fidèle au seed() d'AXONE (72 experts + réseau
 * principal), statistiques du corpus et du modèle. Écrit un instantané dans
 * /tmp (hors livrable) pour les scripts suivants.
 */
import fs from "node:fs";
import os from "node:os";
import { buildSeedCorpus, countWeights, hashString, round, trainSeed, trainWeights, trainConfigurable } from "./axone-harness";
import { SPECIALS, tokenize } from "../axone-source/src/lib/model";

const corpus = buildSeedCorpus();
const familyCounts: Record<string, number> = {};
for (const p of corpus.prepared) familyCounts[p.functionCode] = (familyCounts[p.functionCode] ?? 0) + 1;
const lessonCount = corpus.prepared.reduce((n, p) => n + p.lessons.length, 0);
const trainablePositions = corpus.prepared.reduce(
  (n, p) => n + p.lessons.reduce((m, l) => m + (l.tokens.length - Math.max(1, l.trainFrom)), 0),
  0,
);
const corpusTokens = corpus.prepared.reduce((n, p) => n + p.lessons.reduce((m, l) => m + l.tokens.length, 0), 0);
const uniqueContexts = new Set<string>();
for (const p of corpus.prepared) {
  for (const l of p.lessons) {
    for (let i = l.trainFrom; i < l.tokens.length; i++) {
      uniqueContexts.add(`${p.stableId}|${l.tokens.slice(Math.max(0, i - 4), i).join("\u0001")}|${p.seed.keywords.join(",")}`);
    }
  }
}
const uniqueAnswers = new Set(corpus.prepared.flatMap((p) => p.lessons.map((l) => l.tokens.slice(l.trainFrom).join(" "))));

console.log(`Corpus: ${corpus.prepared.length} experts ${JSON.stringify(familyCounts)}, ${lessonCount} leçons, ${corpusTokens} jetons, ${corpus.model.vocab.length} mots de vocabulaire`);
console.log(`Positions entraînables: ${trainablePositions}, contextes (expert+4-grammes) uniques: ${uniqueContexts.size}, réponses uniques: ${uniqueAnswers.size}`);

const seed = trainSeed({
  onExpert: (p, i) => {
    if ((i + 1) % 18 === 0) console.log(`  experts ${i + 1}/72 — ${Math.round(performance.now())} ms`);
  },
});
console.log(
  `Seed terminé en ${Math.round(seed.trainingMs)} ms (experts ${Math.round(seed.expertTrainingMs)} ms, principal ${Math.round(seed.mainTrainingMs)} ms)`,
);

let expertActive = 0;
let expertSynapses = 0;
let mainAtoms: Record<string, unknown>[] = [];
for (const p of seed.experts) {
  const st = countWeights(p.weights!);
  expertActive += st.activeMicro;
  expertSynapses += st.synapses;
}
const mainCount = countWeights(seed.model.mainWeights);
const materializedParams = expertSynapses + mainCount.synapses + 2 * (expertActive + mainCount.activeMicro);
const nominalAddresses = 72 * 1_000_000 + 4_000_000;

// Vérification de l'équivalence de trainConfigurable avec trainWeights.
const p0 = corpus.prepared[0];
const wOrig: Record<string, [number, number, Record<string, number>]> = {};
const wCfg: Record<string, [number, number, Record<string, number>]> = {};
const opts = {
  epochs: 4,
  learningRate: 0.35,
  capacity: 1_000_000,
  expertId: p0.stableId,
  vocabIndex: corpus.model.vocabIndex,
  vocabSize: corpus.model.vocab.length,
  seed: hashString(p0.stableId),
};
const rOrig = trainWeights(wOrig, p0.lessons, opts);
const rCfg = trainConfigurable(wCfg, p0.lessons, opts);
const sameLoss = rOrig.lossFirst === rCfg.lossFirst && rOrig.lossLast === rCfg.lossLast && rOrig.updates === rCfg.updates;
const sameWeights = JSON.stringify(wOrig) === JSON.stringify(wCfg);

// Échantillon de poids du modèle de seed (avant nettoyage) : poids principal.
const out = {
  generatedAt: new Date().toISOString(),
  machine: { node: process.version, platform: process.platform, arch: process.arch, cpus: os.cpus().length, totalMemMb: Math.round(os.totalmem() / 1048576) },
  corpus: {
    experts: corpus.prepared.length,
    families: familyCounts,
    lessons: lessonCount,
    uniqueAnswers: uniqueAnswers.size,
    tokens: corpusTokens,
    trainablePositions,
    uniqueContexts: uniqueContexts.size,
    vocabulary: corpus.model.vocab.length,
    specials: SPECIALS.length,
    embeddingDim: 256,
    corpusChars: corpus.prepared.reduce((n, p) => n + p.seed.knowledge.length + p.seed.specialty.length, 0),
  },
  config: {
    expertEpochs: 4,
    expertLr: 0.35,
    expertCapacity: 1_000_000,
    mainEpochs: 2,
    mainLr: 0.28,
    mainCapacity: 4_000_000,
    routing: { cosineWeight: 0.62, keywordWeight: 0.38, candidateLimit: 50, softmaxTemperature: 0.07, generalistThreshold: 0.1, generalistWeight: 0.55, uncertainThreshold: 0.55 },
    generation: { mainCoef: 0.5, expertCoef: 1.08, temperatureDefault: 0.6, maxTokensDefault: 64 },
  },
  seedRun: {
    trainingMs: round(seed.trainingMs, 1),
    expertTrainingMs: round(seed.expertTrainingMs, 1),
    mainTrainingMs: round(seed.mainTrainingMs, 1),
    expertLossBefore: round(seed.expertLossBefore, 4),
    expertLossAfter: round(seed.expertLossAfter, 4),
    mainLossFirst: round(seed.mainTrainDetails.lossFirst, 4),
    mainLossLast: round(seed.mainTrainDetails.lossLast, 4),
    mainLossStored: seed.model.mainLoss,
    totalExpertTokens: seed.totalExpertTokens,
    mainTrainedTokens: seed.model.mainTrainedTokens,
    mainUpdates: seed.mainTrainDetails.updates,
    expertActiveMicroTotal: expertActive,
    expertActiveMicroMean: round(expertActive / 72, 1),
    expertActiveMicroMin: Math.min(...seed.experts.map((e) => e.meta!.activeMicro)),
    expertActiveMicroMax: Math.max(...seed.experts.map((e) => e.meta!.activeMicro)),
    expertSynapsesTotal: expertSynapses,
    expertSynapsesMean: round(expertSynapses / 72, 1),
    mainActiveMicro: mainCount.activeMicro,
    mainSynapses: mainCount.synapses,
    mainCapacity: 4_000_000,
    expertCapacity: 1_000_000,
    materializedParams,
    nominalAddressSlots: nominalAddresses,
    materializedShareOfNominal: materializedParams / nominalAddresses,
    bytesApproxWeightsJson: JSON.stringify({ main: seed.model.mainWeights, experts: seed.experts.map((e) => e.weights) }).length,
    expertLossesMin: round(Math.min(...seed.experts.map((e) => e.meta!.lastLoss)), 4),
    expertLossesMax: round(Math.max(...seed.experts.map((e) => e.meta!.lastLoss)), 4),
  },
  verification: { trainConfigurableMatchesOriginal: sameLoss && sameWeights, sameLoss, sameWeights },
  experts: seed.experts.map((e) => ({
    stableId: e.stableId,
    functionCode: e.functionCode,
    name: e.seed.name,
    lessons: e.lessons.length,
    trainedTokens: e.meta!.trainedTokens,
    lastLoss: e.meta!.lastLoss,
    activeMicro: e.meta!.activeMicro,
    synapses: e.meta!.synapses,
  })),
};

fs.writeFileSync("/tmp/axone_seed.json", JSON.stringify({
  vocab: seed.model.vocab,
  frequencies: seed.model.frequencies,
  mainWeights: seed.model.mainWeights,
  mainTrainedTokens: seed.model.mainTrainedTokens,
  mainLoss: seed.model.mainLoss,
  experts: seed.experts.map((e) => ({ stableId: e.stableId, meta: e.meta, weights: e.weights })),
}));
fs.writeFileSync(new URL("./mesures/seed.json", import.meta.url), JSON.stringify(out, null, 2));
console.log(`Vérification trainConfigurable: loss=${sameLoss} weights=${sameWeights}`);
console.log(`Params matérialisés=${materializedParams} (micro=${expertActive + mainCount.activeMicro}, synapses=${expertSynapses + mainCount.synapses}), JSON=${Math.round(out.seedRun.bytesApproxWeightsJson / 1024)} Ko`);
console.log(`Loss experts ${out.seedRun.expertLossBefore} -> ${out.seedRun.expertLossAfter}; principal ${out.seedRun.mainLossFirst} -> ${out.seedRun.mainLossLast}`);
