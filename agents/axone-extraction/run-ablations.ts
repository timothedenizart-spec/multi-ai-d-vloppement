/**
 * Étape 3 : ablations contrôlées sur un sous-ensemble de 15 experts répartis
 * sur les 5 familles (vocabulaire fermé du sous-ensemble). Chaque variante
 * change exactement un facteur par rapport à la référence.
 */
import fs from "node:fs";
import {
  MAIN_MICRO_CAPACITY,
  EXPERT_MICRO_CAPACITY,
  SPECIALS,
  activateCfg,
  buildSeedCorpus,
  cleanupWeights,
  contextFeatures,
  countWeights,
  forward,
  hashString,
  round,
  trainConfigurable,
  trainWeights,
  type Lesson,
  type PreparedExpert,
  type SparseWeights,
} from "./axone-harness";

type ConfigRow = {
  name: string;
  epochs?: number;
  mainEpochs?: number;
  lr?: number;
  mainLr?: number;
  capacityExpert?: number;
  capacityMain?: number;
  shuffle?: boolean;
  sampledSoftmax?: boolean;
  updateGainBias?: boolean;
  useTanh?: boolean;
  negativeHard?: number;
  negativeRandom?: number;
};

const SUBSET_IDS = [0, 5, 10, 15, 20, 24, 30, 36, 40, 45, 50, 52, 57, 62, 68];

const corpus = buildSeedCorpus();
const subset = SUBSET_IDS.map((i) => corpus.prepared[i]);

// Vocabulaire fermé du sous-ensemble, construit comme ensureVocab.
const vocab = [...SPECIALS];
const vocabIndex = new Map(vocab.map((v, i) => [v, i]));
const frequencies = SPECIALS.map(() => 0);
for (const p of subset) {
  for (const l of p.lessons) {
    for (const tok of l.tokens) {
      if (SPECIALS.includes(tok)) continue;
      let id = vocabIndex.get(tok);
      if (id === undefined) {
        id = vocab.length;
        vocab.push(tok);
        vocabIndex.set(tok, id);
        frequencies.push(0);
      }
      frequencies[id]++;
    }
  }
}

// Split : on retire la leçon 2 (réponse = knowledge) et les leçons supplémentaires.
const isHeldout = (p: PreparedExpert, lessonIndex: number) => lessonIndex >= 2;
const split = subset.map((p) => ({
  p,
  train: p.lessons.filter((_, i) => !isHeldout(p, i)),
  heldout: p.lessons.filter((_, i) => isHeldout(p, i)),
}));

function evalCombined(
  mainWeights: SparseWeights,
  mainCapacity: number,
  expertWeights: SparseWeights,
  expertCapacity: number,
  expertId: string,
  lessons: Lesson[],
  useTanh: boolean,
  mainCoef = 0.5,
  expertCoef = 1.08,
) {
  let loss = 0;
  let correct = 0;
  let top5 = 0;
  let n = 0;
  const V = vocab.length;
  for (const lesson of lessons) {
    for (let index = Math.max(1, lesson.trainFrom); index < lesson.tokens.length; index++) {
      const target = vocabIndex.get(lesson.tokens[index]);
      if (target === undefined) continue;
      const context = lesson.tokens.slice(Math.max(0, index - 40), index);
      const features = contextFeatures(context, lesson.condition, expertId, false);
      const mainLogits = forward(mainWeights, activateCfg(mainWeights, features, mainCapacity, false, useTanh));
      const expLogits = forward(expertWeights, activateCfg(expertWeights, features, expertCapacity, false, useTanh));
      const combined = new Map<number, number>();
      for (const [id, v] of mainLogits) combined.set(id, (combined.get(id) ?? 0) + v * mainCoef);
      for (const [id, v] of expLogits) combined.set(id, (combined.get(id) ?? 0) + v * expertCoef);
      let max = 0;
      for (const [, v] of combined) if (v > max) max = v;
      let denom = (V - combined.size) * Math.exp(-max);
      for (const [, v] of combined) denom += Math.exp(v - max);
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

const configs: ConfigRow[] = [
  { name: "référence (défaut AXONE)" },
  { name: "budget réduit : 2 époques expert / 1 principale", epochs: 2, mainEpochs: 1 },
  { name: "budget réduit : 1 époque expert / 1 principale", epochs: 1, mainEpochs: 1 },
  { name: "softmax complète (sans échantillonnage)", sampledSoftmax: false },
  { name: "tanh désactivé (activation linéaire g*x+b)", useTanh: false },
  { name: "gain et biais gelés (g=1, b=0)", updateGainBias: false },
  { name: "sans mélange du corpus (ordre fixe)", shuffle: false },
  { name: "capacité réduite à 4 096", capacityExpert: 4096, capacityMain: 4096 },
  { name: "capacité réduite à 16 384", capacityExpert: 16384, capacityMain: 16384 },
  { name: "softmax échantillonnée sans négatifs durs (0 dur, 4 aléatoires)", negativeHard: 0 },
  { name: "softmax échantillonnée cible seule (0 dur, 0 aléatoire)", negativeHard: 0, negativeRandom: 0 },
];

const results: Record<string, unknown>[] = [];
for (const cfg of configs) {
  const epochs = cfg.epochs ?? 4;
  const mainEpochs = cfg.mainEpochs ?? 2;
  const lr = cfg.lr ?? 0.35;
  const mainLr = cfg.mainLr ?? 0.28;
  const expertCap = cfg.capacityExpert ?? EXPERT_MICRO_CAPACITY;
  const mainCap = cfg.capacityMain ?? MAIN_MICRO_CAPACITY;
  const shuffle = cfg.shuffle ?? true;
  const sampled = cfg.sampledSoftmax ?? true;
  const updateGB = cfg.updateGainBias ?? true;
  const useTanh = cfg.useTanh ?? true;
  const mainWeights: SparseWeights = {};
  let expertActive = 0;
  let expertSynapses = 0;
  let mainActive = 0;
  let mainSynapses = 0;
  let trainEvalN = 0;
  let trainLoss = 0;
  let trainCorrect = 0;
  let heldEvalN = 0;
  let heldLoss = 0;
  let heldCorrect = 0;
  let heldTop5 = 0;
  let trainMs = 0;
  let modelLossSum = 0;
  let modelTokens = 0;
  const tStart = performance.now();
  for (const item of split) {
    const w: SparseWeights = {};
    const t0 = performance.now();
    const isReference = configs[0] === cfg;
    const res = isReference
      ? trainWeights(w, item.train, {
          epochs,
          learningRate: lr,
          capacity: expertCap,
          expertId: item.p.stableId,
          vocabIndex,
          vocabSize: vocab.length,
          seed: hashString(item.p.stableId),
        })
      : trainConfigurable(w, item.train, {
          epochs,
          learningRate: lr,
          capacity: expertCap,
          expertId: item.p.stableId,
          vocabIndex,
          vocabSize: vocab.length,
          seed: hashString(item.p.stableId),
          shuffle,
          sampledSoftmax: sampled,
          updateGainBias: updateGB,
          useTanh,
          negativeHard: cfg.negativeHard,
          negativeRandom: cfg.negativeRandom,
        });
    const mainRes = isReference
      ? trainWeights(mainWeights, item.train, {
          epochs: mainEpochs,
          learningRate: mainLr,
          capacity: mainCap,
          expertId: item.p.stableId,
          vocabIndex,
          vocabSize: vocab.length,
          seed: 987654,
        })
      : trainConfigurable(mainWeights, item.train, {
          epochs: mainEpochs,
          learningRate: mainLr,
          capacity: mainCap,
          expertId: item.p.stableId,
          vocabIndex,
          vocabSize: vocab.length,
          seed: 987654,
          shuffle,
          sampledSoftmax: sampled,
          updateGainBias: updateGB,
          useTanh,
          negativeHard: cfg.negativeHard,
          negativeRandom: cfg.negativeRandom,
        });
    trainMs += performance.now() - t0;
    cleanupWeights(w);
    const st = countWeights(w);
    expertActive += st.activeMicro;
    expertSynapses += st.synapses;
    modelLossSum += res.lossLast * res.tokens;
    modelTokens += res.tokens;
    const tr = evalCombined(mainWeights, mainCap, w, expertCap, item.p.stableId, item.train, useTanh);
    trainEvalN += tr.positions;
    trainLoss += tr.lossNats * tr.positions;
    trainCorrect += tr.accuracy * tr.positions;
    const he = evalCombined(mainWeights, mainCap, w, expertCap, item.p.stableId, item.heldout, useTanh);
    heldEvalN += he.positions;
    heldLoss += he.lossNats * he.positions;
    heldCorrect += he.accuracy * he.positions;
    heldTop5 += he.top5 * he.positions;
    void mainRes;
  }
  cleanupWeights(mainWeights);
  const mainSt = countWeights(mainWeights);
  mainActive = mainSt.activeMicro;
  mainSynapses = mainSt.synapses;
  const row = {
    name: cfg.name,
    options: cfg,
    trainingMs: round(trainMs, 1),
    wallMs: round(performance.now() - tStart, 1),
    expertActiveMicro: expertActive,
    expertSynapses,
    mainActiveMicro: mainActive,
    mainSynapses,
    materializedParams: expertSynapses + mainSynapses + 2 * (expertActive + mainActive),
    train: {
      positions: trainEvalN,
      lossNats: round(trainLoss / Math.max(1, trainEvalN), 4),
      bitsPerToken: round(trainLoss / Math.max(1, trainEvalN) / Math.LN2, 4),
      accuracy: round(trainCorrect / Math.max(1, trainEvalN), 4),
    },
    heldout: {
      positions: heldEvalN,
      lossNats: round(heldLoss / Math.max(1, heldEvalN), 4),
      bitsPerToken: round(heldLoss / Math.max(1, heldEvalN) / Math.LN2, 4),
      accuracy: round(heldCorrect / Math.max(1, heldEvalN), 4),
      top5: round(heldTop5 / Math.max(1, heldEvalN), 4),
    },
    modelReportedLossLast: round(modelLossSum / Math.max(1, modelTokens), 4),
  };
  results.push(row);
  console.log(
    `${cfg.name}: train CE=${row.train.lossNats} acc=${row.train.accuracy} | tenu CE=${row.heldout.lossNats} (${row.heldout.bitsPerToken} bpt) acc=${row.heldout.accuracy} | ${row.trainingMs}ms | params=${row.materializedParams}`,
  );
}

const out = {
  generatedAt: new Date().toISOString(),
  setup: {
    subsetExperts: subset.map((p) => p.stableId),
    subsetNames: subset.map((p) => p.seed.name),
    subsetCount: subset.length,
    vocabSize: vocab.length,
    trainLessonsPerExpert: split[0].train.length,
    heldoutLessons: split.reduce((n, s) => n + s.heldout.length, 0),
    trainPositions: split.reduce((n, s) => n + s.train.reduce((m, l) => m + (l.tokens.length - Math.max(1, l.trainFrom)), 0), 0),
    heldoutPositions: split.reduce((n, s) => n + s.heldout.reduce((m, l) => m + (l.tokens.length - Math.max(1, l.trainFrom)), 0), 0),
    heldoutRule: "leçon 2 (Que sais-tu sur ...) + leçons supplémentaires ; la réponse de la leçon 2 réutilise le texte knowledge vu ailleurs",
  },
  results,
};
fs.writeFileSync(new URL("./mesures/ablations.json", import.meta.url), JSON.stringify(out, null, 2));
