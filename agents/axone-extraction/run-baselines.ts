/**
 * Étape 4 : généralisation (split tenu à l'écart sur les 72 experts) et
 * comparaison avec deux baselines : n-grammes interpolés et modèle dense
 * haché de taille comparable, entraîné avec le même objectif échantillonné.
 */
import fs from "node:fs";
import {
  EXPERT_MICRO_CAPACITY,
  MAIN_MICRO_CAPACITY,
  Rng,
  SPECIALS,
  activate,
  buildSeedCorpus,
  cleanupWeights,
  contextFeatures,
  countWeights,
  forward,
  hashString,
  round,
  trainWeights,
  type Lesson,
  type PreparedExpert,
  type SparseWeights,
} from "./axone-harness";

const corpus = buildSeedCorpus();
const V = corpus.model.vocab.length;
const vocab = corpus.model.vocab;
const vocabIndex = corpus.model.vocabIndex;

type Split = { p: PreparedExpert; train: Lesson[]; heldout: Lesson[]; heldoutKind: ("base-2" | "extra")[] };
const split: Split[] = corpus.prepared.map((p) => {
  const train: Lesson[] = [];
  const heldout: Lesson[] = [];
  const kinds: ("base-2" | "extra")[] = [];
  p.lessons.forEach((l, i) => {
    if (i === 0 || i === 1 || i === 3) train.push(l);
    else {
      heldout.push(l);
      kinds.push(i === 2 ? "base-2" : "extra");
    }
  });
  return { p, train, heldout, heldoutKind: kinds };
});

const countPositions = (lessons: Lesson[]) =>
  lessons.reduce((n, l) => n + (l.tokens.length - Math.max(1, l.trainFrom)), 0);
const trainPositions = split.reduce((n, s) => n + countPositions(s.train), 0);
const heldoutPositions = split.reduce((n, s) => n + countPositions(s.heldout), 0);
console.log(`Split: train ${trainPositions} positions, tenu ${heldoutPositions} positions, vocab ${V}`);

// Chevauchement des contextes de 4 jetons entre tenu et entraînement.
const trainContexts4 = new Set<string>();
for (const s of split) for (const l of s.train) for (let i = 1; i < l.tokens.length; i++) trainContexts4.add(l.tokens.slice(Math.max(0, i - 4), i).join("\u0001"));
let heldoutCtxSeen = 0;
let heldoutCtxSeenBase = 0;
let heldoutCtxSeenExtra = 0;
let heldoutPosBase = 0;
let heldoutPosExtra = 0;
for (const s of split) {
  s.heldout.forEach((l, idx) => {
    for (let i = Math.max(1, l.trainFrom); i < l.tokens.length; i++) {
      const seen = trainContexts4.has(l.tokens.slice(Math.max(0, i - 4), i).join("\u0001"));
      if (seen) heldoutCtxSeen++;
      if (s.heldoutKind[idx] === "base-2") {
        heldoutPosBase++;
        if (seen) heldoutCtxSeenBase++;
      } else {
        heldoutPosExtra++;
        if (seen) heldoutCtxSeenExtra++;
      }
    }
  });
}

// ---------------------------------------------------------------------------
// 1. AXONE entraîné sur le train du split (72 experts + principal)
// ---------------------------------------------------------------------------
const axoneExperts = new Map<string, SparseWeights>();
const axoneMain: SparseWeights = {};
let axoneTrainingMs = 0;
let axoneExpertUpdates = 0;
let axoneMainUpdates = 0;
let axoneExpertSteps = 0;
let axoneMainSteps = 0;
const tA = performance.now();
for (const s of split) {
  const w: SparseWeights = {};
  const t0 = performance.now();
  const r = trainWeights(w, s.train, {
    epochs: 4,
    learningRate: 0.35,
    capacity: EXPERT_MICRO_CAPACITY,
    expertId: s.p.stableId,
    vocabIndex,
    vocabSize: V,
    seed: hashString(s.p.stableId),
  });
  cleanupWeights(w);
  axoneExperts.set(s.p.stableId, w);
  const mr = trainWeights(axoneMain, s.train, {
    epochs: 2,
    learningRate: 0.28,
    capacity: MAIN_MICRO_CAPACITY,
    expertId: s.p.stableId,
    vocabIndex,
    vocabSize: V,
    seed: 987654,
  });
  axoneTrainingMs += performance.now() - t0;
  axoneExpertUpdates += r.updates;
  axoneMainUpdates += mr.updates;
  axoneExpertSteps += r.tokens * 4;
  axoneMainSteps += mr.tokens * 2;
}
cleanupWeights(axoneMain);
const axoneTrainMs = performance.now() - tA;
const axoneMainStats = countWeights(axoneMain);
let axoneExpMicro = 0;
let axoneExpSyn = 0;
for (const w of axoneExperts.values()) {
  const st = countWeights(w);
  axoneExpMicro += st.activeMicro;
  axoneExpSyn += st.synapses;
}
const axoneParams = axoneExpSyn + axoneMainStats.synapses + 2 * (axoneExpMicro + axoneMainStats.activeMicro);
console.log(`AXONE split entraîné en ${Math.round(axoneTrainMs)} ms, params=${axoneParams}`);

function evalAxone(lessons: Lesson[], expertId: string) {
  const w = axoneExperts.get(expertId)!;
  const coefs = [
    { name: "défaut", m: 0.5, e: 1.08 },
    { name: "principal seul", m: 1, e: 0 },
    { name: "expert seul", m: 0, e: 1 },
  ];
  const agg = coefs.map((c) => ({ ...c, loss: 0, correct: 0, top5: 0, n: 0 }));
  for (const lesson of lessons) {
    for (let index = Math.max(1, lesson.trainFrom); index < lesson.tokens.length; index++) {
      const target = vocabIndex.get(lesson.tokens[index]);
      if (target === undefined) continue;
      const context = lesson.tokens.slice(Math.max(0, index - 40), index);
      const features = contextFeatures(context, lesson.condition, expertId, false);
      const ml = forward(axoneMain, activate(axoneMain, features, MAIN_MICRO_CAPACITY));
      const el = forward(w, activate(w, features, EXPERT_MICRO_CAPACITY));
      for (const a of agg) {
        const combined = new Map<number, number>();
        if (a.m) for (const [id, v] of ml) combined.set(id, (combined.get(id) ?? 0) + v * a.m);
        if (a.e) for (const [id, v] of el) combined.set(id, (combined.get(id) ?? 0) + v * a.e);
        let max = 0;
        for (const [, v] of combined) if (v > max) max = v;
        let denom = (V - combined.size) * Math.exp(-max);
        for (const [, v] of combined) denom += Math.exp(v - max);
        const tl = combined.get(target) ?? 0;
        a.loss += -Math.log(Math.max(1e-12, Math.exp(tl - max) / denom));
        let rank = 0;
        for (const [id, v] of combined) if (id !== target && v > tl) rank++;
        if (rank === 0) a.correct++;
        if (rank < 5) a.top5++;
        a.n++;
      }
    }
  }
  return agg;
}

const axoneEval: Record<string, Record<string, { name: string; positions: number; lossNats: number; bitsPerToken: number; accuracy: number; top5: number }>> = {
  train: {},
  heldout: {},
  heldoutBase2: {},
  heldoutExtras: {},
};
function recordAxone(kind: keyof typeof axoneEval, lessonsByExpert: { lessons: Lesson[]; expertId: string }[]) {
  const totals = new Map<string, { name: string; loss: number; correct: number; top5: number; n: number }>();
  for (const { lessons, expertId } of lessonsByExpert) {
    const agg = evalAxone(lessons, expertId);
    for (const a of agg) {
      const cur = totals.get(a.name) ?? { name: a.name, loss: 0, correct: 0, top5: 0, n: 0 };
      cur.loss += a.loss;
      cur.correct += a.correct;
      cur.top5 += a.top5;
      cur.n += a.n;
      totals.set(a.name, cur);
    }
  }
  for (const [name, t] of totals) {
    axoneEval[kind][name] = {
      name,
      positions: t.n,
      lossNats: round(t.loss / t.n, 4),
      bitsPerToken: round(t.loss / t.n / Math.LN2, 4),
      accuracy: round(t.correct / t.n, 4),
      top5: round(t.top5 / t.n, 4),
    };
  }
}
recordAxone("train", split.map((s) => ({ lessons: s.train, expertId: s.p.stableId })));
recordAxone("heldout", split.map((s) => ({ lessons: s.heldout, expertId: s.p.stableId })));
recordAxone(
  "heldoutBase2",
  split.map((s) => ({ lessons: s.heldout.filter((_, i) => s.heldoutKind[i] === "base-2"), expertId: s.p.stableId })),
);
recordAxone(
  "heldoutExtras",
  split.map((s) => ({ lessons: s.heldout.filter((_, i) => s.heldoutKind[i] === "extra"), expertId: s.p.stableId })),
);
console.log("AXONE train:", JSON.stringify(axoneEval.train["défaut"]));
console.log("AXONE tenu:", JSON.stringify(axoneEval.heldout["défaut"]));
console.log("AXONE tenu base-2:", JSON.stringify(axoneEval.heldoutBase2["défaut"]), "extras:", JSON.stringify(axoneEval.heldoutExtras["défaut"]));

// ---------------------------------------------------------------------------
// 2. Baseline n-grammes interpolés (Witten-Bell, ordre 4)
// ---------------------------------------------------------------------------
const MAX_ORDER = 4;
const maps: Map<string, Map<number, number>>[] = Array.from({ length: MAX_ORDER + 1 }, () => new Map());
const unigram = new Map<number, number>();
maps[0].set("", unigram);
let trainTokenCount = 0;
for (const s of split) {
  for (const l of s.train) {
    const ids = l.tokens.map((t) => vocabIndex.get(t)!);
    for (let i = 0; i < ids.length; i++) {
      const w = ids[i];
      unigram.set(w, (unigram.get(w) ?? 0) + 1);
      trainTokenCount++;
      for (let n = 1; n <= MAX_ORDER; n++) {
        if (i < n) continue;
        const ctx = ids.slice(i - n, i).join(",");
        let m = maps[n].get(ctx);
        if (!m) {
          m = new Map();
          maps[n].set(ctx, m);
        }
        m.set(w, (m.get(w) ?? 0) + 1);
      }
    }
  }
}
function prepareNgram(ctx: number[]) {
  const nMax = Math.min(MAX_ORDER, ctx.length);
  const levels: { m: Map<number, number>; c: number; lambda: number }[] = [];
  for (let n = 1; n <= nMax; n++) {
    const key = ctx.slice(ctx.length - n).join(",");
    const m = maps[n].get(key);
    if (!m) continue;
    let c = 0;
    for (const v of m.values()) c += v;
    levels.push({ m, c, lambda: c / (c + m.size) });
  }
  return { levels, baseLambda: trainTokenCount / (trainTokenCount + unigram.size) };
}
function ngramProbPrepared(prep: ReturnType<typeof prepareNgram>, w: number): number {
  let p = prep.baseLambda * ((unigram.get(w) ?? 0) / trainTokenCount) + (1 - prep.baseLambda) * (1 / V);
  for (const lv of prep.levels) {
    p = lv.lambda * ((lv.m.get(w) ?? 0) / lv.c) + (1 - lv.lambda) * p;
  }
  return p;
}
function evalNgram(lessonsByExpert: { lessons: Lesson[] }[], withAccuracy: boolean) {
  let loss = 0;
  let n = 0;
  let correct = 0;
  let top5 = 0;
  for (const { lessons } of lessonsByExpert) {
    for (const l of lessons) {
      const ids = l.tokens.map((t) => vocabIndex.get(t)!);
      for (let i = Math.max(1, l.trainFrom); i < ids.length; i++) {
        const prep = prepareNgram(ids.slice(0, i));
        const p = ngramProbPrepared(prep, ids[i]);
        loss += -Math.log(Math.max(1e-12, p));
        if (withAccuracy) {
          let rank = 0;
          for (let cand = 0; cand < V; cand++) {
            if (cand === ids[i]) continue;
            if (ngramProbPrepared(prep, cand) > p) rank++;
          }
          if (rank === 0) correct++;
          if (rank < 5) top5++;
        }
        n++;
      }
    }
  }
  return {
    positions: n,
    lossNats: round(loss / n, 4),
    bitsPerToken: round(loss / n / Math.LN2, 4),
    accuracy: withAccuracy ? round(correct / n, 4) : null,
    top5: withAccuracy ? round(top5 / n, 4) : null,
  };
}
const tN = performance.now();
const ngramTrain = evalNgram(split.map((s) => ({ lessons: s.train })), false);
const ngramHeld = evalNgram(split.map((s) => ({ lessons: s.heldout })), true);
const ngramHeldBase = evalNgram(split.map((s) => ({ lessons: s.heldout.filter((_, i) => s.heldoutKind[i] === "base-2") })), false);
const ngramHeldExtras = evalNgram(split.map((s) => ({ lessons: s.heldout.filter((_, i) => s.heldoutKind[i] === "extra") })), false);
const ngramMs = performance.now() - tN;
console.log(`n-grammes ordre 4: train CE=${ngramTrain.lossNats} tenu CE=${ngramHeld.lossNats} acc=${ngramHeld.accuracy} (${Math.round(ngramMs)}ms)`);

// ---------------------------------------------------------------------------
// 3. Baseline dense : features hachées -> couche dense D=512 -> sortie V
// ---------------------------------------------------------------------------
const D = 512;
const W = new Float32Array(D * V);
const rng = new Rng(1234567);
// Initialisation petite gaussienne (mulberry32).
for (let i = 0; i < W.length; i++) W[i] = (rng.next() + rng.next() - 1) * 0.05;
const densePositions: { lesson: Lesson; index: number; expertId: string }[] = [];
for (const s of split) for (const l of s.train) for (let i = Math.max(1, l.trainFrom); i < l.tokens.length; i++) densePositions.push({ lesson: l, index: i, expertId: s.p.stableId });
const denseEpochs = 4;
const denseLr = 0.35;
let denseUpdates = 0;
let denseActiveBucketSteps = 0;
const denseLogits = new Float32Array(V);
const denseEpochHeldoutCE: { epoch: number; heldoutSampleCE: number; heldoutSampleAcc: number }[] = [];
const heldoutFlat: { lesson: Lesson; index: number; expertId: string }[] = [];
for (const s of split)
  for (const l of s.heldout)
    for (let i = Math.max(1, l.trainFrom); i < l.tokens.length; i++) heldoutFlat.push({ lesson: l, index: i, expertId: s.p.stableId });
const sampleHeldout = heldoutFlat.filter((_, i) => i % 6 === 0);

function denseFeatures(lesson: Lesson, index: number, expertId: string) {
  const context = lesson.tokens.slice(Math.max(0, index - 40), index);
  const features = contextFeatures(context, lesson.condition, expertId, false);
  const buckets = new Map<number, number>();
  for (const f of features) {
    const b = hashString(f.key) % D;
    buckets.set(b, (buckets.get(b) ?? 0) + f.x);
  }
  return buckets;
}
function denseLogitsAll(buckets: Map<number, number>) {
  denseLogits.fill(0);
  for (const [b, hv] of buckets) {
    const off = b * V;
    for (let id = 0; id < V; id++) denseLogits[id] += hv * W[off + id];
  }
}
function denseEval(flat: { lesson: Lesson; index: number; expertId: string }[]) {
  let loss = 0;
  let correct = 0;
  let n = 0;
  for (const item of flat) {
    const target = vocabIndex.get(item.lesson.tokens[item.index]);
    if (target === undefined) continue;
    const buckets = denseFeatures(item.lesson, item.index, item.expertId);
    denseLogitsAll(buckets);
    let max = -Infinity;
    for (let id = 0; id < V; id++) if (denseLogits[id] > max) max = denseLogits[id];
    let denom = 0;
    for (let id = 0; id < V; id++) denom += Math.exp(denseLogits[id] - max);
    loss += -Math.log(Math.max(1e-12, Math.exp(denseLogits[target] - max) / denom));
    let rank = 0;
    for (let id = 0; id < V; id++) if (id !== target && denseLogits[id] > denseLogits[target]) rank++;
    if (rank === 0) correct++;
    n++;
  }
  return { n, loss: loss / n, acc: correct / n };
}

const tD = performance.now();
const denseRandom = new Rng(777);
for (let epoch = 0; epoch < denseEpochs; epoch++) {
  for (let i = densePositions.length - 1; i > 0; i--) {
    const j = denseRandom.int(i + 1);
    [densePositions[i], densePositions[j]] = [densePositions[j], densePositions[i]];
  }
  const lr = denseLr / (1 + epoch * 0.4);
  for (const { lesson, index, expertId } of densePositions) {
    const target = vocabIndex.get(lesson.tokens[index]);
    if (target === undefined) continue;
    const buckets = denseFeatures(lesson, index, expertId);
    denseActiveBucketSteps += buckets.size;
    denseLogitsAll(buckets);
    const candidates = new Set<number>([target]);
    const hardest: [number, number][] = [];
    for (let id = 0; id < V; id++) {
      const entry: [number, number] = [id, denseLogits[id]];
      if (hardest.length < 12) hardest.push(entry);
      else {
        let worst = 0;
        for (let k = 1; k < hardest.length; k++) if (hardest[k][1] < hardest[worst][1]) worst = k;
        if (entry[1] > hardest[worst][1]) hardest[worst] = entry;
      }
    }
    for (const [id] of hardest) candidates.add(id);
    for (let k = 0; k < 4; k++) candidates.add(rng.int(V));
    const ids = [...candidates];
    let max = -Infinity;
    for (const id of ids) if (denseLogits[id] > max) max = denseLogits[id];
    let denom = 0;
    for (const id of ids) denom += Math.exp(denseLogits[id] - max);
    const probs = new Map<number, number>();
    for (const id of ids) probs.set(id, Math.exp(denseLogits[id] - max) / denom);
    for (const id of ids) {
      const grad = probs.get(id)! - (id === target ? 1 : 0);
      if (Math.abs(grad) < 0.002 && id !== target) continue;
      for (const [b, hv] of buckets) {
        const idx = b * V + id;
        const old = W[idx];
        const next = old - lr * (grad * hv + 0.0004 * old);
        W[idx] = Math.max(-6, Math.min(6, next));
        denseUpdates++;
      }
    }
  }
  const ev = denseEval(sampleHeldout);
  denseEpochHeldoutCE.push({ epoch: epoch + 1, heldoutSampleCE: round(ev.loss, 4), heldoutSampleAcc: round(ev.acc, 4) });
  console.log(`  dense époque ${epoch + 1}: tenu échantillon CE=${round(ev.loss, 4)} acc=${round(ev.acc, 4)} (${Math.round(performance.now() - tD)}ms)`);
}
const denseTrainMs = performance.now() - tD;
const denseTrainEval = denseEval(densePositions);
const denseHeldEval = denseEval(heldoutFlat);
const denseTrainAll = denseEval(densePositions);
console.log(`Dense final: params=${D * V} train CE=${round(denseTrainEval.loss, 4)} tenu CE=${round(denseHeldEval.loss, 4)} acc=${round(denseHeldEval.acc, 4)} (${Math.round(denseTrainMs)}ms)`);

const out = {
  generatedAt: new Date().toISOString(),
  vocabSize: V,
  split: {
    rule: "par expert : leçon 2 (Que sais-tu sur ...) + leçons supplémentaires tenues à l'écart ; leçons 0,1,3 en entraînement",
    trainPositions,
    heldoutPositions,
    heldoutBase2Positions: heldoutPosBase,
    heldoutExtrasPositions: heldoutPosExtra,
    heldoutContextsSeenInTrain: round(heldoutCtxSeen / heldoutPositions, 4),
    heldoutBase2ContextsSeenInTrain: round(heldoutCtxSeenBase / Math.max(1, heldoutPosBase), 4),
    heldoutExtrasContextsSeenInTrain: round(heldoutCtxSeenExtra / Math.max(1, heldoutPosExtra), 4),
  },
  axoneSplit: {
    trainingMs: round(axoneTrainMs, 1),
    params: axoneParams,
    expertActiveMicro: axoneExpMicro,
    expertSynapses: axoneExpSyn,
    mainActiveMicro: axoneMainStats.activeMicro,
    mainSynapses: axoneMainStats.synapses,
    expertUpdates: axoneExpertUpdates,
    expertSteps: axoneExpertSteps,
    meanExpertSynapseUpdatesPerStep: round(axoneExpertUpdates / Math.max(1, axoneExpertSteps), 2),
    mainUpdates: axoneMainUpdates,
    mainSteps: axoneMainSteps,
    meanMainSynapseUpdatesPerStep: round(axoneMainUpdates / Math.max(1, axoneMainSteps), 2),
    eval: axoneEval,
  },
  ngram: {
    order: MAX_ORDER,
    trainingMs: round(ngramMs, 1),
    tableEntries: maps.reduce((n, m) => n + m.size, 0),
    train: ngramTrain,
    heldout: ngramHeld,
    heldoutBase2: ngramHeldBase,
    heldoutExtras: ngramHeldExtras,
  },
  dense: {
    hiddenDim: D,
    params: D * V,
    epochs: denseEpochs,
    lr: denseLr,
    trainingMs: round(denseTrainMs, 1),
    updates: denseUpdates,
    steps: densePositions.length * denseEpochs,
    meanWeightUpdatesPerStep: round(denseUpdates / (densePositions.length * denseEpochs), 1),
    epochHeldoutSample: denseEpochHeldoutCE,
    train: { positions: denseTrainAll.n, lossNats: round(denseTrainAll.loss, 4), bitsPerToken: round(denseTrainAll.loss / Math.LN2, 4), accuracy: round(denseTrainAll.acc, 4) },
    heldout: { positions: denseHeldEval.n, lossNats: round(denseHeldEval.loss, 4), bitsPerToken: round(denseHeldEval.loss / Math.LN2, 4), accuracy: round(denseHeldEval.acc, 4) },
  },
};
fs.writeFileSync(new URL("./mesures/baselines.json", import.meta.url), JSON.stringify(out, null, 2));
