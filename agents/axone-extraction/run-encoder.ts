/**
 * Étape 5 : encodeur 256-D (dimension, caractère non appris, corrélation avec
 * le recouvrement lexical exact).
 */
import fs from "node:fs";
import {
  buildSeedCorpus,
  cosine,
  encodeSignalDim,
  encodeWeightedDim,
  routeWithDim,
  round,
  stem,
  tokenEmbeddingDim,
  tokenize,
  type ExpertMeta,
} from "./axone-harness";

type Snapshot = { experts: { stableId: string; meta: ExpertMeta }[] };
const snap = JSON.parse(fs.readFileSync("/tmp/axone_seed.json", "utf8")) as Snapshot;
const corpus = buildSeedCorpus();
const prepared = corpus.prepared.map((p) => {
  const found = snap.experts.find((e) => e.stableId === p.stableId);
  if (found) p.meta = found.meta;
  return p;
});
const metas = prepared.map((p) => p.meta!).map((m) => ({
  ...m,
  centroid: round(m.centroid[0] ?? 0) === 0 ? m.centroid : m.centroid,
}));
// Les centroïdes à 256 D du snapshot sont arrondis à 1e-6 comme dans le seed.

const templateQuestions = prepared.flatMap((p) =>
  p.lessons.map((l) => ({
    prompt: l.tokens.slice(1, l.tokens.indexOf("<reponse>")).join(" "),
    expectedExpert: p.stableId,
    expectedFamily: p.functionCode,
  })),
);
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
  { prompt: "Comment faire pour qu'un programme aille plus vite ?", expected: "C-0012" },
];
const rate = (a: boolean[]) => round(a.filter(Boolean).length / Math.max(1, a.length), 4);

function pearson(xs: number[], ys: number[]) {
  const n = xs.length;
  const mx = xs.reduce((a, b) => a + b, 0) / n;
  const my = ys.reduce((a, b) => a + b, 0) / n;
  let num = 0;
  let dx = 0;
  let dy = 0;
  for (let i = 0; i < n; i++) {
    num += (xs[i] - mx) * (ys[i] - my);
    dx += (xs[i] - mx) ** 2;
    dy += (ys[i] - my) ** 2;
  }
  return num / Math.sqrt(dx * dy || 1);
}

// Recouvrement lexical exact (Jaccard des radicaux) entre question et identité de l'expert.
function lexicalJaccard(prompt: string, meta: ExpertMeta) {
  const q = new Set(tokenize(prompt).filter((t) => t.length > 2).map(stem));
  const id = new Set([...meta.keywords, ...tokenize(meta.name), ...tokenize(meta.specialty)].map(stem));
  let inter = 0;
  for (const t of q) if (id.has(t)) inter++;
  const uni = new Set([...q, ...id]).size;
  return inter / Math.max(1, uni);
}

const dims = [16, 64, 256, 1024];
const results = dims.map((dim) => {
  const t0 = performance.now();
  const metaDim = metas.map((m) => ({ ...m }));
  // routeWithDim recalcule signal et centroïdes à la dimension demandée.
  const tplRes = templateQuestions.map((q) => {
    const r = routeWithDim(q.prompt, metas, prepared, dim);
    return {
      top1: r.chosen[0].stableId,
      family: r.family,
      expected: q.expectedExpert,
      expectedFamily: q.expectedFamily,
      fallback: r.fallback,
    };
  });
  const novelRes = novel.map((n) => {
    const r = routeWithDim(n.prompt, metas, prepared, dim);
    return { top1: r.chosen[0].stableId, expected: n.expected, family: r.family };
  });
  // Corrélation cosinus vs Jaccard lexical sur les questions du corpus.
  const cosVals: number[] = [];
  const jacVals: number[] = [];
  for (const q of templateQuestions.slice(0, 305)) {
    const p = prepared.find((x) => x.stableId === q.expectedExpert)!;
    const tokens = tokenize(q.prompt);
    const signal = encodeSignalDim(tokens, dim);
    const centroid = encodeWeightedDim(
      [
        { tokens: tokenize(`${p.seed.name} ${p.seed.phrase}`), weight: 5 },
        { tokens: p.seed.keywords, weight: 4 },
        { tokens: tokenize(p.extraQuestions), weight: 2.5 },
        { tokens: tokenize(p.seed.specialty), weight: 1 },
        { tokens: tokenize(p.seed.knowledge), weight: 0.55 },
      ],
      dim,
    );
    cosVals.push(cosine(signal, centroid));
    jacVals.push(lexicalJaccard(q.prompt, metas.find((m) => m.stableId === q.expectedExpert)!));
  }
  return {
    dim,
    evalMs: round(performance.now() - t0, 1),
    templateTop1Accuracy: rate(tplRes.map((r) => r.top1 === r.expected)),
    templateFamilyAccuracy: rate(tplRes.map((r) => r.family === r.expectedFamily)),
    templateFallbackRate: rate(tplRes.map((r) => r.fallback)),
    novelTop1Accuracy: rate(novelRes.map((r) => r.top1 === r.expected)),
    cosineVsLexicalJaccardPearson: round(pearson(cosVals, jacVals), 4),
    meanCosineExpectedExpert: round(cosVals.reduce((a, b) => a + b, 0) / cosVals.length, 4),
  };
});

// Propriétés de l'encodeur de jetons : vecteurs pseudo-aléatoires non appris.
const pairs = [
  ["chat", "chien"],
  ["voiture", "auto"],
  ["maison", "logement"],
  ["bonjour", "salut"],
  ["planète", "étoile"],
  ["cuisine", "recette"],
];
const relatedCos = pairs.map(([a, b]) => ({ a, b, cosine: round(cosine(tokenEmbeddingDim(a, 256), tokenEmbeddingDim(b, 256)), 4) }));
const unrelatedCos: number[] = [];
for (let i = 0; i < 200; i++) {
  const a = `mot${i}a`;
  const b = `mot${i}b`;
  unrelatedCos.push(cosine(tokenEmbeddingDim(a, 256), tokenEmbeddingDim(b, 256)));
}
const mean = unrelatedCos.reduce((a, b) => a + b, 0) / unrelatedCos.length;
const sd = Math.sqrt(unrelatedCos.reduce((a, b) => a + (b - mean) ** 2, 0) / unrelatedCos.length);
const maxAbs = Math.max(...unrelatedCos.map(Math.abs));

// Effet de la dimension sur la dispersion des cosinus de vecteurs aléatoires.
const noiseByDim = dims.map((dim) => {
  const vals: number[] = [];
  for (let i = 0; i < 200; i++) vals.push(cosine(tokenEmbeddingDim(`mot${i}a`, dim), tokenEmbeddingDim(`mot${i}b`, dim)));
  const m = vals.reduce((a, b) => a + b, 0) / vals.length;
  const s = Math.sqrt(vals.reduce((a, b) => a + (b - m) ** 2, 0) / vals.length);
  return { dim, mean: round(m, 4), sd: round(s, 4), theoreticalSd: round(1 / Math.sqrt(dim), 4), maxAbs: round(Math.max(...vals.map(Math.abs)), 4) };
});

const out = {
  generatedAt: new Date().toISOString(),
  dimAbaltion: results,
  tokenEmbeddings: {
    dim: 256,
    relatedPairs: relatedCos,
    randomPairsMean: round(mean, 4),
    randomPairsSd: round(sd, 4),
    randomPairsMaxAbs: round(maxAbs, 4),
    sameTokenCosine: round(cosine(tokenEmbeddingDim("chat", 256), tokenEmbeddingDim("chat", 256)), 4),
    learned: false,
    note: "chaque jeton est un vecteur aléatoire déterministe dérivé du hachage de sa chaîne ; deux mots différents n'ont aucune proximité sémantique",
  },
  noiseByDim,
};
fs.writeFileSync(new URL("./mesures/encoder.json", import.meta.url), JSON.stringify(out, null, 2));
for (const r of results) console.log(`dim ${r.dim}: top1=${r.templateTop1Accuracy} fam=${r.templateFamilyAccuracy} fallback=${r.templateFallbackRate} nouveaux=${r.novelTop1Accuracy} r(cos,jaccard)=${r.cosineVsLexicalJaccardPearson} cos_moyen=${r.meanCosineExpectedExpert}`);
console.log("paires reliées:", JSON.stringify(relatedCos));
console.log("paires aléatoires 256D: moyenne", round(mean, 4), "sd", round(sd, 4), "maxAbs", round(maxAbs, 4));
console.log("bruit par dimension:", JSON.stringify(noiseByDim));
void encodeSignalDim;
