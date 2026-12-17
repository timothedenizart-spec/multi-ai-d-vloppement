// Exporte les 72 experts AXONE (métadonnées + centroïdes exacts via encodeWeighted)
// depuis axone_ref/corpus.ts et axone_ref/model.ts, exécuté avec Node 24
// (`node --experimental-transform-types src/export_axone_spec.mjs`).
import { writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import path from "node:path";
import { SEED_EXPERTS, EXTRA_LESSONS } from "../axone_ref/corpus.ts";
import {
  encodeWeighted, tokenize, FUNCTION_INFO, formatKey, stableIdOf, sessionCodeOf,
  SPECIALS, EMBED_DIM, EXPERT_MICRO_CAPACITY, MAIN_MICRO_CAPACITY,
} from "../axone_ref/model.ts";

const here = path.dirname(fileURLToPath(import.meta.url));
const round = (n, d = 6) => Math.round(n * 10 ** d) / 10 ** d;
const counters = {};
const experts = SEED_EXPERTS.map((seed) => {
  counters[seed.code] = (counters[seed.code] ?? 0) + 1;
  const stableId = stableIdOf(seed.code, counters[seed.code]);
  const extraQuestions = (EXTRA_LESSONS[seed.name] ?? []).map(([q]) => q).join(" ");
  const centroid = encodeWeighted([
    { tokens: tokenize(`${seed.name} ${seed.phrase}`), weight: 5 },
    { tokens: seed.keywords, weight: 4 },
    { tokens: tokenize(extraQuestions), weight: 2.5 },
    { tokens: tokenize(seed.specialty), weight: 1 },
    { tokens: tokenize(seed.knowledge), weight: 0.55 },
  ]).map((v) => round(v, 6));
  return {
    stableId, functionCode: seed.code, number: counters[seed.code],
    name: seed.name, phrase: seed.phrase, keywords: seed.keywords,
    specialty: seed.specialty, centroid,
  };
});

const out = {
  source: "AXONE issue #1 archive, src/lib/corpus.ts + src/lib/model.ts",
  constants: {
    embed_dim: EMBED_DIM,
    expert_micro_capacity: EXPERT_MICRO_CAPACITY,
    main_micro_capacity: MAIN_MICRO_CAPACITY,
    specials: SPECIALS,
    main_coef: 0.5,
    expert_coef: 1.08,
    generalist_weight: 0.55,
    candidate_limit_min: 3,
    candidate_limit_max: 50,
    router_temp: 0.07,
    uncertainty_threshold: 0.55,
    fallback_threshold: 0.1,
    family_weight_cos: 0.62,
    family_weight_keywords: 0.38,
    softmax_temp: 0.12,
    sampled_negative_hard: 12,
    sampled_negative_random: 4,
  },
  function_info: FUNCTION_INFO,
  session_code_example: sessionCodeOf(1),
  experts,
};
const dst = path.join(here, "..", "assets", "axone_spec.json");
writeFileSync(dst, JSON.stringify(out, null, 1), "utf-8");
console.log(`écrit ${dst}: ${experts.length} experts, famille=` +
  JSON.stringify(experts.reduce((a, e) => ((a[e.functionCode] = (a[e.functionCode] ?? 0) + 1), a), {})));
