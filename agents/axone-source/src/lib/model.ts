/**
 * AXONE — le moteur neuronal, en vrai.
 *
 * Ce module ne contient aucune donnée factice : ce sont les équations que le
 * système exécute réellement à chaque entraînement et à chaque inférence.
 *
 * 1. Encodeur du signal : chaque jeton reçoit un vecteur déterministe de
 *    256 dimensions ; un texte devient la moyenne pondérée de ses jetons et
 *    de ses bigrammes. C'est ce vecteur que le routeur compare aux centroïdes
 *    appris des experts (similarité cosinus).
 *
 * 2. Micro-neurones épars : chaque macro-neurone possède 1 000 000
 *    d'adresses de micro-neurones. Un trait du contexte (trigramme, mot du
 *    signal, croisement signal × dernier jeton…) est haché vers une adresse.
 *    Seuls les micro-neurones touchés par l'entraînement sont matérialisés en
 *    base ; les autres ont des poids nuls et n'ont donc aucun effet. On
 *    n'active jamais tout l'expert : quelques dizaines de micro-neurones par
 *    jeton généré.
 *
 * 3. Apprentissage : softmax échantillonnée (le bon jeton + les négatifs les
 *    plus durs + quelques négatifs aléatoires), descente de gradient sur les
 *    synapses de sortie, puis rétropropagation du gradient à travers tanh
 *    pour ajuster le gain et le biais de chaque micro-neurone actif.
 */

export const EMBED_DIM = 256;
export const EXPERT_MICRO_CAPACITY = 1_000_000;
export const MAIN_MICRO_CAPACITY = 4_000_000;

/** gain, biais, synapses de sortie (id du jeton -> poids) */
export type MicroNeuron = [number, number, Record<string, number>];
export type SparseWeights = Record<string, MicroNeuron>;

export const SPECIALS = ["<bos>", "<reponse>", "<fin>", "<inconnu>"];

const STOPWORDS = new Set(
  `le la les un une des du de d à au aux en et ou mais donc car ni que qui quoi dont où ce cet cette ces il elle ils elles on nous vous je tu me te se lui leur y est sont suis es sommes êtes être avoir ai as a avons avez ont faire fait pour par avec sans sur sous dans vers chez entre comme plus moins très trop peu aussi alors ainsi peut veux veut voudrais peux doit faut ça cela c n s l j m t qu ne pas jamais toujours déjà encore bien mal même tout tous toute toutes autre autres chaque aucun ma mon mes ta ton tes sa son ses notre nos votre vos si quand comment pourquoi quel quelle quels quelles combien est-ce`
    .split(/\s+/),
);

// ---------------------------------------------------------------------------
// Hachage et aléatoire déterministe
// ---------------------------------------------------------------------------

export function hashString(str: string, seed = 0x811c9dc5): number {
  let h = seed >>> 0;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  // Mélange final (murmur) pour bien répartir les bits faibles.
  h ^= h >>> 16;
  h = Math.imul(h, 0x85ebca6b) >>> 0;
  h ^= h >>> 13;
  h = Math.imul(h, 0xc2b2ae35) >>> 0;
  h ^= h >>> 16;
  return h >>> 0;
}

/** Un pas du générateur mulberry32. L'état est stocké dans le job, donc un
 *  job interrompu entre deux paquets reprend exactement où il s'était arrêté. */
export function nextRandom(state: number): { value: number; state: number } {
  const next = (state + 0x6d2b79f5) >>> 0;
  let t = next;
  t = Math.imul(t ^ (t >>> 15), t | 1);
  t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
  const value = ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  return { value, state: next };
}

export class Rng {
  constructor(public state: number) {}
  next(): number {
    const r = nextRandom(this.state);
    this.state = r.state;
    return r.value;
  }
  int(max: number): number {
    return Math.floor(this.next() * max);
  }
}

// ---------------------------------------------------------------------------
// Tokenisation
// ---------------------------------------------------------------------------

export function tokenize(text: string): string[] {
  const clean = text.toLowerCase().replace(/[’´`]/g, "'");
  const matches = clean.match(
    /<bos>|<reponse>|<fin>|<inconnu>|[a-zàâäéèêëîïôöùûüçœæÿ]+(?:['-][a-zàâäéèêëîïôöùûüçœæÿ]+)*|\d+(?:[.,]\d+)?|[^\s\w]/gu,
  );
  return matches ?? [];
}

export function detokenize(tokens: string[]): string {
  let out = "";
  let capitalize = true;
  for (const tok of tokens) {
    if (SPECIALS.includes(tok)) continue;
    if (/^[.,;:!?%)\]}]$/.test(tok)) {
      out += tok;
      if (".!?".includes(tok)) capitalize = true;
      continue;
    }
    if (/^[(«\[]$/.test(tok)) {
      out += (out && !out.endsWith(" ") ? " " : "") + tok;
      continue;
    }
    let word = tok;
    if (capitalize && /[a-zàâäéèêëîïôöùûüç]/.test(word[0] ?? "")) {
      word = word[0].toUpperCase() + word.slice(1);
      capitalize = false;
    } else if (/[a-z0-9àâäéèêëîïôöùûüç]/.test(tok[0] ?? "")) {
      capitalize = false;
    }
    if (out && !out.endsWith(" ") && !out.endsWith("(") && !out.endsWith("«")) out += " ";
    out += word;
  }
  return out.replace(/\s+([.,;:!?])/g, "$1").trim();
}

export function isContentToken(tok: string): boolean {
  return tok.length > 1 && !STOPWORDS.has(tok) && !SPECIALS.includes(tok) && /[a-zàâäéèêëîïôöùûüç0-9]/.test(tok);
}

/** Les mots qui portent le signal : ils conditionnent la génération entière. */
export function keywordsOf(tokens: string[], max = 12): string[] {
  const counts = new Map<string, { n: number; first: number }>();
  tokens.forEach((tok, i) => {
    if (!isContentToken(tok)) return;
    const cur = counts.get(tok);
    if (cur) cur.n++;
    else counts.set(tok, { n: 1, first: i });
  });
  return [...counts.entries()]
    .sort((a, b) => b[1].n - a[1].n || a[1].first - b[1].first)
    .slice(0, max)
    .map(([tok]) => tok);
}

// ---------------------------------------------------------------------------
// Encodeur du signal
// ---------------------------------------------------------------------------

const embeddingCache = new Map<string, number[]>();

export function tokenEmbedding(token: string): number[] {
  const cached = embeddingCache.get(token);
  if (cached) return cached;
  const rng = new Rng(hashString(token));
  const vec = new Array<number>(EMBED_DIM);
  let norm = 0;
  for (let i = 0; i < EMBED_DIM; i++) {
    // Somme de deux uniformes : plus proche d'une gaussienne.
    vec[i] = rng.next() + rng.next() - 1;
    norm += vec[i] * vec[i];
  }
  norm = Math.sqrt(norm) || 1;
  for (let i = 0; i < EMBED_DIM; i++) vec[i] /= norm;
  if (embeddingCache.size < 30000) embeddingCache.set(token, vec);
  return vec;
}

/** Radical léger pour le routage : « trous noirs » doit rencontrer « trou noir ». */
export function stem(token: string): string {
  let t = token.replace(/^(?:[ldjmnstc]|qu)'/, "").replace(/-(?:moi|toi|lui|nous|vous|les|le|la|y|en)$/, "");
  if (t.length > 4 && t.endsWith("aux")) t = `${t.slice(0, -3)}al`;
  else if (t.length > 3 && /[sx]$/.test(t) && !t.endsWith("ss")) t = t.slice(0, -1);
  // Suffixes qui séparent sinon le verbe de son nom : planifier / planification.
  if (t.length > 9 && t.endsWith("ification")) t = t.slice(0, -9);
  else if (t.length > 6 && t.endsWith("ifier")) t = t.slice(0, -5);
  else if (t.length > 8 && (t.endsWith("issement"))) t = t.slice(0, -8);
  else if (t.length > 8 && t.endsWith("ement")) t = t.slice(0, -5);
  else if (t.length > 7 && t.endsWith("ation")) t = t.slice(0, -5);
  else if (t.length > 6 && /(?:er|ez|ent|é|ée)$/.test(t)) t = t.replace(/(?:er|ez|ent|é|ée)$/, "");
  if (t.length > 5 && t.endsWith("e")) t = t.slice(0, -1);
  return t;
}

export function encodeSignal(tokens: string[]): number[] {
  const vec = new Array<number>(EMBED_DIM).fill(0);
  const recent = tokens.filter((t) => !SPECIALS.includes(t)).slice(-96);
  const add = (key: string, weight: number) => {
    const e = tokenEmbedding(key);
    for (let i = 0; i < EMBED_DIM; i++) vec[i] += e[i] * weight;
  };
  recent.forEach((tok, i) => {
    if (!/[a-zàâäéèêëîïôöùûüç0-9]/.test(tok)) return;
    const recency = 0.65 + 0.35 * (i / Math.max(1, recent.length - 1 || 1));
    add(stem(tok), (STOPWORDS.has(tok) ? 0.1 : 1) * recency);
  });
  for (let i = 0; i + 1 < recent.length; i++) {
    if (isContentToken(recent[i]) || isContentToken(recent[i + 1])) {
      add(`~${stem(recent[i])} ${stem(recent[i + 1])}`, 0.4);
    }
  }
  return normalize(vec);
}

/**
 * Le centroïde appris d'un expert : son identité pèse lourd (nom, mots-clés),
 * ses documents pèsent léger. Sans cette pondération, un long document
 * diluerait complètement les quelques mots qui disent vraiment la spécialité.
 */
export function encodeWeighted(parts: { tokens: string[]; weight: number }[]): number[] {
  const vec = new Array<number>(EMBED_DIM).fill(0);
  for (const part of parts) {
    const seen = new Map<string, number>();
    for (const tok of part.tokens) {
      if (!/[a-zàâäéèêëîïôöùûüç0-9]/.test(tok) || SPECIALS.includes(tok)) continue;
      seen.set(tok, (seen.get(tok) ?? 0) + 1);
    }
    for (const [tok, count] of seen) {
      const e = tokenEmbedding(stem(tok));
      const w = part.weight * (STOPWORDS.has(tok) ? 0.08 : 1) * Math.min(2, 0.7 + count * 0.3);
      for (let i = 0; i < EMBED_DIM; i++) vec[i] += e[i] * w;
    }
    for (let i = 0; i + 1 < part.tokens.length; i++) {
      if (isContentToken(part.tokens[i]) && isContentToken(part.tokens[i + 1])) {
        const e = tokenEmbedding(`~${stem(part.tokens[i])} ${stem(part.tokens[i + 1])}`);
        for (let j = 0; j < EMBED_DIM; j++) vec[j] += e[j] * part.weight * 0.3;
      }
    }
  }
  return normalize(vec);
}

export function normalize(vec: number[]): number[] {
  let norm = 0;
  for (const v of vec) norm += v * v;
  norm = Math.sqrt(norm);
  if (!norm) return vec;
  return vec.map((v) => v / norm);
}

export function cosine(a: number[], b: number[]): number {
  let dot = 0;
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; i++) dot += a[i] * b[i];
  return dot;
}

/** Rapproche le centroïde appris d'un expert du nouveau document. */
export function updateCentroid(centroid: number[], signal: number[], alpha: number): number[] {
  if (!centroid.length || centroid.every((v) => v === 0)) return signal;
  return normalize(centroid.map((v, i) => v * (1 - alpha) + (signal[i] ?? 0) * alpha));
}

// ---------------------------------------------------------------------------
// Traits du contexte -> micro-neurones actifs
// ---------------------------------------------------------------------------

export type Feature = { key: string; label: string; x: number };

export function contextFeatures(
  context: string[],
  condition: string[],
  expertId: string | null,
  withLabels = true,
): Feature[] {
  const L = (text: string) => (withLabels ? text : "");
  const features: Feature[] = [];
  const last = context[context.length - 1] ?? "<bos>";
  const weights = [1.15, 1.65, 2.05, 2.35];
  const names = ["dernier jeton", "bigramme", "trigramme", "4-gramme"];
  for (let n = 1; n <= 4; n++) {
    if (context.length < n) break;
    const gram = context.slice(-n).join("\u0001");
    features.push({
      key: `n${n}:${gram}`,
      label: L(`${names[n - 1]} « ${context.slice(-n).join(" ")} »`),
      x: weights[n - 1],
    });
  }
  if (context.length >= 2) {
    features.push({ key: `p:${context[context.length - 2]}`, label: L(`jeton -2 « ${context[context.length - 2]} »`), x: 0.45 });
  }
  if (context.length >= 3) {
    features.push({
      key: `s:${context[context.length - 3]}\u0001${last}`,
      label: L(`saut « ${context[context.length - 3]} … ${last} »`),
      x: 0.8,
    });
    features.push({ key: `p3:${context[context.length - 3]}`, label: L(`jeton -3 « ${context[context.length - 3]} »`), x: 0.25 });
  }
  // Sac de mots récent : le sujet local de la phrase en cours.
  const bag = new Set(context.slice(-12).filter((t) => isContentToken(t) || t === "<reponse>"));
  for (const tok of bag) features.push({ key: `w:${tok === "<reponse>" ? tok : stem(tok)}`, label: L(`contexte « ${tok} »`), x: tok === "<reponse>" ? 0.5 : 0.16 });

  // Le signal d'origine reste branché pendant toute la génération : c'est ce
  // qui tient la réponse sur le sujet, et le croisement signal × dernier
  // jeton joue le rôle d'une attention simplifiée.
  for (const k of condition.slice(0, 12)) {
    features.push({
      key: `x:${stem(k)}\u0001${last}`,
      label: L(`signal « ${k} » × « ${last} »`),
      x: last === "<reponse>" || last === "<bos>" ? 1.0 : 0.55,
    });
  }
  if (expertId) {
    features.push({ key: `e1:${expertId}\u0001${last}`, label: L(`${expertId} × « ${last} »`), x: 0.75 });
  }
  if (last.length > 4 && /[a-zà-ü]/.test(last)) {
    features.push({ key: `suf:${last.slice(-3)}`, label: L(`suffixe « -${last.slice(-3)} »`), x: 0.2 });
    features.push({ key: `pre:${last.slice(0, 3)}`, label: L(`préfixe « ${last.slice(0, 3)}- »`), x: 0.15 });
  }
  return features;
}

export type ActiveNeuron = {
  address: number;
  x: number;
  activation: number;
  labels: string[];
};

export function activate(
  weights: SparseWeights,
  features: Feature[],
  capacity: number,
  createMissing = false,
): ActiveNeuron[] {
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
    active.push({ address, x, activation: Math.tanh(neuron[0] * x + neuron[1]), labels });
  }
  return active;
}

/** Logits épars : on ne parcourt que les synapses des neurones actifs. */
export function forward(weights: SparseWeights, active: ActiveNeuron[]): Map<number, number> {
  const logits = new Map<number, number>();
  for (const a of active) {
    const neuron = weights[a.address];
    if (!neuron) continue;
    const out = neuron[2];
    for (const tokenId in out) {
      const id = Number(tokenId);
      logits.set(id, (logits.get(id) ?? 0) + a.activation * out[tokenId]);
    }
  }
  return logits;
}

// ---------------------------------------------------------------------------
// Apprentissage
// ---------------------------------------------------------------------------

export type TrainOptions = {
  epochs: number;
  learningRate: number;
  capacity: number;
  expertId: string | null;
  vocabIndex: Map<string, number>;
  vocabSize: number;
  seed?: number;
};

export type Lesson = {
  /** Séquence complète, contexte compris. */
  tokens: string[];
  /** Premier indice que le réseau doit apprendre à prédire. */
  trainFrom: number;
  condition: string[];
};

export function trainWeights(weights: SparseWeights, lessons: Lesson[], opts: TrainOptions) {
  const rng = new Rng(opts.seed ?? 1234567);
  const positions: { lesson: Lesson; index: number }[] = [];
  for (const lesson of lessons) {
    for (let i = Math.max(1, lesson.trainFrom); i < lesson.tokens.length; i++) {
      positions.push({ lesson, index: i });
    }
  }
  if (!positions.length) return { tokens: 0, lossFirst: 0, lossLast: 0, updates: 0 };

  let lossFirst = 0;
  let lossLast = 0;
  let updates = 0;

  for (let epoch = 0; epoch < opts.epochs; epoch++) {
    // Mélange de Fisher-Yates : l'ordre du corpus ne doit pas décider des poids.
    for (let i = positions.length - 1; i > 0; i--) {
      const j = rng.int(i + 1);
      [positions[i], positions[j]] = [positions[j], positions[i]];
    }
    const lr = opts.learningRate / (1 + epoch * 0.4);
    let loss = 0;

    for (const { lesson, index } of positions) {
      const target = opts.vocabIndex.get(lesson.tokens[index]);
      if (target === undefined) continue;
      const context = lesson.tokens.slice(Math.max(0, index - 40), index);
      const features = contextFeatures(context, lesson.condition, opts.expertId, false);
      const active = activate(weights, features, opts.capacity, true);
      const logits = forward(weights, active);

      // Softmax échantillonnée : cible + pires confusions + négatifs aléatoires.
      const candidates = new Set<number>([target]);
      // Les confusions les plus dures, sans trier tout le vocabulaire actif.
      const hardest: [number, number][] = [];
      for (const entry of logits) {
        if (hardest.length < 12) hardest.push(entry);
        else {
          let worst = 0;
          for (let i = 1; i < hardest.length; i++) if (hardest[i][1] < hardest[worst][1]) worst = i;
          if (entry[1] > hardest[worst][1]) hardest[worst] = entry;
        }
      }
      for (const [id] of hardest) candidates.add(id);
      for (let i = 0; i < 4; i++) {
        const id = SPECIALS.length + rng.int(Math.max(1, opts.vocabSize - SPECIALS.length));
        if (id < opts.vocabSize) candidates.add(id);
      }
      const ids = [...candidates];
      const max = Math.max(...ids.map((id) => logits.get(id) ?? 0));
      let denom = 0;
      const probs = new Map<number, number>();
      for (const id of ids) {
        const e = Math.exp((logits.get(id) ?? 0) - max);
        probs.set(id, e);
        denom += e;
      }
      for (const id of ids) probs.set(id, (probs.get(id) ?? 0) / denom);
      loss += -Math.log(Math.max(1e-9, probs.get(target) ?? 1e-9));

      const gradients = ids.map((id) => ({ id, grad: (probs.get(id) ?? 0) - (id === target ? 1 : 0) }));
      for (const a of active) {
        const neuron = weights[a.address];
        if (!neuron) continue;
        const out = neuron[2];
        let dActivation = 0;
        for (const { id, grad } of gradients) dActivation += grad * (out[id] ?? 0);
        for (const { id, grad } of gradients) {
          // Plasticité éparse : l'entraînement crée la synapse vers le jeton
          // correct et ajuste celles qui existent déjà, sans densifier le
          // réseau avec des poids vers tous les jetons écartés.
          if (id !== target && out[id] === undefined) continue;
          if (Math.abs(grad) < 0.002 && id !== target) continue;
          const old = out[id] ?? 0;
          const next = old - lr * (grad * a.activation + 0.0004 * old);
          if (Math.abs(next) < 0.004 && id !== target) delete out[id];
          else out[id] = Math.max(-6, Math.min(6, next));
          updates++;
        }
        // Rétropropagation à travers tanh vers le gain et le biais.
        const dz = dActivation * (1 - a.activation * a.activation);
        neuron[0] = Math.max(0.2, Math.min(2.5, neuron[0] - lr * 0.12 * dz * a.x));
        neuron[1] = Math.max(-1, Math.min(1, neuron[1] - lr * 0.12 * dz));
      }
    }
    const mean = loss / positions.length;
    if (epoch === 0) lossFirst = mean;
    lossLast = mean;
  }
  return { tokens: positions.length, lossFirst, lossLast, updates };
}

/** Élagage : les synapses quasi nulles retournent au zéro implicite. */
export function cleanupWeights(weights: SparseWeights): { activeMicro: number; synapses: number } {
  let synapses = 0;
  for (const address in weights) {
    const neuron = weights[address];
    neuron[0] = Math.round(neuron[0] * 10000) / 10000;
    neuron[1] = Math.round(neuron[1] * 10000) / 10000;
    for (const id in neuron[2]) {
      const v = Math.round(neuron[2][id] * 10000) / 10000;
      if (Math.abs(v) < 0.006) delete neuron[2][id];
      else {
        neuron[2][id] = v;
        synapses++;
      }
    }
    if (!Object.keys(neuron[2]).length) delete weights[address];
  }
  return { activeMicro: Object.keys(weights).length, synapses };
}

export function countWeights(weights: SparseWeights) {
  let synapses = 0;
  for (const address in weights) synapses += Object.keys(weights[address][2]).length;
  return { activeMicro: Object.keys(weights).length, synapses };
}

// ---------------------------------------------------------------------------
// Génération : le réseau principal combine l'expert (ou les experts) au contexte
// ---------------------------------------------------------------------------

export type ExpertChannel = {
  stableId: string;
  weights: SparseWeights;
  weight: number; // part dans la décision, issue des probabilités du routeur
};

export type TokenDecision = {
  tokenId: number;
  token: string;
  probability: number;
  mainLogit: number;
  expertLogit: number;
  activatedMain: number;
  activatedExpert: number;
  candidatesConsidered: number;
  alternatives: { token: string; probability: number }[];
  contributions: {
    source: string;
    address: number;
    label: string;
    activation: number;
    weight: number;
    contribution: number;
  }[];
};

export function generateToken(args: {
  context: string[];
  generated: string[];
  condition: string[];
  vocab: string[];
  frequencies: number[];
  mainWeights: SparseWeights;
  experts: ExpertChannel[];
  temperature: number;
  maxTokens: number;
  rng: Rng;
}): TokenDecision {
  const { context, generated, condition, vocab, frequencies, mainWeights, experts, rng } = args;
  const expertId = experts[0]?.stableId ?? null;
  const features = contextFeatures(context, condition, expertId);

  const mainActive = activate(mainWeights, features, MAIN_MICRO_CAPACITY);
  const mainLogits = forward(mainWeights, mainActive);

  const expertLogits = new Map<number, number>();
  const expertActive: { stableId: string; active: ActiveNeuron[]; weights: SparseWeights; weight: number }[] = [];
  for (const ex of experts) {
    const active = activate(ex.weights, features, EXPERT_MICRO_CAPACITY);
    expertActive.push({ stableId: ex.stableId, active, weights: ex.weights, weight: ex.weight });
    for (const [id, logit] of forward(ex.weights, active)) {
      expertLogits.set(id, (expertLogits.get(id) ?? 0) + logit * ex.weight);
    }
  }

  const combined = new Map<number, number>();
  const MAIN_COEF = 0.5;
  const EXPERT_COEF = 1.08;
  for (const [id, v] of mainLogits) combined.set(id, (combined.get(id) ?? 0) + v * MAIN_COEF);
  for (const [id, v] of expertLogits) combined.set(id, (combined.get(id) ?? 0) + v * EXPERT_COEF);

  if (!combined.size) {
    // Aucune synapse ne répond : on retombe sur les fréquences apprises du corpus.
    frequencies.forEach((f, id) => {
      if (f > 3 && id >= SPECIALS.length) combined.set(id, Math.log(f) * 0.3);
    });
  }

  const recentCounts = new Map<string, number>();
  for (const t of generated.slice(-28)) recentCounts.set(t, (recentCounts.get(t) ?? 0) + 1);
  const lastTwo = context.slice(-2).join("\u0001");
  const seenTrigrams = new Set<string>();
  for (let i = 0; i + 2 < context.length; i++) seenTrigrams.add(context.slice(i, i + 3).join("\u0001"));

  for (const [id, value] of [...combined]) {
    const token = vocab[id];
    if (token === undefined || token === "<bos>" || token === "<reponse>" || token === "<inconnu>") {
      combined.delete(id);
      continue;
    }
    let v = value + Math.log((frequencies[id] ?? 0) + 1) * 0.03;
    if (token === "<fin>") {
      if (generated.length < 10) v -= 6;
      else if (generated.length > args.maxTokens * 0.75) v += 0.8;
    } else {
      const repeat = recentCounts.get(token) ?? 0;
      if (repeat && isContentToken(token)) v -= repeat * 0.5;
      if (repeat >= 3) v -= 1.5;
      if (seenTrigrams.has(`${lastTwo}\u0001${token}`)) v -= 3.2;
      if (/^[.,;:!?]$/.test(token) && /^[.,;:!?]$/.test(context[context.length - 1] ?? "")) v -= 4;
    }
    combined.set(id, v);
  }

  const temperature = Math.max(0.15, Math.min(1.6, args.temperature));
  const ranked = [...combined.entries()].sort((a, b) => b[1] - a[1]).slice(0, 16);
  const max = ranked[0]?.[1] ?? 0;
  let denom = 0;
  const probs = ranked.map(([id, v]) => {
    const e = Math.exp((v - max) / temperature);
    denom += e;
    return { id, e };
  });
  for (const p of probs) p.e /= denom || 1;
  // Échantillonnage par noyau : sans lui, un jeton à 2 % finit toujours par
  // sortir et fait dérailler une phrase entière. On garde la plus petite
  // liste qui couvre 90 % de la probabilité, puis on renormalise.
  let cumulative = 0;
  const nucleus = probs.filter((p, i) => {
    if (i > 0 && cumulative >= 0.9) return false;
    cumulative += p.e;
    return true;
  });
  const nucleusTotal = nucleus.reduce((n, p) => n + p.e, 0) || 1;
  for (const p of nucleus) p.e /= nucleusTotal;
  probs.length = 0;
  probs.push(...nucleus);

  let draw = rng.next();
  let chosen = probs[0];
  for (const p of probs) {
    draw -= p.e;
    if (draw <= 0) {
      chosen = p;
      break;
    }
  }

  const contributions: TokenDecision["contributions"] = [];
  const collect = (source: string, weights: SparseWeights, active: ActiveNeuron[], coef: number) => {
    for (const a of active) {
      const w = weights[a.address]?.[2]?.[chosen.id];
      if (w === undefined) continue;
      contributions.push({
        source,
        address: a.address,
        label: a.labels.join(" + "),
        activation: Math.round(a.activation * 1000) / 1000,
        weight: Math.round(w * 1000) / 1000,
        contribution: Math.round(a.activation * w * coef * 1000) / 1000,
      });
    }
  };
  collect("principal", mainWeights, mainActive, MAIN_COEF);
  for (const ex of expertActive) collect(ex.stableId, ex.weights, ex.active, EXPERT_COEF * ex.weight);
  contributions.sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution));

  return {
    tokenId: chosen.id,
    token: vocab[chosen.id] ?? "<fin>",
    probability: Math.round(chosen.e * 10000) / 10000,
    mainLogit: Math.round((mainLogits.get(chosen.id) ?? 0) * 1000) / 1000,
    expertLogit: Math.round((expertLogits.get(chosen.id) ?? 0) * 1000) / 1000,
    activatedMain: mainActive.length,
    activatedExpert: expertActive.reduce((n, e) => n + e.active.length, 0),
    candidatesConsidered: combined.size,
    alternatives: probs.slice(0, 6).map((p) => ({ token: vocab[p.id] ?? "?", probability: Math.round(p.e * 10000) / 10000 })),
    contributions: contributions.slice(0, 8),
  };
}

/** Probabilités du routeur sur les candidats du voisinage. */
export function softmax(scores: number[], temperature = 0.12): number[] {
  const max = Math.max(...scores, 0);
  const exps = scores.map((s) => Math.exp((s - max) / temperature));
  const sum = exps.reduce((a, b) => a + b, 0) || 1;
  return exps.map((e) => e / sum);
}

export const FUNCTION_INFO: Record<string, { label: string; description: string }> = {
  T: { label: "Texte", description: "Comprend, rédige et explique" },
  R: { label: "Raisonnement", description: "Décompose, compare et déduit" },
  C: { label: "Code", description: "Écrit et corrige des programmes" },
  M: { label: "Mémoire", description: "Retient, retrouve et consolide" },
  V: { label: "Vérification", description: "Contrôle la cohérence et les faits" },
};

export function formatKey(stableId: string, version: number, sessionCode: string, modified: number) {
  return `${stableId}-v${String(version).padStart(2, "0")}-${sessionCode}-mod${String(modified).padStart(2, "0")}`;
}

export function stableIdOf(functionCode: string, number: number) {
  return `${functionCode}-${String(number).padStart(4, "0")}`;
}

export function sessionCodeOf(n: number) {
  return `B${String(n).padStart(4, "0")}`;
}
