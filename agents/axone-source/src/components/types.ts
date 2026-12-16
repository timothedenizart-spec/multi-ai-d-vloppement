export type Expert = {
  stableId: string;
  functionCode: string;
  number: number;
  name: string;
  specialty: string;
  keywords: string[];
  currentKey: string;
  version: number;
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
  createdAt: string;
  updatedAt: string;
  averageLatencyMs: number;
  performance: number;
};

export type JobParams = {
  mode: "reponse" | "continuer";
  maxTokens: number;
  temperature: number;
  powerPercent: number;
  candidateLimit: number;
  priority: number;
  forcedExpertId: string | null;
};

export type JobSummary = {
  id: number;
  prompt: string;
  mode: string;
  status: string;
  priority: number;
  params: JobParams;
  result: string;
  totalUnits: number;
  doneUnits: number;
  packetCount: number;
  chosenExpertId: string | null;
  error: string;
  createdAt: string;
  completedAt: string | null;
};

export type Compute = {
  cores: number;
  load: number;
  loadRatio: number;
  cpuAvailability: number;
  memoryFreeMb: number;
  memoryTotalMb: number;
  processMemoryMb: number;
  memoryFactor: number;
  concurrentJobs: number;
  systemAvailability: number;
  benchmarkOpsPerMs: number;
  platform: string;
  cpuModel: string;
};

export type Session = {
  id: number;
  code: string;
  kind: string;
  modifiedCount: number;
  expertIds: string[];
  keys: string[];
  epochs: number;
  tokens: number;
  lossBefore: number;
  lossAfter: number;
  note: string;
  createdAt: string;
};

export type AppState = {
  model: {
    vocabulary: number;
    mainActiveMicro: number;
    mainSynapses: number;
    mainCapacity: number;
    expertCapacity: number;
    mainTrainedTokens: number;
    mainLoss: number;
    sessionCounter: number;
    revision: number;
    computeProfile: Record<string, { unitsPerMs: number; samples: number }>;
    embeddingDim: number;
  };
  experts: Expert[];
  jobs: JobSummary[];
  sessions: Session[];
  documents: {
    id: number;
    title: string;
    stableId: string | null;
    preview: string;
    source: string;
    tokenCount: number;
    sessionCode: string;
    createdAt: string;
  }[];
  queue: { waitingUnits: number; packetsExecuted: number; computeMsTotal: number };
  compute: Compute;
};

export type Candidate = {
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

export type Decision = {
  index: number;
  tokenId: number;
  token: string;
  probability: number;
  mainLogit: number;
  expertLogit: number;
  activatedMain: number;
  activatedExpert: number;
  candidatesConsidered: number;
  durationMs: number;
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

export type JobState = {
  tokens?: string[];
  signal?: number[];
  keywords?: string[];
  unknownTokens?: string[];
  family?: string;
  familyScores?: { code: string; label: string; score: number; bestExpertId: string }[];
  firstCandidate?: Candidate;
  anchor?: Candidate;
  candidateIds?: string[];
  scores?: Candidate[];
  ranked?: Candidate[];
  chosen?: { stableId: string; name: string; currentKey: string; weight: number; probability: number; score: number }[];
  routingNote?: string;
  fallback?: boolean;
  generated?: string[];
  decisions?: Decision[];
  generationDone?: boolean;
  finishReason?: string;
  evaluation?: Record<string, string | number>;
  feedback?: { rating: string; at: string; note: string; sessionCode?: string; key?: string };
  computeMsTotal?: number;
};

export type WorkUnit = {
  id: number;
  seq: number;
  phase: string;
  kind: string;
  label: string;
  status: string;
  packetId: number | null;
  durationMs: number;
  result: Record<string, unknown> | null;
};

export type Packet = {
  id: number;
  jobId: number;
  number: number;
  phase: string;
  unitCount: number;
  unitSeqs: number[];
  unitLabels: string[];
  budgetMs: number;
  computeMs: number;
  cooldownMs: number;
  predictedUnits: number;
  availablePower: number;
  benchmarkOpsPerMs: number;
  systemLoad: number;
  cores: number;
  memoryMb: number;
  reason: string;
  createdAt: string;
};

export type JobDetail = {
  job: JobSummary & { state: JobState; nextAvailableAt: string | null };
  units: WorkUnit[];
  packets: Packet[];
};

export const FUNCTION_META: Record<string, { label: string; color: string; soft: string }> = {
  T: { label: "Texte", color: "#c8f169", soft: "rgba(200,241,105,.12)" },
  R: { label: "Raisonnement", color: "#ff8a3d", soft: "rgba(255,138,61,.13)" },
  C: { label: "Code", color: "#63d8e8", soft: "rgba(99,216,232,.12)" },
  M: { label: "Mémoire", color: "#f2c14e", soft: "rgba(242,193,78,.13)" },
  V: { label: "Vérification", color: "#ff7a9e", soft: "rgba(255,122,158,.13)" },
};

export const PHASE_META: Record<string, { label: string; color: string }> = {
  signal: { label: "Signal et routage", color: "#63d8e8" },
  voisinage: { label: "Voisinage", color: "#f2c14e" },
  generation: { label: "Génération", color: "#c8f169" },
  evaluation: { label: "Évaluation", color: "#ff7a9e" },
};

export const STATUS_META: Record<string, string> = {
  en_attente: "En attente",
  en_cours: "En cours",
  pause: "En pause",
  termine: "Terminé",
  annule: "Annulé",
  erreur: "Erreur",
  ignore: "Devenu inutile",
};

export const fmt = (n: number) => new Intl.NumberFormat("fr-FR").format(Math.round(n));
export const pct = (n: number, digits = 0) => `${(n * 100).toFixed(digits).replace(".", ",")} %`;
export const dec = (n: number, digits = 2) => n.toFixed(digits).replace(".", ",").replace("-", "−");
export const date = (s: string) =>
  new Intl.DateTimeFormat("fr-FR", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" }).format(new Date(s));

export async function api<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, {
    ...init,
    headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
  });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.error ?? `Le serveur a répondu ${response.status}.`);
  return data as T;
}
