import {
  index,
  integer,
  jsonb,
  pgTable,
  real,
  serial,
  text,
  timestamp,
} from "drizzle-orm/pg-core";

/**
 * AXONE — mémoire longue du système.
 *
 * Tout ce qui doit survivre à un redémarrage vit ici : les poids réels du
 * réseau principal et des macro-neurones, l'historique de leurs versions,
 * les documents d'entraînement, et surtout la file de travail d'inférence
 * (unités en attente + paquets de calcul déjà exécutés).
 */

export const modelState = pgTable("model_state", {
  id: integer("id").primaryKey(),
  vocab: jsonb("vocab").$type<string[]>().notNull(),
  tokenFrequencies: jsonb("token_frequencies").$type<number[]>().notNull(),
  mainWeights: jsonb("main_weights").$type<Record<string, [number, number, Record<string, number>]>>().notNull(),
  mainTrainedTokens: integer("main_trained_tokens").notNull().default(0),
  mainLoss: real("main_loss").notNull().default(0),
  sessionCounter: integer("session_counter").notNull().default(0),
  expertCounters: jsonb("expert_counters").$type<Record<string, number>>().notNull().default({}),
  computeProfile: jsonb("compute_profile").$type<Record<string, { unitsPerMs: number; samples: number }>>().notNull().default({}),
  revision: integer("revision").notNull().default(1),
  createdAt: timestamp("created_at", { withTimezone: true }).notNull().defaultNow(),
  updatedAt: timestamp("updated_at", { withTimezone: true }).notNull().defaultNow(),
});

export const experts = pgTable("experts", {
  stableId: text("stable_id").primaryKey(), // ex. T-0042 — l'identité stable apprise par le routeur
  functionCode: text("function_code").notNull(), // T, R, C, M, V
  number: integer("number").notNull(),
  name: text("name").notNull(),
  specialty: text("specialty").notNull(),
  keywords: jsonb("keywords").$type<string[]>().notNull().default([]),
  currentKey: text("current_key").notNull(), // ex. T-0042-v01-B0018-mod05
  version: integer("version").notNull().default(0),
  centroid: jsonb("centroid").$type<number[]>().notNull(),
  weights: jsonb("weights").$type<Record<string, [number, number, Record<string, number>]>>().notNull(),
  microCapacity: integer("micro_capacity").notNull().default(1_000_000),
  activeMicro: integer("active_micro").notNull().default(0),
  synapses: integer("synapses").notNull().default(0),
  trainedTokens: integer("trained_tokens").notNull().default(0),
  documentsCount: integer("documents_count").notNull().default(0),
  uses: integer("uses").notNull().default(0),
  successes: real("successes").notNull().default(0),
  feedbackCount: integer("feedback_count").notNull().default(0),
  totalLatencyMs: real("total_latency_ms").notNull().default(0),
  lastLoss: real("last_loss").notNull().default(0),
  createdAt: timestamp("created_at", { withTimezone: true }).notNull().defaultNow(),
  updatedAt: timestamp("updated_at", { withTimezone: true }).notNull().defaultNow(),
});

export const expertVersions = pgTable(
  "expert_versions",
  {
    id: serial("id").primaryKey(),
    stableId: text("stable_id").notNull(),
    key: text("key").notNull(),
    version: integer("version").notNull(),
    sessionCode: text("session_code").notNull(),
    modifiedCount: integer("modified_count").notNull().default(1),
    note: text("note").notNull().default(""),
    weights: jsonb("weights").$type<Record<string, [number, number, Record<string, number>]>>().notNull(),
    centroid: jsonb("centroid").$type<number[]>().notNull(),
    activeMicro: integer("active_micro").notNull().default(0),
    synapses: integer("synapses").notNull().default(0),
    loss: real("loss").notNull().default(0),
    createdAt: timestamp("created_at", { withTimezone: true }).notNull().defaultNow(),
  },
  (t) => [index("expert_versions_stable_idx").on(t.stableId)],
);

export const trainingSessions = pgTable("training_sessions", {
  id: serial("id").primaryKey(),
  code: text("code").notNull(), // B0018
  kind: text("kind").notNull().default("corpus"),
  modifiedCount: integer("modified_count").notNull().default(0),
  expertIds: jsonb("expert_ids").$type<string[]>().notNull().default([]),
  keys: jsonb("keys").$type<string[]>().notNull().default([]),
  epochs: integer("epochs").notNull().default(1),
  tokens: integer("tokens").notNull().default(0),
  lossBefore: real("loss_before").notNull().default(0),
  lossAfter: real("loss_after").notNull().default(0),
  note: text("note").notNull().default(""),
  createdAt: timestamp("created_at", { withTimezone: true }).notNull().defaultNow(),
});

export const documents = pgTable("documents", {
  id: serial("id").primaryKey(),
  title: text("title").notNull(),
  stableId: text("stable_id"),
  content: text("content").notNull(),
  source: text("source").notNull().default("utilisateur"),
  tokenCount: integer("token_count").notNull().default(0),
  sessionCode: text("session_code").notNull().default(""),
  createdAt: timestamp("created_at", { withTimezone: true }).notNull().defaultNow(),
});

export const inferenceJobs = pgTable("inference_jobs", {
  id: serial("id").primaryKey(),
  prompt: text("prompt").notNull(),
  mode: text("mode").notNull().default("reponse"),
  status: text("status").notNull().default("en_attente"), // en_attente | en_cours | pause | termine | annule | erreur
  priority: integer("priority").notNull().default(5),
  params: jsonb("params").$type<Record<string, unknown>>().notNull().default({}),
  state: jsonb("state").$type<Record<string, unknown>>().notNull().default({}),
  result: text("result").notNull().default(""),
  error: text("error").notNull().default(""),
  totalUnits: integer("total_units").notNull().default(0),
  doneUnits: integer("done_units").notNull().default(0),
  packetCount: integer("packet_count").notNull().default(0),
  chosenExpertId: text("chosen_expert_id"),
  nextAvailableAt: timestamp("next_available_at", { withTimezone: true }),
  createdAt: timestamp("created_at", { withTimezone: true }).notNull().defaultNow(),
  updatedAt: timestamp("updated_at", { withTimezone: true }).notNull().defaultNow(),
  completedAt: timestamp("completed_at", { withTimezone: true }),
});

/** Une unité de travail atomique. Les unités non calculées attendent ici. */
export const workUnits = pgTable(
  "work_units",
  {
    id: serial("id").primaryKey(),
    jobId: integer("job_id").notNull(),
    seq: integer("seq").notNull(),
    phase: text("phase").notNull(), // signal | voisinage | generation | evaluation
    kind: text("kind").notNull(), // encodage | selection | reconnaissance | candidat | token | evaluation
    label: text("label").notNull(),
    status: text("status").notNull().default("en_attente"), // en_attente | termine | ignore
    payload: jsonb("payload").$type<Record<string, unknown>>().notNull().default({}),
    result: jsonb("result").$type<Record<string, unknown> | null>(),
    packetId: integer("packet_id"),
    durationMs: real("duration_ms").notNull().default(0),
    createdAt: timestamp("created_at", { withTimezone: true }).notNull().defaultNow(),
    updatedAt: timestamp("updated_at", { withTimezone: true }).notNull().defaultNow(),
  },
  (t) => [index("work_units_job_idx").on(t.jobId, t.seq)],
);

/** Un paquet de calcul réellement exécuté par l'ordonnanceur. */
export const computePackets = pgTable(
  "compute_packets",
  {
    id: serial("id").primaryKey(),
    jobId: integer("job_id").notNull(),
    number: integer("number").notNull(),
    phase: text("phase").notNull(),
    unitCount: integer("unit_count").notNull().default(0),
    unitSeqs: jsonb("unit_seqs").$type<number[]>().notNull().default([]),
    unitLabels: jsonb("unit_labels").$type<string[]>().notNull().default([]),
    budgetMs: real("budget_ms").notNull().default(0),
    computeMs: real("compute_ms").notNull().default(0),
    cooldownMs: real("cooldown_ms").notNull().default(0),
    predictedUnits: integer("predicted_units").notNull().default(1),
    availablePower: real("available_power").notNull().default(1),
    benchmarkOpsPerMs: real("benchmark_ops_per_ms").notNull().default(0),
    systemLoad: real("system_load").notNull().default(0),
    cores: integer("cores").notNull().default(1),
    memoryMb: real("memory_mb").notNull().default(0),
    reason: text("reason").notNull().default(""),
    createdAt: timestamp("created_at", { withTimezone: true }).notNull().defaultNow(),
  },
  (t) => [index("compute_packets_job_idx").on(t.jobId, t.number)],
);
