#!/usr/bin/env node
// orchestrate.mjs — couche de COORDINATION d'agents de code.
// Aucun réseau, aucune clé, aucune dépendance : le script ne parle à aucun modèle.
// Il découpe, distribue, valide, tient les portes de contrôle et applique l'intégration.
//
//   init      -> crée l'état + le squelette de tâches à remplir
//   ready     -> importe les consignes et vérifie qu'aucune n'est vide
//   prompt    -> imprime la consigne complète d'un agent (worker, merger, fixer, integrator)
//   submit    -> enregistre un livrable et le valide contre son contrat
//   status    -> avancement, portes, blocages
//   merge     -> assemble le code des agents dans merged.md (déterministe)
//   verify    -> importe l'audit (verdict + bugs) du vérificateur
//   fix       -> 3 correcteurs par bug, puis arbitrage
//   apply     -> écrit les fichiers proposés dans le projet réel (sauvegardes)
//   report    -> rapport Markdown de la campagne

import { readFileSync, writeFileSync, mkdirSync, existsSync, copyFileSync, readdirSync } from "node:fs";
import { resolve, join, dirname } from "node:path";

const A = process.argv.slice(2);
const CMD = A[0] || "help";
const SUB = A[1] && !A[1].startsWith("--") ? A[1] : "";
const has = (n) => A.includes(`--${n}`);
function flag(name, fallback) {
  const i = A.indexOf(`--${name}`);
  if (i === -1) return fallback;
  const v = A[i + 1];
  if (v === undefined || v.startsWith("--")) return true;
  return v;
}
const clamp = (n, lo, hi) => Math.max(lo, Math.min(Number.isFinite(n) ? n : lo, hi));
function die(msg, code = 2) {
  console.error(msg);
  process.exit(code);
}

const OUT = String(flag("out", ".orch"));
const DIR = resolve(OUT);

// ---------------------------------------------------------------------------
// Le protocole : mêmes règles pour tous les agents, quels qu'ils soient.
// ---------------------------------------------------------------------------
const RULES = [
  "Une seule micro-tâche par livrable : pas de plan, pas de digression, pas de préambule.",
  "N'invente jamais un fichier, une API, une fonction ou une ligne : écris « MANQUE: … ».",
  "Tout code doit être complet et exécutable tel quel : pas de pseudo-code, pas de « … ».",
  "Pour un fichier fourni, cite fichier:ligne ; jamais de citation inventée.",
  "Aucun secret, aucune clé, aucun .env, aucune donnée personnelle dans le livrable.",
  "Aucune dépendance ni changement d'API publique qui n'a pas été demandé.",
  "Le livrable doit être auto-suffisant : personne ne posera de question de suivi.",
  "Impossible avec le contexte reçu : écris exactement « BLOQUÉ: <raison> » et rien d'autre.",
  "Termine par « LIVRABLE: … » puis « RISQUE: … ».",
  "Ne touche pas aux fichiers hors de ton périmètre ; signale-les comme « HORS PÉRIMÈTRE: … ».",
];
const RULES_TEXT = RULES.map((r, i) => `${i + 1}. ${r}`).join("\n");

const STRATEGIES = [
  "patch minimal : une seule cause corrigée, aucune autre ligne touchée",
  "patch robuste : garde-fous et cas limites, comportement conservé",
  "test d'abord : un test qui reproduit le bug, puis le patch validé par ce test",
];

const CONTRACTS = {
  worker: `Livrable attendu : Markdown, la réponse utile directement (code complet dans des blocs \`\`\`), 400 mots max hors code.
Dernières lignes : « LIVRABLE: … » puis « RISQUE: … ».
Aucun livrable exploitable : « BLOQUÉ: <raison> ».`,
  merger: `Livrable attendu : un seul document fusionné, sans doublon, gardant la version la plus complète de chaque bloc de code et les chemins de fichiers.
Dernière ligne : « FICHIERS: chemin1, chemin2 ».`,
  verifier: `Livrable attendu : JSON strict, sans texte autour.
{"verdict":"ok|bugs","summary":"<1 phrase>","bugs":[{"id":"B1","severity":"BLOQUANT|IMPORTANT|DETAIL","file":"<chemin>","description":"<ce qui casse>","fix":"<correctif attendu>"}]}
Un bug n'est signalé que s'il est décrit précisément. Pas de remarque de style.`,
  fixer: `Livrable attendu : le bloc de code corrigé (avant/après), rien d'autre, et une dernière ligne « VÉRIFICATION: <comment vérifier> ».
Tu ne corriges que le bug désigné : aucune refonte, aucune dépendance nouvelle.`,
  picker: `Livrable attendu : JSON strict {"chosen":1,"reason":"<1 phrase>","risks":"<1 phrase>"}.`,
  integrator: `Livrable attendu : JSON strict, sans texte autour.
{"files":[{"path":"src/exemple.ts","action":"create|overwrite","content":"<contenu complet>","reason":"<1 phrase>"}]}
Chemins relatifs uniquement : pas de chemin absolu, pas de « .. », pas de .env, pas de node_modules. Contenu complet, jamais partiel.`,
};

function header(role, extra) {
  return [
    `# RÔLE : ${role.toUpperCase()}${extra ? ` — ${extra}` : ""}`,
    ``,
    `## Règles du protocole (les mêmes pour tous les agents)`,
    RULES_TEXT,
    ``,
    `## Contrat de sortie`,
    CONTRACTS[role] || CONTRACTS.worker,
  ].join("\n");
}

// ---------------------------------------------------------------------------
// État
// ---------------------------------------------------------------------------
const statePath = join(DIR, "state.json");

function load() {
  if (!existsSync(statePath)) die(`aucun état dans ${DIR} : lance d'abord \`orchestrate init --goal "..."\``);
  return JSON.parse(readFileSync(statePath, "utf8"));
}
function save(s) {
  writeFileSync(statePath, JSON.stringify(s, null, 2), "utf8");
}
function nowIso() {
  return new Date().toISOString();
}

function readContext(paths, cap = 8000) {
  const parts = [];
  let total = 0;
  for (const raw of paths) {
    const p = String(raw).trim();
    if (!p || /(^|[\\/])\.env(\.|$)/.test(p)) continue;
    try {
      let text = readFileSync(resolve(p), "utf8");
      if (text.includes("\u0000")) continue;
      if (text.length > cap) text = text.slice(0, cap) + "\n[...tronqué...]";
      if (total + text.length > cap * 6) break;
      total += text.length;
      parts.push(`--- ${p} ---\n${text}`);
    } catch { /* absent : ignoré */ }
  }
  return parts.join("\n\n");
}

function validateDeliverable(text) {
  const issues = [];
  const warnings = [];
  if (!String(text).trim()) issues.push("livrable vide");
  if (/^BLOQU[ÉE]\s*:/im.test(text) && String(text).trim().length < 400) issues.push("agent bloqué (BLOQUÉ)");
  if (!/^LIVRABLE\s*:/im.test(text)) warnings.push("ligne « LIVRABLE: » absente");
  if (!/^RISQUE\s*:/im.test(text)) warnings.push("ligne « RISQUE: » absente");
  if (text.length < 40) warnings.push("livrable très court");
  return { issues, warnings };
}

function safeRel(target, rel) {
  const clean = String(rel || "").replace(/\\/g, "/").trim().replace(/^\.\//, "");
  if (!clean || clean.startsWith("/") || /^[A-Za-z]:/.test(clean)) return null;
  if (clean.split("/").includes("..")) return null;
  if (/(^|\/)\.env(\.|$)/.test(clean)) return null;
  if (/(^|\/)(node_modules|\.git)(\/|$)/.test(clean)) return null;
  return resolve(target, clean);
}

const SKIP_DIRS = new Set(["node_modules", ".git", "dist", "build", ".next", ".freebuff", "coverage", ".orch"]);
function listTarget(dir, limit = 200) {
  const out = [];
  const walk = (d, prefix) => {
    let entries = [];
    try { entries = readdirSync(d, { withFileTypes: true }); } catch { return; }
    for (const e of entries) {
      if (out.length >= limit) return;
      if (SKIP_DIRS.has(e.name)) continue;
      const rel = prefix ? `${prefix}/${e.name}` : e.name;
      if (e.isDirectory()) walk(join(d, e.name), rel);
      else out.push(rel);
    }
  };
  walk(dir, "");
  return out;
}

// ---------------------------------------------------------------------------
// init
// ---------------------------------------------------------------------------
function cmdInit() {
  const goal = flag("goal");
  if (!goal || goal === true) die('--goal "..." obligatoire');
  if (existsSync(statePath) && !has("force")) die(`état déjà présent (${statePath}) : --force pour repartir de zéro`);

  const teams = clamp(Number(flag("teams", 10)), 1, 20);
  const workers = clamp(Number(flag("workers", 100)), 2, 200);
  const perTeam = Math.ceil(workers / teams);
  const files = String(flag("files", "") || "").split(",").map((s) => s.trim()).filter(Boolean);

  mkdirSync(DIR, { recursive: true });
  const tasks = [];
  for (let t = 1; t <= teams; t++) {
    for (let i = 1; i <= perTeam; i++) {
      tasks.push({
        id: `T${t}-${String(i).padStart(2, "0")}`,
        team: `T${t}`,
        title: "",
        prompt: "",
        acceptance: "",
        status: "pending",
        attempts: 0,
        output: null,
      });
    }
  }
  const state = {
    version: 1,
    goal: String(goal),
    files,
    createdAt: nowIso(),
    budget: {
      teams,
      workers: tasks.length,
      mergers: clamp(Number(flag("mergers", 15)), 0, 30),
      fixers: 3,
      integrators: clamp(Number(flag("integrators", 6)), 0, 12),
      maxBugs: clamp(Number(flag("max-bugs", 5)), 0, 10),
    },
    gates: { ready: false, production: false, merge: false, verification: false, corrections: false, integration: false },
    tasks,
    bugs: [],
    verification: null,
    proposals: [],
  };
  save(state);
  writeFileSync(join(DIR, "tasks.json"), JSON.stringify({ goal: state.goal, tasks }, null, 2), "utf8");
  writeFileSync(join(DIR, "RULES.md"), `# Règles du protocole\n\n${RULES_TEXT}\n`, "utf8");

  console.log(`# Campagne initialisée — ${DIR}`);
  console.log(`objectif : ${state.goal}`);
  console.log(`tâches   : ${tasks.length} (${teams} équipes × ${perTeam})`);
  console.log(`budget   : ${state.budget.mergers} fusionneurs, ${state.budget.fixers} correcteurs/bug, ${state.budget.integrators} intégrateurs, ${state.budget.maxBugs} bugs max`);
  console.log(`\nÀ faire maintenant : remplir ${OUT}/tasks.json (title, prompt, acceptance), puis \`orchestrate ready\`.`);
}

// ---------------------------------------------------------------------------
// ready
// ---------------------------------------------------------------------------
function cmdReady() {
  const s = load();
  const file = join(DIR, "tasks.json");
  if (!existsSync(file)) die(`${file} absent`);
  let parsed;
  try { parsed = JSON.parse(readFileSync(file, "utf8")); } catch (e) { die(`tasks.json invalide : ${e.message}`); }
  const incoming = Array.isArray(parsed?.tasks) ? parsed.tasks : [];
  if (!incoming.length) die("tasks.json ne contient aucune tâche");

  const keep = new Map(s.tasks.map((t) => [t.id, t]));
  const incomplete = [];
  const merged = [];
  for (const raw of incoming) {
    const id = String(raw?.id || "").trim();
    if (!id) { incomplete.push("(tâche sans id)"); continue; }
    const old = keep.get(id) || {};
    const task = {
      id,
      team: String(raw?.team || old.team || "T1"),
      title: String(raw?.title || "").trim(),
      prompt: String(raw?.prompt || "").trim(),
      acceptance: String(raw?.acceptance || "").trim(),
      status: old.status || "pending",
      attempts: old.attempts || 0,
      output: old.output || null,
    };
    if (task.prompt.length < 30 || !task.title) incomplete.push(id);
    merged.push(task);
  }
  s.tasks = merged;
  if (incomplete.length) {
    s.gates.ready = false;
    save(s);
    console.error(`[!] ${incomplete.length}/${merged.length} tâche(s) sans consigne suffisante (title + prompt ≥ 30 car.) :`);
    console.error(`  ${incomplete.slice(0, 8).join(", ")}${incomplete.length > 8 ? " …" : ""}`);
    console.error(`\nAucun agent ne démarrera sur une consigne vide. Complète ${OUT}/tasks.json puis relance.`);
    process.exit(2);
  }
  s.gates.ready = true;
  s.budget.workers = merged.length;
  save(s);
  console.log(`[ok] ${merged.length} consignes importées — la production peut démarrer.`);
  console.log(`\nProchaine consigne : \`orchestrate prompt\` (première tâche en attente).`);
}

// ---------------------------------------------------------------------------
// prompt
// ---------------------------------------------------------------------------
function doneOutputs(s) {
  return s.tasks.filter((t) => t.status === "done" && t.output && existsSync(t.output));
}

function cmdPrompt() {
  const s = load();
  const role = String(flag("role", "worker"));
  const ctx = readContext(s.files);

  if (role === "worker") {
    const id = flag("id");
    let task;
    if (id === true) die("--id T1-01 attendu (valeur manquante)");
    if (typeof id === "string") task = s.tasks.find((t) => t.id === id);
    else task = s.tasks.find((t) => t.status === "pending");
    if (!task) die("aucune tâche en attente — voir `orchestrate status`");
    if (!task.prompt.trim()) die(`${task.id} n'a pas de consigne : remplis tasks.json puis \`orchestrate ready\``);
    task.status = "inflight";
    task.attempts += 1;
    save(s);
    console.log(header("worker", `${task.id} — ${task.title || "sans titre"}`));
    console.log(`\n## Objectif global\n${s.goal}`);
    console.log(`\n## Équipe\n${task.team}`);
    console.log(`\n## Micro-tâche ${task.id}\n${task.prompt}`);
    console.log(`\n## Critère d'acceptation\n${task.acceptance || "(non précisé : livrable concret et vérifiable)"}`);
    if (ctx) console.log(`\n## Contexte fourni\n${ctx}`);
    console.log(`\n## Retour\nEnregistre le livrable puis : \`orchestrate submit --id ${task.id} --file <fichier>\`.`);
    return;
  }

  if (role === "merger") {
    const shard = clamp(Number(flag("shard", 1)), 1, s.budget.mergers || 1);
    const total = s.budget.mergers || 1;
    const done = doneOutputs(s);
    if (!done.length) die("aucun livrable terminé à fusionner");
    const mine = done.filter((_, i) => i % total === shard - 1);
    console.log(header("merger", `fragment ${shard}/${total} — ${mine.length} livrable(s)`));
    console.log(`\n## Objectif global\n${s.goal}`);
    console.log(`\n## Livrables à fusionner\n`);
    for (const t of mine) {
      const body = readFileSync(t.output, "utf8");
      console.log(`### ${t.id} — ${t.title || "sans titre"} (${t.team})\n${body.slice(0, 6000)}\n`);
    }
    console.log(`\n## Retour\n\`orchestrate submit --role merger --shard ${shard} --file <fichier>\`.`);
    return;
  }

  if (role === "verifier") {
    const mergedFile = join(DIR, "merged.md");
    if (!existsSync(mergedFile)) die("aucun merged.md : lance `orchestrate merge` d'abord");
    console.log(header("verifier", "audit du code consolidé"));
    console.log(`\n## Objectif\n${s.goal}`);
    if (ctx) console.log(`\n## Code existant du projet\n${ctx}`);
    console.log(`\n## Code consolidé par la fusion\n${readFileSync(mergedFile, "utf8").slice(0, 120000)}`);
    console.log(`\n## Retour\nEnregistre le JSON puis : \`orchestrate verify --file <verdict.json>\`.`);
    return;
  }

  if (role === "fixer") {
    const bugId = String(flag("bug", ""));
    const strategy = clamp(Number(flag("strategy", 1)), 1, 3);
    const bug = s.bugs.find((b) => b.id === bugId);
    if (!bug) die(`bug inconnu : ${bugId || "(vide)"} — voir \`orchestrate status\``);
    console.log(header("fixer", `${bug.id} — stratégie ${strategy}/3`));
    console.log(`\n## Stratégie imposée\n${STRATEGIES[strategy - 1]}`);
    console.log(`\n## Bug ${bug.id} (${bug.severity || "non classé"}) — ${bug.file || "fichier inconnu"}\n${bug.description}\n\nCorrectif attendu : ${bug.fix || "(non précisé)"}`);
    const mergedFile = join(DIR, "merged.md");
    if (existsSync(mergedFile)) console.log(`\n## Code concerné\n${readFileSync(mergedFile, "utf8").slice(0, 60000)}`);
    bug.status = "fixing";
    save(s);
    console.log(`\n## Retour\n\`orchestrate fix submit --bug ${bug.id} --strategy ${strategy} --file <fichier>\`.`);
    return;
  }

  if (role === "picker") {
    const bugId = String(flag("bug", ""));
    const bug = s.bugs.find((b) => b.id === bugId);
    if (!bug) die(`bug inconnu : ${bugId}`);
    const patches = (bug.patches || []).filter((p) => p.text);
    if (patches.length < 2) die(`${bug.id} : il faut au moins 2 correctifs pour arbitrer (${patches.length} reçu(s))`);
    console.log(header("picker", bug.id));
    console.log(`\n## Bug\n${bug.description}`);
    patches.forEach((p, i) => console.log(`\n### Correctif ${i + 1} (stratégie ${p.strategy} — ${STRATEGIES[p.strategy - 1]})\n${p.text.slice(0, 6000)}`));
    console.log(`\n## Retour\n\`orchestrate fix pick --bug ${bug.id} --strategy <n>\`.`);
    return;
  }

  if (role === "integrator") {
    const slice = clamp(Number(flag("slice", 1)), 1, s.budget.integrators || 1);
    const total = s.budget.integrators || 1;
    const target = String(flag("target", "."));
    const tree = listTarget(resolve(target), 200);
    const mine = tree.filter((_, i) => i % total === slice - 1);
    const mergedFile = join(DIR, "merged.md");
    if (!existsSync(mergedFile)) die("aucun merged.md : lance `orchestrate merge` d'abord");
    console.log(header("integrator", `périmètre ${slice}/${total} — ${mine.length} fichier(s)`));
    console.log(`\n## Objectif\n${s.goal}`);
    console.log(`\n## Arborescence réelle (${tree.length} fichiers, ton périmètre = ${mine.length})\n${mine.join("\n") || "(projet vide)"}`);
    console.log(`\n## Code consolidé\n${readFileSync(mergedFile, "utf8").slice(0, 60000)}`);
    const fixes = s.bugs.filter((b) => b.chosen).map((b) => `### ${b.id} — ${b.file || "?"}\n${b.chosen}`).join("\n\n");
    if (fixes) console.log(`\n## Correctifs retenus\n${fixes.slice(0, 60000)}`);
    console.log(`\n## Retour\nÉcris {"files":[…]} puis \`orchestrate apply --file <proposals.json> --target ${target}\`.`);
    return;
  }

  die(`rôle inconnu : ${role} (worker, merger, verifier, fixer, picker, integrator)`);
}

// ---------------------------------------------------------------------------
// submit
// ---------------------------------------------------------------------------
function cmdSubmit() {
  const s = load();
  const role = String(flag("role", "worker"));
  const file = flag("file");
  if (!file || file === true) die("--file <fichier> obligatoire");
  if (!existsSync(String(file))) die(`fichier introuvable : ${file}`);
  const text = readFileSync(String(file), "utf8");

  if (role === "merger") {
    const shard = clamp(Number(flag("shard", 1)), 1, s.budget.mergers || 1);
    const dest = join(DIR, "merged", `m${String(shard).padStart(2, "0")}.md`);
    mkdirSync(dirname(dest), { recursive: true });
    writeFileSync(dest, text, "utf8");
    console.log(`[ok] fragment ${shard} enregistré : ${dest} (${text.length} car.)`);
    if (!/^FICHIERS\s*:/im.test(text)) console.log("[!] ligne « FICHIERS: » absente — la fusion ne pourra pas lister les chemins de ce fragment");
    return;
  }
  if (role === "verifier") return;

  const id = String(flag("id", ""));
  const task = s.tasks.find((t) => t.id === id);
  if (!task) die(`tâche inconnue : ${id || "(vide)"} — --id T1-01`);
  const { issues, warnings } = validateDeliverable(text);
  if (issues.length) {
    task.status = /bloqu/i.test(issues.join(" ")) ? "blocked" : "failed";
    task.attempts += 1;
    save(s);
    die(`[refusé] ${task.id} : ${issues.join(" ; ")} — la tâche repasse en ${task.status}`, 3);
  }
  const dest = join(DIR, "outputs", `${id}.md`);
  mkdirSync(dirname(dest), { recursive: true });
  writeFileSync(dest, text, "utf8");
  task.output = dest;
  task.status = "done";
  save(s);
  const left = s.tasks.filter((t) => t.status !== "done").length;
  console.log(`[ok] ${task.id} validé (${text.length} car.) — ${s.tasks.length - left}/${s.tasks.length} livrables`);
  if (warnings.length) console.log(`[!] ${warnings.join(" ; ")}`);
  if (!left) {
    s.gates.production = true;
    save(s);
    console.log(`\n[porte] production terminée → \`orchestrate merge\` puis les ${s.budget.mergers} fusionneurs.`);
  }
}

// ---------------------------------------------------------------------------
// status
// ---------------------------------------------------------------------------
function cmdStatus() {
  const s = load();
  const counts = s.tasks.reduce((m, t) => ((m[t.status] = (m[t.status] || 0) + 1), m), {});
  const done = counts.done || 0;
  const openBugs = s.bugs.filter((b) => b.status !== "resolved").length;

  console.log(`# ${s.goal}`);
  console.log(`\n## Production — ${done}/${s.tasks.length}`);
  for (const [k, v] of Object.entries(counts)) console.log(`- ${k}: ${v}`);
  const blocked = s.tasks.filter((t) => t.status === "blocked" || t.status === "failed");
  if (blocked.length) console.log(`\n### À reprendre\n${blocked.slice(0, 10).map((t) => `- ${t.id} (${t.status}) — reprendre : orchestrate prompt --id ${t.id}`).join("\n")}`);

  console.log(`\n## Portes`);
  const gate = (name, ok, hint) => console.log(`- ${name}: ${ok ? "ouverte" : "fermée"}${!ok && hint ? ` — ${hint}` : ""}`);
  gate("consignes prêtes", s.gates.ready, "remplir tasks.json puis `orchestrate ready`");
  gate("production", s.gates.production, `${s.tasks.length - done} livrable(s) manquant(s)`);
  gate("fusion", s.gates.merge, "`orchestrate merge`");
  gate("vérification", s.gates.verification, "`orchestrate prompt --role verifier` puis `verify --file`");
  gate("corrections", s.bugs.length ? openBugs === 0 && s.gates.corrections : true, `${openBugs} bug(s) non résolu(s)`);
  gate("intégration", s.gates.integration, `${s.proposals.length} fichier(s) proposé(s)`);

  if (s.bugs.length) {
    console.log(`\n## Bugs`);
    for (const b of s.bugs) {
      const patches = (b.patches || []).length;
      console.log(`- ${b.id} [${b.severity || "?"}] ${b.file || "?"} — ${b.status}${patches ? `, ${patches}/3 correctif(s)` : ""}${b.chosen ? ", retenu" : ""}`);
    }
  }
  const mergedFile = join(DIR, "merged.md");
  if (existsSync(mergedFile)) console.log(`\n## Fusion\n${mergedFile} (${readFileSync(mergedFile, "utf8").length} car.)`);
  console.log(`\n## Suivant`);
  const next = s.tasks.find((t) => t.status === "pending");
  if (!s.gates.ready) console.log("- remplir tasks.json puis `orchestrate ready`");
  else if (next) console.log(`- \`orchestrate prompt\` (${next.id})`);
  else if (!s.gates.merge) console.log("- `orchestrate merge`");
  else if (!s.gates.verification) console.log("- `orchestrate prompt --role verifier`");
  else if (openBugs) console.log(`- corriger ${openBugs} bug(s) : \`orchestrate prompt --role fixer --bug ${s.bugs.find((b) => b.status !== "resolved").id} --strategy 1\``);
  else if (!s.proposals.length) console.log("- `orchestrate prompt --role integrator --slice 1`");
  else console.log("- `orchestrate apply --file <proposals.json> --target . --write`");
}

// ---------------------------------------------------------------------------
// merge
// ---------------------------------------------------------------------------
function cmdMerge() {
  const s = load();
  const done = doneOutputs(s);
  if (!done.length) die("aucun livrable à fusionner");
  const missing = s.tasks.length - done.length;

  const fragments = [];
  const mergedDir = join(DIR, "merged");
  if (existsSync(mergedDir)) {
    for (const f of readdirSync(mergedDir).filter((x) => /^m\d+\.md$/.test(x)).sort()) {
      fragments.push({ name: f, text: readFileSync(join(mergedDir, f), "utf8") });
    }
  }
  const body = fragments.length
    ? fragments.map((f) => `## ${f.name}\n\n${f.text}`).join("\n\n")
    : done.map((t) => `## ${t.id} — ${t.title || "sans titre"} (${t.team})\n\n${readFileSync(t.output, "utf8")}`).join("\n\n");

  const header = [
    `# Code consolidé`,
    ``,
    `- objectif : ${s.goal}`,
    `- livrables : ${done.length}/${s.tasks.length}`,
    `- fragments de fusion : ${fragments.length}`,
    missing ? `- [!] ${missing} livrable(s) manquant(s) : le code peut être incomplet` : `- complet`,
    ``,
  ].join("\n");
  const file = join(DIR, "merged.md");
  writeFileSync(file, `${header}\n${body}`, "utf8");

  const paths = new Set();
  for (const m of body.matchAll(/^FICHIERS\s*:\s*(.+)$/gim)) {
    m[1].split(",").map((x) => x.trim()).filter(Boolean).forEach((p) => paths.add(p));
  }
  writeFileSync(join(DIR, "merged.files.json"), JSON.stringify([...paths], null, 2), "utf8");

  s.gates.merge = true;
  save(s);
  console.log(`[ok] ${file} — ${done.length} livrable(s), ${fragments.length} fragment(s), ${paths.size} chemin(s) listé(s)`);
  if (missing) console.log(`[!] ${missing} tâche(s) non terminée(s) : la fusion est partielle.`);
  console.log(`\nSuivant : \`orchestrate prompt --role verifier\`.`);
}

// ---------------------------------------------------------------------------
// verify
// ---------------------------------------------------------------------------
function cmdVerify() {
  const s = load();
  const file = flag("file");
  if (!file || file === true) die("--file <verdict.json> obligatoire");
  if (!existsSync(String(file))) die(`fichier introuvable : ${file}`);
  let v;
  try { v = JSON.parse(readFileSync(String(file), "utf8")); } catch (e) { die(`JSON invalide : ${e.message}`); }
  const verdict = String(v?.verdict || "").toLowerCase();
  if (!["ok", "bugs"].includes(verdict)) die('champ "verdict" attendu : "ok" ou "bugs"');

  const incoming = Array.isArray(v?.bugs) ? v.bugs : [];
  if (verdict === "bugs" && !incoming.length) die('verdict "bugs" sans bug décrit : incohérent, audit refusé');

  s.verification = { verdict, summary: String(v?.summary || ""), at: nowIso() };
  s.bugs = incoming.slice(0, s.budget.maxBugs || 10).map((b, i) => ({
    id: String(b?.id || `B${i + 1}`),
    severity: String(b?.severity || "IMPORTANT"),
    file: String(b?.file || ""),
    description: String(b?.description || ""),
    fix: String(b?.fix || ""),
    status: "open",
    patches: [],
    chosen: null,
  }));
  s.gates.verification = true;
  s.gates.corrections = s.bugs.length === 0;
  save(s);

  if (!s.bugs.length) {
    console.log(`[ok] verdict=ok — aucune correction nécessaire.`);
    console.log(`\nSuivant : \`orchestrate prompt --role integrator --slice 1\`.`);
    return;
  }
  console.log(`[vérif] ${s.bugs.length} bug(s) retenu(s) (max ${s.budget.maxBugs}) :`);
  for (const b of s.bugs) console.log(`- ${b.id} [${b.severity}] ${b.file || "?"} — ${b.description.slice(0, 90)}`);
  console.log(`\nPour chaque bug : 3 correcteurs (\`orchestrate prompt --role fixer --bug ${s.bugs[0].id} --strategy 1|2|3\`), puis \`fix pick\`.`);
}

// ---------------------------------------------------------------------------
// fix
// ---------------------------------------------------------------------------
function cmdFix() {
  const s = load();
  const bugId = String(flag("bug", ""));
  const bug = s.bugs.find((b) => b.id === bugId);
  if (!bug) die(`bug inconnu : ${bugId || "(vide)"}`);

  if (SUB === "submit") {
    const file = flag("file");
    const strategy = clamp(Number(flag("strategy", 1)), 1, 3);
    if (!file || file === true) die("--file <fichier> obligatoire");
    if (!existsSync(String(file))) die(`fichier introuvable : ${file}`);
    const text = readFileSync(String(file), "utf8");
    if (text.trim().length < 20) die("correctif vide ou trop court");
    bug.patches = (bug.patches || []).filter((p) => p.strategy !== strategy);
    bug.patches.push({ strategy, text, at: nowIso() });
    bug.status = "fixing";
    save(s);
    console.log(`[ok] ${bug.id} : correctif ${strategy}/3 enregistré (${bug.patches.length}/3)`);
    if (bug.patches.length === 3) console.log(`\nLes 3 correctifs sont là : \`orchestrate prompt --role picker --bug ${bug.id}\`.`);
    return;
  }

  if (SUB === "pick") {
    const strategy = clamp(Number(flag("strategy", 0)), 0, 3);
    const patch = (bug.patches || []).find((p) => p.strategy === strategy);
    if (!patch) die(`aucun correctif de stratégie ${strategy} pour ${bug.id} (reçus : ${(bug.patches || []).map((p) => p.strategy).join(", ") || "aucun"})`);
    bug.chosen = patch.text;
    bug.chosenStrategy = strategy;
    bug.status = "resolved";
    const open = s.bugs.filter((b) => b.status !== "resolved").length;
    s.gates.corrections = open === 0;
    save(s);
    console.log(`[ok] ${bug.id} → correctif ${strategy} retenu. ${open} bug(s) restant(s).`);
    if (!open) console.log(`\n[porte] corrections terminées → intégration.`);
    return;
  }

  die("sous-commande attendue : `fix submit` ou `fix pick`");
}

// ---------------------------------------------------------------------------
// apply
// ---------------------------------------------------------------------------
function cmdApply() {
  const s = load();
  const file = flag("file");
  if (!file || file === true) die("--file <proposals.json> obligatoire");
  if (!existsSync(String(file))) die(`fichier introuvable : ${file}`);
  let parsed;
  try { parsed = JSON.parse(readFileSync(String(file), "utf8")); } catch (e) { die(`JSON invalide : ${e.message}`); }
  const files = (Array.isArray(parsed) ? parsed : parsed?.files || []).filter((f) => f && f.path);
  if (!files.length) die("aucun fichier proposé");

  const target = resolve(String(flag("target", ".")));
  const write = has("write");
  const byPath = new Map();
  for (const f of files) {
    const p = String(f.path).replace(/\\/g, "/");
    if (!byPath.has(p)) byPath.set(p, []);
    byPath.get(p).push(f);
  }

  const planned = [], refused = [], conflicts = [];
  for (const [rel, arr] of byPath) {
    const distinct = new Set(arr.map((x) => String(x.content ?? "")));
    if (distinct.size > 1) { conflicts.push(rel); continue; }
    const abs = safeRel(target, rel);
    if (!abs) { refused.push(`${rel} (chemin refusé)`); continue; }
    const content = String(arr[0].content ?? "");
    if (!content.trim()) { refused.push(`${rel} (contenu vide)`); continue; }
    if (content.length > 400000) { refused.push(`${rel} (>400k caractères)`); continue; }
    planned.push({ rel, abs, content, exists: existsSync(abs) });
  }

  console.log(`# Intégration — ${planned.length} fichier(s) prévu(s) dans ${target}`);
  for (const p of planned) console.log(`- ${p.exists ? "écrase" : "crée  "} ${p.rel} (${p.content.length} car.)`);
  if (refused.length) console.log(`\n[!] refusés :\n  ${refused.join("\n  ")}`);
  if (conflicts.length) console.log(`\n[!] conflits (plusieurs contenus pour un même chemin, non écrits) :\n  ${conflicts.join("\n  ")}`);

  s.proposals = planned.map((p) => ({ path: p.rel, bytes: p.content.length }));
  s.gates.integration = false;
  if (!write) {
    save(s);
    console.log(`\nRien n'a été écrit. Relis, puis relance avec --write (sauvegardes dans ${OUT}/backup/).`);
    return;
  }
  const written = [];
  for (const p of planned) {
    try {
      if (p.exists) {
        const backup = join(DIR, "backup", p.rel);
        mkdirSync(dirname(backup), { recursive: true });
        copyFileSync(p.abs, backup);
      }
      mkdirSync(dirname(p.abs), { recursive: true });
      writeFileSync(p.abs, p.content, "utf8");
      written.push(p.rel);
    } catch (e) {
      refused.push(`${p.rel} (${e.code || e.message})`);
    }
  }
  s.gates.integration = written.length > 0;
  save(s);
  console.log(`\n[ok] ${written.length} fichier(s) écrit(s). Sauvegardes : ${OUT}/backup/`);
  console.log(`Reste à faire : build et tests du projet — rien n'est compilé par la coordination.`);
}

// ---------------------------------------------------------------------------
// report
// ---------------------------------------------------------------------------
function cmdReport() {
  const s = load();
  const counts = s.tasks.reduce((m, t) => ((m[t.status] = (m[t.status] || 0) + 1), m), {});
  const byTeam = [...new Set(s.tasks.map((t) => t.team))].map((team) => {
    const ts = s.tasks.filter((t) => t.team === team);
    return `| ${team} | ${ts.length} | ${ts.filter((t) => t.status === "done").length} |`;
  });
  const lines = [
    `# Campagne — ${s.goal}`,
    ``,
    `- créée : ${s.createdAt}`,
    `- livrables : ${counts.done || 0}/${s.tasks.length}`,
    `- statuts : ${Object.entries(counts).map(([k, v]) => `${k} ${v}`).join(", ")}`,
    `- vérification : ${s.verification ? `${s.verification.verdict} — ${s.verification.summary}` : "non faite"}`,
    `- bugs : ${s.bugs.length} (${s.bugs.filter((b) => b.status === "resolved").length} résolus)`,
    `- intégration : ${s.proposals.length} fichier(s) proposé(s)`,
    ``,
    `| équipe | agents | livrables |`,
    `|---|---|---|`,
    ...byTeam,
    ``,
    `## Portes`,
    ...Object.entries(s.gates).map(([k, v]) => `- ${k} : ${v ? "ouverte" : "fermée"}`),
    ``,
    `## Échecs et blocages`,
    ...(s.tasks.filter((t) => t.status === "blocked" || t.status === "failed").map((t) => `- ${t.id} : ${t.status}`)),
    s.tasks.some((t) => t.status === "blocked" || t.status === "failed") ? "" : "- aucun",
  ];
  const text = lines.join("\n");
  writeFileSync(join(DIR, "report.md"), text, "utf8");
  console.log(text);
}

// ---------------------------------------------------------------------------
function usage() {
  console.log(`orchestrate.mjs — coordination d'agents de code (hors ligne, sans modèle, sans clé)

USAGE
  orchestrate init --goal "..." [--files a.ts,b.ts] [--teams 10] [--workers 100]
                   [--mergers 15] [--integrators 6] [--max-bugs 5] [--out .orch]
  orchestrate ready
  orchestrate prompt [--role worker|merger|verifier|fixer|picker|integrator]
                     [--id T1-01] [--shard 1] [--bug B1] [--strategy 1] [--slice 1] [--target .]
  orchestrate submit --id T1-01 --file livrable.md
  orchestrate submit --role merger --shard 1 --file fragment.md
  orchestrate status
  orchestrate merge
  orchestrate verify --file verdict.json
  orchestrate fix submit --bug B1 --strategy 1 --file patch.md
  orchestrate fix pick --bug B1 --strategy 2
  orchestrate apply --file proposals.json --target . [--write]
  orchestrate report

PRINCIPE
  Ce script ne parle à aucun modèle : il tient le protocole. C'est toi (ou ton runner) qui exécutes
  chaque consigne imprimée par \`prompt\`, puis tu enregistres le livrable avec \`submit\`.

PORTES
  consignes prêtes → production → fusion → vérification → corrections → intégration
  Aucune porte ne s'ouvre sur un livrable vide ou hors contrat.

CODES
  0 ok · 2 porte fermée / usage · 3 livrable refusé ou agent bloqué`);
}

// ---------------------------------------------------------------------------
try {
  switch (CMD) {
    case "init": cmdInit(); break;
    case "ready": cmdReady(); break;
    case "prompt": cmdPrompt(); break;
    case "submit": cmdSubmit(); break;
    case "status": cmdStatus(); break;
    case "merge": cmdMerge(); break;
    case "verify": cmdVerify(); break;
    case "fix": cmdFix(); break;
    case "apply": cmdApply(); break;
    case "report": cmdReport(); break;
    case "help": case "--help": case "-h": usage(); break;
    default:
      console.error(`Commande inconnue : ${CMD}`);
      usage();
      process.exitCode = 1;
  }
} catch (e) {
  console.error(e.message);
  process.exitCode = 1;
}
