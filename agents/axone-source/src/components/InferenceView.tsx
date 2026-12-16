"use client";

import { useEffect, useMemo, useState } from "react";
import {
  Boxes,
  BrainCircuit,
  ChevronDown,
  CircleStop,
  Cpu,
  Database,
  Fingerprint,
  Gauge,
  GitBranch,
  ListPlus,
  Network,
  Pause,
  Play,
  SkipForward,
  ThumbsDown,
  ThumbsUp,
  Trash2,
  Waves,
  Zap,
} from "lucide-react";
import {
  FUNCTION_META,
  PHASE_META,
  date,
  dec,
  fmt,
  pct,
  type AppState,
  type Candidate,
  type JobDetail,
  type JobParams,
} from "./types";
import { Bar, Eyebrow, FunctionBadge, Panel, Slider, Spinner, StatusPill, ghostButton, inputClass, primaryButton } from "./ui";

const PRESETS = [
  "Bonjour ! Qui es-tu ?",
  "Explique-moi les trous noirs et la gravité.",
  "Comment déboguer mon code JavaScript quand il plante ?",
  "Fais-moi un plan pour lancer un projet sans me disperser.",
  "Comment fonctionne ta mémoire longue ?",
  "Écris un poème sur la mer.",
  "Est-ce vrai que je devrais vérifier tes affirmations ?",
];

type Props = {
  data: AppState;
  detail: JobDetail | null;
  running: boolean;
  busy: string | null;
  onCreate: (prompt: string, params: JobParams, auto: boolean) => Promise<void>;
  onStep: () => Promise<void>;
  onRun: () => void;
  onPause: () => Promise<void>;
  onControl: (action: string) => Promise<void>;
  onSelectJob: (id: number) => void;
  onOpenExpert: (id: string) => void;
  onFeedback: (rating: "up" | "down", correction?: string) => Promise<void>;
};

export default function InferenceView(props: Props) {
  const { data, detail, running, busy } = props;
  const [prompt, setPrompt] = useState("Explique-moi comment tu choisis un expert, puis comment tu découpes le calcul en paquets.");
  const [params, setParams] = useState<JobParams>({
    mode: "reponse",
    maxTokens: 72,
    temperature: 0.52,
    powerPercent: 45,
    candidateLimit: 50,
    priority: 5,
    forcedExpertId: null,
  });
  const set = <K extends keyof JobParams>(key: K, value: JobParams[K]) => setParams((p) => ({ ...p, [key]: value }));

  const budget = 3 + 17 * Math.min(1, (params.powerPercent / 100) * data.compute.systemAvailability);
  const throughput = data.model.computeProfile.generation?.unitsPerMs;
  const perPacket = throughput ? Math.max(1, Math.round(budget * throughput)) : null;

  return (
    <div className="space-y-5">
      <header className="animate-rise">
        <Eyebrow>Inférence · une requête serveur = un paquet</Eyebrow>
        <h1 className="mt-2 max-w-4xl text-3xl leading-[1.05] font-semibold tracking-tight text-balance sm:text-4xl">
          Un réseau qui choisit son expert, puis calcule par paquets adaptés à la machine.
        </h1>
        <p className="mt-3 max-w-3xl text-sm leading-relaxed text-muted">
          Votre texte devient un vecteur, le routeur compare jusqu'à {params.candidateLimit} macro-neurones voisins, et
          seul le meilleur — ou quelques-uns si le signal hésite — travaille avec le réseau principal. Tout le travail
          restant attend en mémoire longue, jusqu'au paquet suivant.
        </p>
      </header>

      <Panel className="animate-rise overflow-hidden">
        <div className="grid lg:grid-cols-[1.55fr_1fr]">
          <div className="p-5 sm:p-6">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <Eyebrow>Signal d'entrée</Eyebrow>
              <div className="flex rounded-full border border-line bg-black/25 p-1 text-xs font-semibold">
                {(["reponse", "continuer"] as const).map((mode) => (
                  <button
                    key={mode}
                    onClick={() => set("mode", mode)}
                    className={`rounded-full px-3 py-1.5 transition ${params.mode === mode ? "bg-lime text-[#141a08]" : "text-muted hover:text-cream"}`}
                  >
                    {mode === "reponse" ? "Répondre" : "Continuer le texte"}
                  </button>
                ))}
              </div>
            </div>
            <textarea
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              onKeyDown={(e) => {
                if ((e.metaKey || e.ctrlKey) && e.key === "Enter") void props.onCreate(prompt, params, true);
              }}
              rows={4}
              className="mt-4 w-full resize-y rounded-2xl border border-line bg-black/30 p-4 font-serif text-xl leading-relaxed text-cream outline-none placeholder:text-muted/50 focus:border-lime/60 focus:ring-2 focus:ring-lime/15"
              placeholder="Posez une question, ou donnez un début de texte à continuer…"
            />
            <div className="mt-3 flex flex-wrap gap-1.5">
              {PRESETS.map((preset) => (
                <button
                  key={preset}
                  onClick={() => setPrompt(preset)}
                  className="rounded-full border border-line px-2.5 py-1 text-[11px] font-medium text-muted transition hover:border-lime/50 hover:text-cream"
                >
                  {preset}
                </button>
              ))}
            </div>
            <div className="mt-5 flex flex-wrap items-center gap-2.5">
              <button className={primaryButton} disabled={!!busy || running || prompt.trim().length < 2} onClick={() => void props.onCreate(prompt, params, true)}>
                {busy === "create" ? <Spinner label="Écriture de la file…" /> : <><Zap className="h-4 w-4" /> Lancer l'inférence</>}
              </button>
              <button className={ghostButton} disabled={!!busy || prompt.trim().length < 2} onClick={() => void props.onCreate(prompt, params, false)}>
                <ListPlus className="h-4 w-4" /> Mettre seulement en mémoire longue
              </button>
              <span className="text-[11px] text-muted">⌘/Ctrl + Entrée pour lancer</span>
            </div>
          </div>

          <div className="border-t border-line bg-black/20 p-5 sm:p-6 lg:border-t-0 lg:border-l">
            <div className="flex items-start justify-between gap-3">
              <div>
                <Eyebrow>Enveloppe de calcul</Eyebrow>
                <p className="mt-1.5 text-sm font-semibold">
                  {dec(budget, 1)} ms par paquet
                  {perPacket && <span className="font-normal text-muted"> · environ {perPacket} jetons</span>}
                </p>
              </div>
              <Cpu className="h-5 w-5 text-lime" />
            </div>
            <div className="mt-5 space-y-4">
              <Slider
                label="Puissance allouée"
                value={params.powerPercent}
                display={`${params.powerPercent} %`}
                min={5}
                max={100}
                hint={`La machine est libre à ${pct(data.compute.systemAvailability)} (${data.compute.cores} cœurs, charge ${dec(data.compute.load)}). Un plafond bas donne des paquets courts, séparés par de vraies pauses.`}
                onChange={(v) => set("powerPercent", v)}
              />
              <div className="grid grid-cols-2 gap-4">
                <Slider label="Jetons max." value={params.maxTokens} display={`${params.maxTokens}`} min={12} max={200} step={4} onChange={(v) => set("maxTokens", v)} />
                <Slider label="Voisins comparés" value={params.candidateLimit} display={`${params.candidateLimit}`} min={5} max={50} onChange={(v) => set("candidateLimit", v)} />
              </div>
              <Slider
                label="Température"
                value={params.temperature}
                display={dec(params.temperature)}
                min={0.15}
                max={1.3}
                step={0.05}
                hint="Basse, le réseau suit son jeton le plus probable ; haute, il prend des risques."
                onChange={(v) => set("temperature", v)}
              />
              <div className="grid grid-cols-[1fr_92px] gap-3">
                <label className="block">
                  <span className="text-xs font-semibold text-cream/85">Expert</span>
                  <select
                    className={`${inputClass} mt-1.5 py-2 text-xs`}
                    value={params.forcedExpertId ?? ""}
                    onChange={(e) => set("forcedExpertId", e.target.value || null)}
                  >
                    <option value="">Le routeur décide</option>
                    {data.experts.map((e) => (
                      <option key={e.stableId} value={e.stableId}>
                        {e.stableId} · {e.name}
                      </option>
                    ))}
                  </select>
                </label>
                <label className="block">
                  <span className="text-xs font-semibold text-cream/85">Priorité</span>
                  <select className={`${inputClass} mt-1.5 py-2 text-xs`} value={params.priority} onChange={(e) => set("priority", Number(e.target.value))}>
                    {[1, 2, 3, 4, 5, 6, 7, 8, 9].map((n) => (
                      <option key={n} value={n}>{n}</option>
                    ))}
                  </select>
                </label>
              </div>
            </div>
          </div>
        </div>
      </Panel>

      {data.jobs.length > 0 && (
        <div className="flex gap-2 overflow-x-auto pb-1">
          {data.jobs.slice(0, 12).map((job) => (
            <button
              key={job.id}
              onClick={() => props.onSelectJob(job.id)}
              className={`min-w-52 rounded-xl border p-3 text-left transition ${
                detail?.job.id === job.id ? "border-lime/60 bg-lime/[0.07]" : "border-line bg-panel hover:border-cream/25"
              }`}
            >
              <span className="flex items-center justify-between gap-2 font-mono text-[10px] text-muted">
                #{job.id} · {date(job.createdAt)}
                <StatusPill status={job.status} />
              </span>
              <span className="mt-1.5 line-clamp-2 block text-xs leading-snug font-medium text-cream/90">{job.prompt}</span>
              <span className="mt-1.5 block font-mono text-[10px] text-muted">
                {job.chosenExpertId ?? "routage en attente"} · {job.packetCount} paquet(s)
              </span>
            </button>
          ))}
        </div>
      )}

      {detail ? <JobWorkspace {...props} detail={detail} /> : (
        <Panel className="p-10 text-center">
          <BrainCircuit className="mx-auto h-8 w-8 text-muted" />
          <p className="mt-3 font-semibold">Aucune inférence pour le moment</p>
          <p className="mx-auto mt-1 max-w-md text-sm text-muted">
            La première écrira ses unités de travail en mémoire longue, puis vous verrez chaque paquet les consommer.
          </p>
        </Panel>
      )}
    </div>
  );
}

function JobWorkspace(props: Props & { detail: JobDetail }) {
  const { detail, running, busy } = props;
  const { job, units, packets } = detail;
  const state = job.state;
  const finished = ["termine", "annule", "erreur"].includes(job.status);
  const doneUnits = units.filter((u) => u.status === "termine").length;
  const waitingUnits = units.filter((u) => u.status === "en_attente");
  const [tokenIndex, setTokenIndex] = useState<number | null>(null);
  const [candidateId, setCandidateId] = useState<string | null>(null);
  const [showAll, setShowAll] = useState(false);
  const [correctionOpen, setCorrectionOpen] = useState(false);
  const [correction, setCorrection] = useState("");

  useEffect(() => {
    setTokenIndex(null);
    setCandidateId(null);
    setCorrection("");
    setCorrectionOpen(false);
  }, [job.id]);

  const decisions = state.decisions ?? [];
  const decision = tokenIndex === null ? decisions[decisions.length - 1] : decisions[tokenIndex];
  const ranked = state.ranked ?? [...(state.scores ?? [])].sort((a, b) => b.score - a.score);
  const candidate = ranked.find((c) => c.stableId === candidateId) ?? ranked[0];

  const steps = useMemo(() => {
    const byKind = (kind: string) => units.filter((u) => u.kind === kind);
    const one = (kind: string) => byKind(kind)[0];
    const candidates = byKind("candidat");
    const tokens = byKind("token");
    return [
      {
        icon: Waves, title: "Encodeur", color: "#63d8e8", done: one("encodage")?.status === "termine",
        detail: state.signal ? `${state.tokens?.length ?? 0} jetons → vecteur de ${state.signal.length} dimensions` : "Le texte devient un vecteur",
      },
      {
        icon: GitBranch, title: "Sélection", color: "#63d8e8", done: one("selection")?.status === "termine",
        detail: state.firstCandidate ? `Famille ${state.family}, premier candidat ${state.firstCandidate.stableId}` : "Famille de tâche + premier macro-neurone",
      },
      {
        icon: Fingerprint, title: "Reconnaissance", color: "#f2c14e", done: one("reconnaissance")?.status === "termine",
        detail: state.anchor ? `Clé ${state.anchor.currentKey}` : "Le signal rencontre une identité stable",
      },
      {
        icon: Network, title: "Voisinage", color: "#f2c14e",
        done: candidates.length > 0 && candidates.every((u) => u.status !== "en_attente"),
        detail: `${candidates.filter((u) => u.status === "termine").length}/${candidates.length} candidats évalués en surface`,
      },
      {
        icon: BrainCircuit, title: "Expert + principal", color: "#c8f169",
        done: tokens.length > 0 && tokens.every((u) => u.status !== "en_attente"),
        detail: `${state.generated?.length ?? 0} jetons générés · ${tokens.filter((u) => u.status === "en_attente").length} en mémoire longue`,
      },
      {
        icon: Gauge, title: "Évaluation", color: "#ff7a9e", done: one("evaluation")?.status === "termine",
        detail: state.evaluation ? `Confiance ${pct(Number(state.evaluation.confiance ?? 0))}, retour au routeur` : "Résultat mesuré, routeur mis à jour",
      },
    ];
  }, [units, state]);

  return (
    <div className="space-y-5">
      <Panel className="p-4 sm:p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-2.5">
            <span className="font-mono text-sm font-bold">Inférence #{job.id}</span>
            <StatusPill status={job.status} />
            <span className="text-xs text-muted">
              {doneUnits} unités calculées · <strong className="text-amber">{waitingUnits.length} en attente dans la mémoire longue</strong> ·{" "}
              {packets.length} paquet(s) · {dec(state.computeMsTotal ?? 0, 1)} ms de calcul
            </span>
          </div>
          <div className="flex flex-wrap gap-2">
            {!finished && job.status !== "pause" && (
              <button className={ghostButton} disabled={running || !!busy} onClick={() => void props.onStep()}>
                {busy === "step" ? <Spinner /> : <SkipForward className="h-4 w-4" />} Un seul paquet
              </button>
            )}
            {!finished && (running ? (
              <button className={primaryButton} onClick={() => void props.onPause()}>
                <Pause className="h-4 w-4" /> Mettre en pause
              </button>
            ) : (
              <button
                className={primaryButton}
                disabled={!!busy}
                onClick={async () => {
                  if (job.status === "pause") await props.onControl("reprendre");
                  props.onRun();
                }}
              >
                <Play className="h-4 w-4" /> {job.status === "pause" ? "Reprendre où c'était arrêté" : waitingUnits.length === units.length ? "Démarrer" : "Continuer"}
              </button>
            ))}
            {!finished && (
              <button className={ghostButton} title="Annuler le travail restant" onClick={() => void props.onControl("annuler")}>
                <CircleStop className="h-4 w-4" />
              </button>
            )}
            <button className={ghostButton} title="Supprimer de la mémoire longue" onClick={() => void props.onControl("supprimer")}>
              <Trash2 className="h-4 w-4" />
            </button>
          </div>
        </div>
        <Bar value={units.length ? units.filter((u) => u.status !== "en_attente").length / units.length : 0} className="mt-4 h-2" />
        {job.error && <p className="mt-3 rounded-xl border border-rose/40 bg-rose/10 p-3 text-sm text-rose">{job.error}</p>}

        <ol className="mt-5 grid gap-2.5 sm:grid-cols-2 xl:grid-cols-6">
          {steps.map((step, i) => {
            const active = !step.done && steps.slice(0, i).every((s) => s.done) && !finished;
            return (
              <li key={step.title} className={`relative rounded-xl border p-3 ${active ? "border-lime/50 bg-lime/[0.05]" : "border-line bg-black/20"}`}>
                <div className="flex items-center justify-between">
                  <step.icon className="h-4.5 w-4.5" style={{ color: step.done || active ? step.color : "#626a58" }} />
                  <span className="font-mono text-[10px] text-muted">{String(i + 1).padStart(2, "0")}</span>
                </div>
                <p className="mt-2.5 text-xs font-bold">{step.title}</p>
                <p className="mt-1 text-[11px] leading-snug text-muted">{step.detail}</p>
                <span className="mt-2 block font-mono text-[9px] font-bold tracking-wider uppercase" style={{ color: step.done ? "#c8f169" : active ? "#f2c14e" : "#626a58" }}>
                  {step.done ? "Calculé" : active ? "Prochain paquet" : "En mémoire longue"}
                </span>
              </li>
            );
          })}
        </ol>
        {state.signal && <SignalStrip signal={state.signal} keywords={state.keywords ?? []} unknown={state.unknownTokens ?? []} />}
      </Panel>

      <div className="grid items-start gap-5 xl:grid-cols-[1.25fr_1fr]">
        <div className="space-y-5">
          <Panel className="overflow-hidden">
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-line px-5 py-4">
              <div>
                <Eyebrow>{job.mode === "reponse" ? "Réponse du réseau principal" : "Continuation du réseau principal"}</Eyebrow>
                <p className="mt-1 text-sm font-semibold">
                  {state.chosen?.length
                    ? state.chosen.map((c) => `${c.stableId} ${c.name}`).join(" + ")
                    : "En attente du routage"}
                </p>
              </div>
              {state.evaluation && (
                <div className="flex gap-4 font-mono text-[11px] text-muted">
                  <span>confiance <strong className="text-lime">{pct(Number(state.evaluation.confiance ?? 0))}</strong></span>
                  <span>perplexité <strong className="text-cream">{dec(Number(state.evaluation.perplexite ?? 0))}</strong></span>
                  <span>µ-neurones/jeton <strong className="text-cream">{dec(Number(state.evaluation.microNeuronesActivesParJeton ?? 0), 1)}</strong></span>
                </div>
              )}
            </div>
            <div className="p-5 sm:p-6">
              <p className="rounded-xl bg-black/25 px-3.5 py-2.5 text-sm text-muted">
                <span className="font-mono text-[10px] font-bold tracking-wider uppercase">Vous · </span>
                {job.prompt}
              </p>
              {job.result ? (
                <p className="mt-5 font-serif text-[22px] leading-[1.55] text-cream">
                  {job.result}
                  {!finished && <span className="animate-blink ml-1 inline-block h-5 w-2 translate-y-1 bg-lime" />}
                </p>
              ) : (
                <div className="mt-6 flex items-start gap-3 text-sm leading-relaxed text-muted">
                  <Database className="mt-0.5 h-5 w-5 shrink-0 text-amber" />
                  <p>
                    Rien n'a encore été généré, et c'est très bien ainsi : les {waitingUnits.length} unités de cette inférence sont
                    écrites en base. Exécutez un paquet, puis un autre, ou fermez cette page et revenez demain — le système reprendra
                    exactement ici.
                  </p>
                </div>
              )}
              {state.finishReason && <p className="mt-4 font-mono text-[11px] text-muted">{state.finishReason}</p>}

              {job.status === "termine" && job.result && (
                <div className="mt-6 border-t border-line pt-4">
                  {state.feedback ? (
                    <div className="rounded-xl border border-lime/30 bg-lime/[0.06] p-3.5 text-sm leading-relaxed">
                      <strong className="text-lime">Retour d'apprentissage enregistré.</strong> {state.feedback.note}
                      {state.feedback.key && <span className="mt-1 block font-mono text-xs text-muted">Nouvelle clé : {state.feedback.key}</span>}
                    </div>
                  ) : (
                    <>
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="mr-1 text-xs font-semibold text-muted">Cette réponse vous convient ?</span>
                        <button className={ghostButton} disabled={!!busy} onClick={() => void props.onFeedback("up")}>
                          <ThumbsUp className="h-4 w-4 text-lime" /> Renforcer
                        </button>
                        <button className={ghostButton} disabled={!!busy} onClick={() => void props.onFeedback("down")}>
                          <ThumbsDown className="h-4 w-4 text-rose" /> Marquer comme ratée
                        </button>
                        <button className={ghostButton} onClick={() => setCorrectionOpen((v) => !v)}>
                          Écrire la bonne réponse
                        </button>
                        {busy === "feedback" && <Spinner label="Descente de gradient…" />}
                      </div>
                      {correctionOpen && (
                        <div className="mt-3">
                          <textarea
                            className={inputClass}
                            rows={3}
                            value={correction}
                            onChange={(e) => setCorrection(e.target.value)}
                            placeholder="La réponse que l'expert aurait dû donner. Elle devient une session validée, avec une nouvelle version."
                          />
                          <button
                            className={`${primaryButton} mt-2`}
                            disabled={correction.trim().length < 8 || !!busy}
                            onClick={() => void props.onFeedback("down", correction)}
                          >
                            Apprendre cette correction
                          </button>
                        </div>
                      )}
                    </>
                  )}
                </div>
              )}
            </div>
          </Panel>

          {decisions.length > 0 && (
            <Panel className="p-5">
              <div className="flex items-center justify-between gap-3">
                <div>
                  <Eyebrow>Inspecteur de jetons</Eyebrow>
                  <p className="mt-1 text-sm font-semibold">Cliquez un jeton : vous verrez les synapses qui l'ont choisi</p>
                </div>
                <span className="font-mono text-[11px] text-muted">{decisions.length} décisions</span>
              </div>
              <div className="mt-4 flex max-h-36 flex-wrap gap-1 overflow-y-auto pr-1">
                {decisions.map((d) => (
                  <button
                    key={d.index}
                    onClick={() => setTokenIndex(d.index)}
                    title={`${pct(d.probability, 1)} · ${d.activatedMain + d.activatedExpert} micro-neurones`}
                    className={`rounded-md border px-1.5 py-0.5 font-mono text-[11px] transition ${
                      decision?.index === d.index ? "border-lime bg-lime text-[#141a08]" : "border-line bg-black/25 text-cream/85 hover:border-lime/50"
                    }`}
                    style={decision?.index === d.index ? undefined : { opacity: 0.55 + d.probability * 0.45 }}
                  >
                    {d.token}
                  </button>
                ))}
              </div>
              {decision && (
                <div className="mt-5 grid gap-5 md:grid-cols-[190px_1fr]">
                  <div>
                    <p className="font-serif text-3xl">{decision.token}</p>
                    <dl className="mt-3 space-y-1.5 font-mono text-[11px] text-muted">
                      <div className="flex justify-between"><dt>probabilité</dt><dd className="text-lime">{pct(decision.probability, 1)}</dd></div>
                      <div className="flex justify-between"><dt>logit principal</dt><dd className="text-cream">{dec(decision.mainLogit, 3)}</dd></div>
                      <div className="flex justify-between"><dt>logit expert</dt><dd className="text-cream">{dec(decision.expertLogit, 3)}</dd></div>
                      <div className="flex justify-between"><dt>µ-neurones</dt><dd className="text-cream">{decision.activatedMain}+{decision.activatedExpert}</dd></div>
                      <div className="flex justify-between"><dt>jetons en lice</dt><dd className="text-cream">{fmt(decision.candidatesConsidered)}</dd></div>
                      <div className="flex justify-between"><dt>temps</dt><dd className="text-cream">{dec(decision.durationMs, 2)} ms</dd></div>
                    </dl>
                    <Eyebrow className="mt-4">Alternatives</Eyebrow>
                    <div className="mt-2 space-y-1.5">
                      {decision.alternatives.map((a) => (
                        <div key={a.token} className="grid grid-cols-[74px_1fr_42px] items-center gap-2 text-[11px]">
                          <span className="truncate font-mono">{a.token}</span>
                          <Bar value={a.probability} color={a.token === decision.token ? "#c8f169" : "#5c6650"} />
                          <span className="text-right font-mono text-muted">{pct(a.probability)}</span>
                        </div>
                      ))}
                    </div>
                  </div>
                  <div className="min-w-0">
                    <Eyebrow>Micro-neurones qui ont le plus pesé</Eyebrow>
                    <div className="mt-2.5 space-y-1.5">
                      {decision.contributions.map((c, i) => (
                        <div key={`${c.source}-${c.address}-${i}`} className="rounded-lg border border-line bg-black/20 px-3 py-2">
                          <div className="flex flex-wrap items-baseline justify-between gap-2">
                            <span className="text-xs font-semibold">{c.label}</span>
                            <span className={`font-mono text-xs font-bold ${c.contribution >= 0 ? "text-lime" : "text-rose"}`}>
                              {c.contribution >= 0 ? "+" : ""}{dec(c.contribution, 3)}
                            </span>
                          </div>
                          <p className="mt-0.5 font-mono text-[10px] text-muted">
                            {c.source} · µ-neurone n° {fmt(c.address)} · activation {dec(c.activation, 3)} × poids {dec(c.weight, 3)}
                          </p>
                        </div>
                      ))}
                      {!decision.contributions.length && <p className="text-sm text-muted">Aucune synapse n'a répondu : le réseau s'est rabattu sur les fréquences apprises.</p>}
                    </div>
                  </div>
                </div>
              )}
            </Panel>
          )}
        </div>

        <div className="space-y-5">
          <Panel className="p-5">
            <Eyebrow>Routage · qui a été choisi, et pourquoi</Eyebrow>
            {state.familyScores && (
              <div className="mt-4 grid grid-cols-5 gap-1.5">
                {state.familyScores.map((f) => (
                  <div key={f.code} className={`rounded-lg border p-2 text-center ${state.family === f.code ? "border-cream/35 bg-white/[0.05]" : "border-line bg-black/20 opacity-60"}`}>
                    <span className="font-mono text-sm font-black" style={{ color: FUNCTION_META[f.code]?.color }}>{f.code}</span>
                    <span className="block truncate text-[9px] text-muted">{f.label}</span>
                    <span className="font-mono text-[10px]">{dec(f.score, 3)}</span>
                  </div>
                ))}
              </div>
            )}
            {state.firstCandidate && (
              <dl className="mt-4 space-y-2 text-xs">
                <div className="flex justify-between gap-3"><dt className="text-muted">Premier macro-neurone</dt><dd className="font-mono font-bold">{state.firstCandidate.stableId}</dd></div>
                <div className="flex justify-between gap-3"><dt className="text-muted">Identité reconnue</dt><dd className="font-mono font-bold">{state.anchor?.stableId ?? "—"}</dd></div>
                <div className="flex justify-between gap-3"><dt className="text-muted">Clé de la version</dt><dd className="truncate font-mono text-amber">{state.anchor?.currentKey ?? "—"}</dd></div>
              </dl>
            )}
            {state.chosen?.map((c) => (
              <button key={c.stableId} onClick={() => props.onOpenExpert(c.stableId)} className="mt-3 w-full rounded-xl border border-lime/35 bg-lime/[0.06] p-3.5 text-left transition hover:border-lime/70">
                <span className="flex items-center justify-between gap-3">
                  <span className="font-bold">{c.stableId} · {c.name}</span>
                  <span className="font-mono text-xs text-lime">{pct(c.weight)} du vote expert</span>
                </span>
                <span className="mt-1 block font-mono text-[10px] text-muted">
                  {c.currentKey} · probabilité du routeur {pct(c.probability, 1)} · score {dec(c.score, 3)}
                </span>
              </button>
            ))}
            {state.routingNote && <p className="mt-3 text-xs leading-relaxed text-muted">{state.routingNote}</p>}
            {!state.familyScores && <p className="mt-3 text-sm text-muted">Le premier paquet encodera le signal et désignera le voisinage.</p>}

            {ranked.length > 0 && (
              <>
                <div className="mt-5 flex items-center justify-between">
                  <Eyebrow>Voisinage évalué · {ranked.length}</Eyebrow>
                  <button className="inline-flex items-center gap-1 text-[11px] font-semibold text-lime" onClick={() => setShowAll((v) => !v)}>
                    {showAll ? "Réduire" : `Voir les ${ranked.length}`} <ChevronDown className={`h-3.5 w-3.5 transition ${showAll ? "rotate-180" : ""}`} />
                  </button>
                </div>
                <div className={`mt-2.5 space-y-1 ${showAll ? "max-h-96 overflow-y-auto pr-1" : ""}`}>
                  {(showAll ? ranked : ranked.slice(0, 9)).map((c, i) => (
                    <button
                      key={c.stableId}
                      onClick={() => setCandidateId(c.stableId)}
                      className={`grid w-full grid-cols-[22px_1fr_auto] items-center gap-2 rounded-lg px-2 py-1.5 text-left transition ${candidate?.stableId === c.stableId ? "bg-white/[0.06]" : "hover:bg-white/[0.03]"}`}
                    >
                      <span className="font-mono text-[10px] text-muted">{i + 1}</span>
                      <span className="min-w-0">
                        <span className="flex items-center gap-1.5 truncate text-xs font-semibold">
                          <FunctionBadge code={c.functionCode} /> {c.stableId} <span className="truncate font-normal text-muted">{c.name}</span>
                        </span>
                        <Bar value={Math.max(0, c.score) / Math.max(0.2, ranked[0].score)} color={FUNCTION_META[c.functionCode]?.color} className="mt-1 h-1" />
                      </span>
                      <span className="text-right font-mono text-[10px] leading-tight">
                        <span className="block font-bold">{dec(c.score, 3)}</span>
                        <span className="text-muted">{c.probability !== undefined ? pct(c.probability, c.probability < 0.1 ? 1 : 0) : ""}</span>
                      </span>
                    </button>
                  ))}
                </div>
                {candidate && <CandidateFormula candidate={candidate} onOpen={() => props.onOpenExpert(candidate.stableId)} />}
              </>
            )}
          </Panel>

          <Panel className="p-5">
            <div className="flex items-center justify-between gap-3">
              <div>
                <Eyebrow>Mémoire longue de ce job</Eyebrow>
                <p className="mt-1 text-sm font-semibold">{waitingUnits.length} unités attendent encore leur paquet</p>
              </div>
              <Boxes className="h-5 w-5 text-amber" />
            </div>
            <div className="mt-4 flex flex-wrap gap-[3px]">
              {units.map((u) => (
                <span
                  key={u.id}
                  title={`#${u.seq} ${u.label} — ${u.status}${u.durationMs ? ` · ${dec(u.durationMs, 2)} ms` : ""}`}
                  className="h-2.5 w-2.5 rounded-[3px] transition"
                  style={{
                    background: u.status === "termine" ? PHASE_META[u.phase]?.color : "transparent",
                    border: `1px solid ${u.status === "ignore" ? "#3a4033" : PHASE_META[u.phase]?.color}`,
                    opacity: u.status === "en_attente" ? 0.55 : u.status === "ignore" ? 0.35 : 1,
                  }}
                />
              ))}
            </div>
            <div className="mt-3 flex flex-wrap gap-x-4 gap-y-1 text-[10px] text-muted">
              {Object.entries(PHASE_META).map(([phase, meta]) => (
                <span key={phase} className="inline-flex items-center gap-1.5">
                  <span className="h-2 w-2 rounded-sm" style={{ background: meta.color }} /> {meta.label}
                </span>
              ))}
              <span>plein = calculé · creux = en attente</span>
            </div>
            {waitingUnits[0] && (
              <p className="mt-4 rounded-xl bg-black/25 p-3 font-mono text-[11px] leading-relaxed text-muted">
                Prochaine unité : <span className="text-amber">#{waitingUnits[0].seq} {waitingUnits[0].label}</span>
                <br />Elle est en base, pas en mémoire vive. Un redémarrage du serveur ne la perdrait pas.
              </p>
            )}
          </Panel>
        </div>
      </div>

      <Panel className="p-5">
        <div className="flex flex-wrap items-end justify-between gap-3">
          <div>
            <Eyebrow>Paquets de calcul exécutés</Eyebrow>
            <p className="mt-1 text-sm font-semibold">Chaque paquet a mesuré la machine avant de décider de sa taille</p>
          </div>
          <span className="font-mono text-[11px] text-muted">
            plafond {job.params.powerPercent} % · priorité {job.priority}
          </span>
        </div>
        {packets.length ? (
          <div className="mt-4 grid gap-2.5 md:grid-cols-2 2xl:grid-cols-3">
            {packets.map((p) => (
              <article key={p.id} className="rounded-xl border border-line bg-black/20 p-3.5">
                <div className="flex items-center justify-between gap-3">
                  <span className="flex items-center gap-2 font-mono text-xs font-black">
                    <span className="h-2.5 w-2.5 rounded-sm" style={{ background: PHASE_META[p.phase]?.color }} />
                    PAQUET {String(p.number).padStart(2, "0")}
                  </span>
                  <span className="font-mono text-[10px] text-muted">{PHASE_META[p.phase]?.label}</span>
                </div>
                <p className="mt-2 text-2xl font-semibold tracking-tight">
                  {p.unitCount} <span className="text-xs font-normal text-muted">unités · prévu {p.predictedUnits}</span>
                </p>
                <div className="mt-2.5 space-y-1.5 font-mono text-[10px] text-muted">
                  <div className="flex justify-between"><span>calcul</span><span className="text-lime">{dec(p.computeMs, 2)} ms</span></div>
                  <Bar value={p.computeMs / Math.max(p.budgetMs, p.computeMs)} />
                  <div className="flex justify-between"><span>budget</span><span>{dec(p.budgetMs, 1)} ms · pause {dec(p.cooldownMs, 1)} ms</span></div>
                  <div className="flex justify-between"><span>puissance dispo.</span><span>{pct(p.availablePower)} · charge {dec(p.systemLoad)}/{p.cores}</span></div>
                  <div className="flex justify-between"><span>étalonnage</span><span>{fmt(p.benchmarkOpsPerMs)} op/ms</span></div>
                </div>
                <p className="mt-2.5 border-t border-line pt-2.5 text-[11px] leading-relaxed text-muted">{p.reason}</p>
              </article>
            ))}
          </div>
        ) : (
          <p className="mt-4 text-sm text-muted">Aucun paquet n'a encore tourné. Le travail entier est en mémoire longue.</p>
        )}
      </Panel>
    </div>
  );
}

function CandidateFormula({ candidate, onOpen }: { candidate: Candidate; onOpen: () => void }) {
  const rows: [string, number, string][] = [
    ["Proximité du signal (cosinus × 0,62)", candidate.cosine * 0.62, dec(candidate.cosine, 3)],
    ["Mots de l'identité rencontrés (× 0,38)", candidate.keywordScore * 0.38, candidate.matched.join(", ") || "aucun"],
    ["Résultats passés sur les signaux voisins", (candidate.performance - 0.5) * 0.09, pct(candidate.performance)],
    ["Confiance (entraînement et perte)", (candidate.confidence - 0.5) * 0.03, pct(candidate.confidence)],
    ["Bonus de famille", candidate.familyBonus, candidate.familyBonus ? "oui" : "non"],
    ["Latence historique", -candidate.latencyPenalty, ""],
    ["Charge actuelle", -candidate.loadPenalty, candidate.loadPenalty ? "déjà sollicité" : "libre"],
  ];
  return (
    <div className="mt-4 rounded-xl border border-line bg-black/25 p-3.5">
      <div className="flex items-center justify-between gap-3">
        <p className="text-xs font-bold">{candidate.stableId} · {candidate.name}</p>
        <button onClick={onOpen} className="text-[11px] font-semibold text-lime hover:underline">Ouvrir l'expert</button>
      </div>
      <p className="font-mono text-[10px] text-muted">{candidate.currentKey}</p>
      <dl className="mt-2.5 space-y-1.5">
        {rows.map(([label, value, hint]) => (
          <div key={label} className="grid grid-cols-[1fr_86px_52px] items-center gap-2 text-[11px]">
            <dt className="text-muted">{label} {hint && <span className="text-cream/60">· {hint}</span>}</dt>
            <Bar value={Math.abs(value) / 0.35} color={value >= 0 ? "#c8f169" : "#ff7a9e"} className="h-1" />
            <dd className="text-right font-mono">{value >= 0 ? "+" : ""}{dec(value, 3)}</dd>
          </div>
        ))}
        <div className="flex justify-between border-t border-line pt-2 text-xs font-bold">
          <dt>Score estimé</dt><dd className="font-mono text-lime">{dec(candidate.score, 3)}</dd>
        </div>
      </dl>
      <p className="mt-2 text-[10px] leading-snug text-muted">
        Une estimation, pas une garantie : aucun micro-neurone de cet expert n'a tourné pour l'obtenir. Vos retours
        déplacent la ligne « résultats passés ».
      </p>
    </div>
  );
}

function SignalStrip({ signal, keywords, unknown }: { signal: number[]; keywords: string[]; unknown: string[] }) {
  const max = Math.max(...signal.map(Math.abs), 0.01);
  return (
    <div className="mt-4 rounded-xl border border-line bg-black/20 p-3.5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <Eyebrow>Signal encodé · {signal.length} dimensions</Eyebrow>
        <p className="font-mono text-[10px] text-muted">
          mots porteurs : <span className="text-cyan">{keywords.join(" · ") || "—"}</span>
          {unknown.length > 0 && <> · jamais vus : <span className="text-amber">{unknown.join(", ")}</span></>}
        </p>
      </div>
      <div className="mt-3 flex h-12 items-center gap-px" aria-hidden>
        {signal.map((v, i) => (
          <span key={i} className="flex h-full min-w-0 flex-1 items-center">
            <span
              className="w-full rounded-sm"
              style={{
                height: `${Math.max(4, (Math.abs(v) / max) * 100)}%`,
                background: v >= 0 ? "#63d8e8" : "#ff8a3d",
                opacity: 0.35 + (Math.abs(v) / max) * 0.65,
              }}
            />
          </span>
        ))}
      </div>
    </div>
  );
}
