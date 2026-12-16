"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { Boxes, CircuitBoard, GraduationCap, Network, X, Zap } from "lucide-react";
import ExpertsView from "./ExpertsView";
import InferenceView from "./InferenceView";
import SchedulerView from "./SchedulerView";
import SystemView from "./SystemView";
import TrainingView from "./TrainingView";
import { api, fmt, pct, type AppState, type JobDetail, type JobParams } from "./types";
import { Bar, Eyebrow, Spinner, primaryButton } from "./ui";

const NAV = [
  { id: "inference", label: "Inférence", icon: Zap, hint: "Signal, routage, jetons" },
  { id: "scheduler", label: "Ordonnanceur", icon: Boxes, hint: "Paquets et mémoire longue" },
  { id: "experts", label: "Macro-neurones", icon: Network, hint: "Clés, versions, synapses" },
  { id: "training", label: "Entraînement", icon: GraduationCap, hint: "Documents et sessions" },
  { id: "system", label: "Système", icon: CircuitBoard, hint: "Architecture et limites" },
] as const;

type View = (typeof NAV)[number]["id"];
const wait = (ms: number) => new Promise((resolve) => window.setTimeout(resolve, ms));

export default function AxoneApp() {
  const [data, setData] = useState<AppState | null>(null);
  const [detail, setDetail] = useState<JobDetail | null>(null);
  const [view, setView] = useState<View>("inference");
  const [selectedExpert, setSelectedExpert] = useState<string | null>(null);
  const [running, setRunning] = useState(false);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [toast, setToast] = useState<{ message: string; error?: boolean } | null>(null);
  const runToken = useRef(0);
  const pendingControl = useRef<string | null>(null);
  const detailRef = useRef<JobDetail | null>(null);
  detailRef.current = detail;

  const notify = useCallback((message: string, isError = false) => {
    setToast({ message, error: isError });
    window.setTimeout(() => setToast((t) => (t?.message === message ? null : t)), 6500);
  }, []);

  const refresh = useCallback(async () => {
    const state = await api<AppState>("/api/state");
    setData(state);
    return state;
  }, []);

  const syncDetail = useCallback((next: JobDetail | null) => {
    setDetail(next);
    if (!next) return;
    setData((previous) => {
      if (!previous) return previous;
      const { state, nextAvailableAt, ...summary } = next.job;
      void state;
      void nextAvailableAt;
      const exists = previous.jobs.some((j) => j.id === summary.id);
      return {
        ...previous,
        jobs: exists ? previous.jobs.map((j) => (j.id === summary.id ? summary : j)) : [summary, ...previous.jobs],
      };
    });
  }, []);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const state = await refresh();
        if (!cancelled && state.jobs[0]) {
          const first = await api<JobDetail>(`/api/jobs/${state.jobs[0].id}`);
          if (!cancelled) setDetail(first);
        }
      } catch (e) {
        if (!cancelled) setError(e instanceof Error ? e.message : "Le système n'a pas pu démarrer.");
      }
    })();
    return () => { cancelled = true; };
  }, [refresh]);

  const applyControl = useCallback(
    async (jobId: number, action: string) => {
      const result = await api<{ deleted: boolean; detail: JobDetail | null }>(`/api/jobs/${jobId}`, {
        method: "PATCH",
        body: JSON.stringify({ action }),
      });
      if (result.deleted) {
        setDetail(null);
        notify("Job supprimé de la mémoire longue, unités et paquets compris.");
      } else if (result.detail) syncDetail(result.detail);
      await refresh();
    },
    [notify, refresh, syncDetail],
  );

  /**
   * La boucle ne calcule rien elle-même : elle demande un paquet, affiche le
   * résultat, respecte la pause imposée par le serveur, puis demande le
   * suivant. Fermer l'onglet arrête donc les demandes, pas le travail, qui
   * reste en base.
   */
  const executePackets = useCallback(
    async (jobId: number, token: number) => {
      for (let i = 0; i < 600; i++) {
        if (runToken.current !== token) return;
        const result = await api<{ status: string; retryAfterMs: number; detail: JobDetail }>(`/api/jobs/${jobId}/packet`, {
          method: "POST",
          body: "{}",
        });
        if (runToken.current !== token) return;
        syncDetail(result.detail);
        if (pendingControl.current) {
          const action = pendingControl.current;
          pendingControl.current = null;
          if (!["termine", "erreur"].includes(result.detail.job.status) || action === "supprimer") {
            await applyControl(jobId, action);
          }
          return;
        }
        if (["termine", "annule", "erreur", "pause"].includes(result.detail.job.status)) return;
        if (result.retryAfterMs > 0) await wait(Math.min(4000, result.retryAfterMs + 2));
      }
    },
    [applyControl, syncDetail],
  );

  const run = useCallback(
    async (jobIds: number[]) => {
      if (running || !jobIds.length) return;
      const token = ++runToken.current;
      pendingControl.current = null;
      setRunning(true);
      try {
        for (const jobId of jobIds) {
          if (runToken.current !== token) break;
          if (detailRef.current?.job.id !== jobId) syncDetail(await api<JobDetail>(`/api/jobs/${jobId}`));
          await executePackets(jobId, token);
          if (pendingControl.current) break;
        }
      } catch (e) {
        notify(e instanceof Error ? e.message : "Un paquet a échoué.", true);
      } finally {
        setRunning(false);
        await refresh().catch(() => undefined);
      }
    },
    [executePackets, notify, refresh, running, syncDetail],
  );

  const create = async (prompt: string, params: JobParams, auto: boolean) => {
    setBusy("create");
    try {
      const created = await api<JobDetail>("/api/jobs", {
        method: "POST",
        body: JSON.stringify({ prompt, params }),
      });
      syncDetail(created);
      await refresh();
      if (auto) void run([created.job.id]);
      else notify(`${created.units.length} unités de travail écrites en mémoire longue. Rien n'a encore été calculé.`);
    } catch (e) {
      notify(e instanceof Error ? e.message : "Création impossible.", true);
    } finally {
      setBusy(null);
    }
  };

  const step = async () => {
    const jobId = detailRef.current?.job.id;
    if (!jobId || running) return;
    setBusy("step");
    try {
      for (let i = 0; i < 6; i++) {
        const result = await api<{ status: string; retryAfterMs: number; detail: JobDetail }>(`/api/jobs/${jobId}/packet`, {
          method: "POST",
          body: "{}",
        });
        syncDetail(result.detail);
        if (result.status !== "refroidissement" && result.status !== "occupe") break;
        await wait(result.retryAfterMs + 4);
      }
      await refresh();
    } catch (e) {
      notify(e instanceof Error ? e.message : "Le paquet a échoué.", true);
    } finally {
      setBusy(null);
    }
  };

  const control = async (action: string) => {
    const jobId = detailRef.current?.job.id;
    if (!jobId) return;
    if (running) {
      // On laisse le paquet en cours se persister d'un bloc, puis on applique.
      pendingControl.current = action;
      notify("Le paquet en cours se termine et s'écrit en base, puis je m'arrête.");
      return;
    }
    try {
      await applyControl(jobId, action);
    } catch (e) {
      notify(e instanceof Error ? e.message : "Action impossible.", true);
    }
  };

  const feedback = async (rating: "up" | "down", correction?: string) => {
    const jobId = detailRef.current?.job.id;
    if (!jobId) return;
    setBusy("feedback");
    try {
      const result = await api<{ note: string; key: string | null }>("/api/feedback", {
        method: "POST",
        body: JSON.stringify({ jobId, rating, correction }),
      });
      syncDetail(await api<JobDetail>(`/api/jobs/${jobId}`));
      await refresh();
      notify(result.key ? `Nouvelle clé ${result.key}. ${result.note}` : result.note);
    } catch (e) {
      notify(e instanceof Error ? e.message : "Retour impossible à enregistrer.", true);
    } finally {
      setBusy(null);
    }
  };

  const openExpert = (id: string) => {
    setSelectedExpert(id);
    setView("experts");
    window.scrollTo({ top: 0, behavior: "smooth" });
  };

  if (error && !data) {
    return (
      <main className="flex min-h-screen items-center justify-center p-6">
        <div className="max-w-md rounded-2xl border border-rose/40 bg-panel p-6">
          <h1 className="text-xl font-semibold">Le réseau n'a pas démarré</h1>
          <p className="mt-2 text-sm leading-relaxed text-muted">{error}</p>
          <button className={`${primaryButton} mt-4`} onClick={() => window.location.reload()}>Réessayer</button>
        </div>
      </main>
    );
  }

  if (!data) return <Loading />;

  const pending = data.jobs
    .filter((j) => ["en_attente", "en_cours"].includes(j.status))
    .sort((a, b) => b.priority - a.priority || a.id - b.id);

  return (
    <div className="min-h-screen">
      <aside className="fixed inset-y-0 left-0 z-20 hidden w-[238px] flex-col border-r border-line bg-[#0c0e0a]/95 p-5 md:flex">
        <button className="flex items-center gap-3 text-left" onClick={() => setView("inference")}>
          <Logo />
          <span>
            <span className="block text-xl font-black tracking-[0.16em]">AXONE</span>
            <span className="block text-[10px] leading-tight text-muted">macro-neurones · paquets de calcul</span>
          </span>
        </button>

        <nav className="mt-8 space-y-1.5">
          {NAV.map((item) => (
            <button
              key={item.id}
              onClick={() => setView(item.id)}
              className={`flex w-full items-center gap-3 rounded-xl px-3 py-2.5 text-left transition ${
                view === item.id ? "bg-lime text-[#141a08]" : "text-cream/80 hover:bg-white/[0.05]"
              }`}
            >
              <item.icon className="h-4.5 w-4.5 shrink-0" />
              <span className="min-w-0">
                <span className="block text-sm leading-tight font-bold">{item.label}</span>
                <span className={`block truncate text-[10px] ${view === item.id ? "text-[#141a08]/70" : "text-muted"}`}>{item.hint}</span>
              </span>
              {item.id === "scheduler" && data.queue.waitingUnits > 0 && (
                <span className="ml-auto rounded-full bg-amber px-1.5 py-0.5 font-mono text-[9px] font-black text-[#1d1605]">
                  {data.queue.waitingUnits}
                </span>
              )}
            </button>
          ))}
        </nav>

        <div className="mt-auto space-y-4">
          <div className="rounded-2xl border border-line bg-black/25 p-3.5">
            <Eyebrow>Puissance disponible</Eyebrow>
            <p className="mt-1.5 font-mono text-lg font-black text-lime">{pct(data.compute.systemAvailability)}</p>
            <Bar value={data.compute.systemAvailability} className="mt-1.5" />
            <p className="mt-2 font-mono text-[9px] leading-relaxed text-muted">
              {data.compute.cores} cœurs · charge {data.compute.load.toFixed(2).replace(".", ",")}
              <br />{fmt(data.compute.benchmarkOpsPerMs)} op/ms étalonnées
            </p>
          </div>
          <dl className="grid grid-cols-2 gap-3 text-[11px]">
            <div><dt className="text-muted">Experts</dt><dd className="font-mono text-sm font-bold">{fmt(data.experts.length)}</dd></div>
            <div><dt className="text-muted">Vocabulaire</dt><dd className="font-mono text-sm font-bold">{fmt(data.model.vocabulary)}</dd></div>
            <div><dt className="text-muted">Sessions</dt><dd className="font-mono text-sm font-bold">{fmt(data.model.sessionCounter)}</dd></div>
            <div><dt className="text-muted">En attente</dt><dd className="font-mono text-sm font-bold text-amber">{fmt(data.queue.waitingUnits)}</dd></div>
          </dl>
          <p className="text-[10px] leading-relaxed text-muted">
            Petit modèle épars, entraîné ici même. Ses poids vivent en PostgreSQL, pas chez un fournisseur.
          </p>
        </div>
      </aside>

      <header className="sticky top-0 z-20 border-b border-line bg-[#0c0e0a]/95 px-4 py-3 backdrop-blur md:hidden">
        <div className="flex items-center gap-2.5">
          <Logo small />
          <span className="font-black tracking-[0.16em]">AXONE</span>
          <span className="ml-auto font-mono text-[10px] text-amber">{data.queue.waitingUnits} unités en mémoire longue</span>
        </div>
        <nav className="mt-3 flex gap-1.5 overflow-x-auto pb-1">
          {NAV.map((item) => (
            <button key={item.id} onClick={() => setView(item.id)} className={`shrink-0 rounded-full px-3 py-1.5 text-xs font-bold ${view === item.id ? "bg-lime text-[#141a08]" : "border border-line text-muted"}`}>
              {item.label}
            </button>
          ))}
        </nav>
      </header>

      <main className="md:pl-[238px]">
        <div className="mx-auto max-w-[1520px] px-4 py-6 sm:px-7 sm:py-8">
          {view === "inference" && (
            <InferenceView
              data={data}
              detail={detail}
              running={running}
              busy={busy}
              onCreate={create}
              onStep={step}
              onRun={() => detail && void run([detail.job.id])}
              onPause={() => control("pause")}
              onControl={control}
              onSelectJob={(id) => {
                if (running) return notify("Mettez le calcul en pause avant de changer de job.");
                void api<JobDetail>(`/api/jobs/${id}`).then(syncDetail).catch((e) => notify(e.message, true));
              }}
              onOpenExpert={openExpert}
              onFeedback={feedback}
            />
          )}
          {view === "scheduler" && (
            <SchedulerView
              data={data}
              detail={detail}
              running={running}
              busy={busy}
              onSelectJob={(id) => {
                if (running) return notify("Mettez le calcul en pause avant de changer de job.");
                void api<JobDetail>(`/api/jobs/${id}`).then(syncDetail).catch((e) => notify(e.message, true));
              }}
              onRunJob={(id) => void run([id])}
              onRunQueue={() => void run(pending.map((j) => j.id))}
              onStep={step}
              onPause={() => control("pause")}
              onControl={control}
              onRefresh={async () => {
                setBusy("refresh");
                try { await refresh(); } finally { setBusy(null); }
              }}
            />
          )}
          {view === "experts" && (
            <ExpertsView data={data} selectedId={selectedExpert} onSelect={setSelectedExpert} onChanged={async () => { await refresh(); }} notify={notify} />
          )}
          {view === "training" && (
            <TrainingView data={data} onChanged={async () => { await refresh(); }} onOpenExpert={openExpert} notify={notify} />
          )}
          {view === "system" && <SystemView data={data} notify={notify} />}
          <footer className="mt-10 flex flex-wrap justify-between gap-2 border-t border-line pt-4 font-mono text-[10px] text-muted">
            <span>AXONE · révision du modèle {data.model.revision} · {fmt(data.queue.packetsExecuted)} paquets exécutés</span>
            <span>une requête = un paquet · le reste attend en PostgreSQL</span>
          </footer>
        </div>
      </main>

      {toast && (
        <div className={`fixed right-4 bottom-4 z-40 flex max-w-sm items-start gap-3 rounded-2xl border p-4 text-sm leading-relaxed shadow-2xl ${toast.error ? "border-rose/50 bg-[#241116]" : "border-lime/40 bg-[#161c0e]"}`}>
          <p>{toast.message}</p>
          <button onClick={() => setToast(null)} className="shrink-0 text-muted hover:text-cream"><X className="h-4 w-4" /></button>
        </div>
      )}
    </div>
  );
}

function Logo({ small = false }: { small?: boolean }) {
  const size = small ? 32 : 42;
  return (
    <svg width={size} height={size} viewBox="0 0 48 48" aria-hidden className="shrink-0">
      <rect width="48" height="48" rx="13" fill="#c8f169" />
      <g stroke="#141a08" strokeWidth="2.2" strokeLinecap="round">
        <path d="M11 24h9M20 24l8-10M20 24h9M20 24l8 11M28 14h8M29 24h8M28 35h8" />
      </g>
      <g fill="#141a08">
        <circle cx="10" cy="24" r="3.4" />
        <circle cx="20" cy="24" r="4" />
        <circle cx="28" cy="14" r="2.8" opacity=".45" />
        <circle cx="29" cy="24" r="3.6" />
        <circle cx="28" cy="35" r="2.8" opacity=".45" />
        <circle cx="38" cy="24" r="3" />
      </g>
    </svg>
  );
}

function Loading() {
  return (
    <main className="flex min-h-screen items-center justify-center p-6">
      <div className="w-full max-w-lg">
        <Logo />
        <h1 className="mt-5 text-3xl font-semibold tracking-tight">AXONE charge ses poids</h1>
        <p className="mt-3 text-sm leading-relaxed text-muted">
          Si c'est le tout premier démarrage, le serveur est en train d'entraîner réellement les 72 macro-neurones et le
          réseau principal sur le corpus initial. Comptez une vingtaine de secondes : ce n'est pas un écran d'attente
          décoratif, ce sont des millions de mises à jour de synapses.
        </p>
        <div className="mt-6 flex items-center gap-3 text-sm font-semibold text-lime">
          <Spinner label="Lecture de la mémoire longue…" />
        </div>
        <div className="mt-5 flex flex-wrap gap-1" aria-hidden>
          {Array.from({ length: 72 }).map((_, i) => (
            <span key={i} className="h-2.5 w-2.5 rounded-[3px] bg-lime/70" style={{ opacity: 0.15 + ((i * 37) % 10) / 12 }} />
          ))}
        </div>
      </div>
    </main>
  );
}
