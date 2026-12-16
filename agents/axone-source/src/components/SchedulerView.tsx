"use client";

import { useState } from "react";
import { Activity, Boxes, Cpu, Database, Gauge, MemoryStick, Pause, Play, RefreshCw, SkipForward, Trash2, Timer } from "lucide-react";
import { PHASE_META, date, dec, fmt, pct, type AppState, type JobDetail } from "./types";
import { Bar, Eyebrow, Panel, Stat, StatusPill, ghostButton, primaryButton } from "./ui";

type Props = {
  data: AppState;
  detail: JobDetail | null;
  running: boolean;
  busy: string | null;
  onSelectJob: (id: number) => void;
  onRunJob: (id: number) => void;
  onRunQueue: () => void;
  onStep: () => Promise<void>;
  onPause: () => Promise<void>;
  onControl: (action: string) => Promise<void>;
  onRefresh: () => Promise<void>;
};

export default function SchedulerView(props: Props) {
  const { data, detail, running, busy } = props;
  const [unitFilter, setUnitFilter] = useState("toutes");
  const compute = data.compute;
  const queue = [...data.jobs].sort((a, b) => {
    const rank = (s: string) => (s === "en_cours" ? 0 : s === "en_attente" ? 1 : s === "pause" ? 2 : 3);
    return rank(a.status) - rank(b.status) || b.priority - a.priority || a.id - b.id;
  });
  const pendingJobs = queue.filter((j) => ["en_attente", "en_cours"].includes(j.status));

  return (
    <div className="space-y-5">
      <header className="animate-rise flex flex-wrap items-end justify-between gap-4">
        <div>
          <Eyebrow>Ordonnanceur · quantum adaptatif · mémoire longue</Eyebrow>
          <h1 className="mt-2 text-3xl font-semibold tracking-tight sm:text-4xl">Le calcul se découpe, le reste attend en base</h1>
          <p className="mt-3 max-w-3xl text-sm leading-relaxed text-muted">
            Aucun délai n'est simulé ici. Avant chaque paquet, le serveur étalonne réellement cette machine, lit sa charge et
            sa mémoire libre, puis exécute exactement ce qui tient dans le budget. Si la machine ralentit en cours de paquet,
            les unités restantes repartent en mémoire longue au lieu d'être forcées.
          </p>
        </div>
        <button className={ghostButton} onClick={() => void props.onRefresh()}>
          <RefreshCw className={`h-4 w-4 ${busy === "refresh" ? "animate-spin" : ""}`} /> Remesurer la machine
        </button>
      </header>

      <Panel className="p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <Eyebrow>Machine mesurée à l'instant</Eyebrow>
            <p className="mt-1 truncate text-sm font-semibold">{compute.cpuModel} · {compute.platform}</p>
          </div>
          <span className="rounded-full border border-lime/40 bg-lime/10 px-3 py-1 font-mono text-xs font-black text-lime">
            {pct(compute.systemAvailability)} de puissance disponible
          </span>
        </div>
        <div className="mt-5 grid gap-5 sm:grid-cols-2 xl:grid-cols-5">
          <div><Cpu className="mb-2 h-4.5 w-4.5 text-lime" /><Stat label="Étalonnage" value={`${fmt(compute.benchmarkOpsPerMs)} op/ms`} hint="Produits scalaires et tanh, le noyau du vrai travail" /></div>
          <div>
            <Activity className="mb-2 h-4.5 w-4.5 text-cyan" />
            <Stat label="Charge système" value={`${dec(compute.load)} / ${compute.cores} cœurs`} hint={`Processeur libre à ${pct(compute.cpuAvailability)}`} />
            <Bar value={compute.loadRatio} color="#63d8e8" className="mt-2" />
          </div>
          <div>
            <MemoryStick className="mb-2 h-4.5 w-4.5 text-amber" />
            <Stat label="Mémoire libre" value={`${fmt(compute.memoryFreeMb)} Mo`} hint={`sur ${fmt(compute.memoryTotalMb)} · processus ${fmt(compute.processMemoryMb)} Mo`} />
            <Bar value={compute.memoryFreeMb / compute.memoryTotalMb} color="#f2c14e" className="mt-2" />
          </div>
          <div><Boxes className="mb-2 h-4.5 w-4.5 text-orange" /><Stat label="Jobs concurrents" value={compute.concurrentJobs} hint="La puissance se partage entre les jobs en cours" /></div>
          <div><Database className="mb-2 h-4.5 w-4.5 text-rose" /><Stat label="En mémoire longue" value={`${fmt(data.queue.waitingUnits)} unités`} hint={`${fmt(data.queue.packetsExecuted)} paquets exécutés · ${dec(data.queue.computeMsTotal, 1)} ms de calcul au total`} /></div>
        </div>

        <div className="mt-6 grid gap-5 border-t border-line pt-5 lg:grid-cols-2">
          <div>
            <Eyebrow>Budget selon le plafond choisi, sur cette machine maintenant</Eyebrow>
            <div className="mt-3 flex h-36 items-end gap-2">
              {[5, 15, 25, 40, 60, 80, 100].map((power) => {
                const budget = 3 + 17 * Math.min(1, (power / 100) * compute.systemAvailability);
                return (
                  <div key={power} className="flex flex-1 flex-col items-center gap-1.5">
                    <span className="font-mono text-[10px] text-lime">{dec(budget, 1)}</span>
                    <div className="w-full rounded-t-md bg-lime/80" style={{ height: `${(budget / 20) * 92}px` }} />
                    <span className="font-mono text-[10px] text-muted">{power} %</span>
                  </div>
                );
              })}
            </div>
            <p className="mt-2 font-mono text-[10px] leading-relaxed text-muted">
              budget = 3 ms + 17 ms × plafond × disponibilité mesurée<br />
              pause = calcul × (1 / cycle de travail − 1)
            </p>
          </div>
          <div>
            <Eyebrow>Débit appris par l'ordonnanceur</Eyebrow>
            <div className="mt-3 space-y-2.5">
              {Object.entries(PHASE_META).map(([phase, meta]) => {
                const profile = data.model.computeProfile[phase];
                return (
                  <div key={phase} className="rounded-xl border border-line bg-black/20 p-3">
                    <div className="flex items-center justify-between gap-3 text-xs">
                      <strong style={{ color: meta.color }}>{meta.label}</strong>
                      <span className="font-mono text-muted">
                        {profile ? `${dec(profile.unitsPerMs, 3)} unités/ms · ${profile.samples} paquet(s) observé(s)` : "pas encore observée, l'étalonnage décide"}
                      </span>
                    </div>
                    <Bar value={profile ? Math.min(1, profile.unitsPerMs / 30) : 0} color={meta.color} className="mt-2" />
                  </div>
                );
              })}
            </div>
            <p className="mt-2 text-[11px] leading-relaxed text-muted">
              Chaque paquet corrige ce profil par moyenne mobile. La prévision s'améliore donc avec l'usage, mais le budget en
              millisecondes reste toujours le juge final, vérifié entre deux unités.
            </p>
          </div>
        </div>
      </Panel>

      <div className="grid items-start gap-5 xl:grid-cols-[1fr_1.15fr]">
        <Panel className="p-5">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <Eyebrow>File en mémoire longue</Eyebrow>
              <p className="mt-1 text-sm font-semibold">{pendingJobs.length} job(s) à calculer, par priorité</p>
            </div>
            <button className={primaryButton} disabled={running || !pendingJobs.length} onClick={props.onRunQueue}>
              <Play className="h-4 w-4" /> Traiter la file
            </button>
          </div>
          <div className="mt-4 max-h-[640px] space-y-2 overflow-y-auto pr-1">
            {queue.map((job) => {
              const waiting = Math.max(0, job.totalUnits - job.doneUnits);
              return (
                <article key={job.id} className={`rounded-xl border p-3.5 ${detail?.job.id === job.id ? "border-lime/55 bg-lime/[0.05]" : "border-line bg-black/20"}`}>
                  <button className="w-full text-left" onClick={() => props.onSelectJob(job.id)}>
                    <span className="flex flex-wrap items-center gap-2 font-mono text-[10px] text-muted">
                      <strong className="text-cream">#{job.id}</strong> priorité {job.priority} · plafond {job.params.powerPercent} % · {date(job.createdAt)}
                      <span className="ml-auto"><StatusPill status={job.status} /></span>
                    </span>
                    <span className="mt-1.5 line-clamp-2 block text-sm font-medium">{job.prompt}</span>
                    <Bar value={job.totalUnits ? job.doneUnits / job.totalUnits : 0} className="mt-2.5" />
                    <span className="mt-1.5 flex justify-between font-mono text-[10px] text-muted">
                      <span>{job.doneUnits}/{job.totalUnits} unités · {job.packetCount} paquet(s)</span>
                      <span className={waiting && !["termine", "annule"].includes(job.status) ? "text-amber" : ""}>
                        {["termine", "annule"].includes(job.status) ? job.chosenExpertId ?? "—" : `${waiting} en attente`}
                      </span>
                    </span>
                  </button>
                  {["en_attente", "en_cours", "pause"].includes(job.status) && (
                    <div className="mt-2.5 flex gap-2">
                      <button className={`${ghostButton} px-2.5 py-1.5 text-[11px]`} disabled={running || job.status === "pause"} onClick={() => props.onRunJob(job.id)}>
                        <Play className="h-3.5 w-3.5" /> Exécuter ses paquets
                      </button>
                    </div>
                  )}
                </article>
              );
            })}
            {!queue.length && <p className="text-sm text-muted">La file est vide. Mettez une inférence en mémoire longue depuis l'onglet Inférence.</p>}
          </div>
        </Panel>

        <div className="space-y-5">
          <Panel className="p-5">
            <Eyebrow>Le cycle d'un paquet</Eyebrow>
            <ol className="mt-4 grid gap-3 sm:grid-cols-2">
              {[
                ["Mesurer", "Étalonnage frais, charge des cœurs, mémoire libre, jobs concurrents. La disponibilité sort de ces nombres, pas d'une constante."],
                ["Prévoir", "Le débit appris pour la phase, ou l'étalonnage au premier passage, donne un nombre d'unités probable."],
                ["Exécuter sous budget", "Les unités tournent une par une. Le chronomètre est relu entre chacune : budget atteint, le paquet rend la main ; machine rapide, il absorbe d'autres unités de la même phase."],
                ["Persister d'un bloc", "Résultats des unités, état du job, générateur aléatoire et paquet sont écrits ensemble. Un crash au milieu ne laisse aucun jeton à moitié calculé."],
                ["Respirer", "La pause entre paquets respecte le plafond de puissance. Le serveur refuse lui-même un paquet demandé trop tôt."],
                ["Apprendre", "Le débit observé corrige le profil de la phase. Le paquet suivant sera mieux dimensionné."],
              ].map(([title, body], i) => (
                <li key={title} className="rounded-xl border border-line bg-black/20 p-3.5">
                  <span className="font-mono text-[10px] font-black text-lime">{String(i + 1).padStart(2, "0")}</span>
                  <strong className="mt-1 block text-[13px]">{title}</strong>
                  <span className="mt-1 block text-xs leading-relaxed text-muted">{body}</span>
                </li>
              ))}
            </ol>
            <p className="mt-4 flex gap-2.5 rounded-xl bg-black/25 p-3.5 text-xs leading-relaxed text-muted">
              <Timer className="mt-0.5 h-4 w-4 shrink-0 text-amber" />
              Une phase ne se mélange jamais à la suivante dans un même paquet : la génération dépend entièrement du routage.
              C'est pour cela que le voisinage de 50 candidats tient souvent en un seul paquet — évaluer un centroïde coûte
              cent fois moins cher que générer un jeton, et l'ordonnanceur n'a aucune raison de faire semblant du contraire.
            </p>
          </Panel>

          {detail && (
            <Panel className="p-5">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <Eyebrow>Unités du job #{detail.job.id} en base</Eyebrow>
                  <p className="mt-1 line-clamp-1 max-w-md text-sm font-semibold">{detail.job.prompt}</p>
                </div>
                <div className="flex gap-2">
                  {!["termine", "annule", "erreur", "pause"].includes(detail.job.status) && (
                    <button className={`${ghostButton} px-2.5 py-1.5 text-[11px]`} disabled={running || !!busy} onClick={() => void props.onStep()}>
                      <SkipForward className="h-3.5 w-3.5" /> Un paquet
                    </button>
                  )}
                  {running && <button className={`${ghostButton} px-2.5 py-1.5 text-[11px]`} onClick={() => void props.onPause()}><Pause className="h-3.5 w-3.5" /> Pause</button>}
                  <button className={`${ghostButton} px-2.5 py-1.5 text-[11px]`} onClick={() => void props.onControl("supprimer")}><Trash2 className="h-3.5 w-3.5" /></button>
                </div>
              </div>
              <div className="mt-3 flex flex-wrap gap-1.5">
                {["toutes", "en_attente", "termine", "ignore"].map((f) => (
                  <button key={f} onClick={() => setUnitFilter(f)} className={`rounded-full border px-2.5 py-1 text-[11px] font-bold ${unitFilter === f ? "border-lime bg-lime text-[#141a08]" : "border-line text-muted"}`}>
                    {f === "toutes" ? "Toutes" : f === "en_attente" ? "En attente" : f === "termine" ? "Calculées" : "Inutiles"} · {f === "toutes" ? detail.units.length : detail.units.filter((u) => u.status === f).length}
                  </button>
                ))}
              </div>
              <div className="mt-3 max-h-[430px] space-y-1 overflow-y-auto pr-1">
                {detail.units.filter((u) => unitFilter === "toutes" || u.status === unitFilter).map((u) => (
                  <div key={u.id} className="grid grid-cols-[38px_10px_1fr_auto] items-center gap-2.5 rounded-lg border border-line/70 bg-black/20 px-3 py-2 text-xs">
                    <span className="font-mono text-muted">#{u.seq}</span>
                    <span className="h-2.5 w-2.5 rounded-sm" style={{ background: u.status === "termine" ? PHASE_META[u.phase]?.color : "transparent", border: `1px solid ${PHASE_META[u.phase]?.color}` }} />
                    <span className="min-w-0">
                      <span className="block truncate font-medium">{u.label}</span>
                      {u.result && (
                        <span className="block truncate font-mono text-[9px] text-muted">
                          {Object.entries(u.result).slice(0, 4).map(([k, v]) => `${k}=${Array.isArray(v) ? v.slice(0, 3).join(",") : typeof v === "object" && v ? "…" : String(v)}`).join(" · ")}
                        </span>
                      )}
                    </span>
                    <span className="font-mono text-[10px] text-muted">
                      {u.status === "termine" ? `${dec(u.durationMs, 2)} ms` : u.status === "ignore" ? "inutile" : "en base"}
                    </span>
                  </div>
                ))}
              </div>
              {detail.packets.length > 0 && (
                <p className="mt-3 flex items-center gap-2 font-mono text-[10px] text-muted">
                  <Gauge className="h-3.5 w-3.5 text-lime" />
                  Dernier paquet : {detail.packets.at(-1)?.unitCount} unités en {dec(detail.packets.at(-1)?.computeMs ?? 0, 2)} ms pour un budget de {dec(detail.packets.at(-1)?.budgetMs ?? 0, 1)} ms.
                </p>
              )}
            </Panel>
          )}
        </div>
      </div>
    </div>
  );
}
