"use client";

import { useEffect, useMemo, useState } from "react";
import { History, RotateCcw, Search, Sparkles } from "lucide-react";
import { FUNCTION_META, api, date, dec, fmt, pct, type AppState, type Expert } from "./types";
import { Bar, Eyebrow, FunctionBadge, Panel, Spinner, ghostButton, inputClass } from "./ui";

type Detail = {
  expert: Expert;
  versions: {
    id: number; key: string; version: number; sessionCode: string; modifiedCount: number;
    note: string; activeMicro: number; synapses: number; loss: number; createdAt: string;
  }[];
  documents: { id: number; title: string; preview: string; source: string; tokenCount: number; sessionCode: string; createdAt: string }[];
  microSample: { address: number; gain: number; bias: number; synapseCount: number; synapses: { token: string; weight: number }[] }[];
};

export default function ExpertsView({
  data,
  selectedId,
  onSelect,
  onChanged,
  notify,
}: {
  data: AppState;
  selectedId: string | null;
  onSelect: (id: string) => void;
  onChanged: () => Promise<void>;
  notify: (message: string, error?: boolean) => void;
}) {
  const [query, setQuery] = useState("");
  const [family, setFamily] = useState("toutes");
  const [sort, setSort] = useState("identite");
  const [detail, setDetail] = useState<Detail | null>(null);
  const [loading, setLoading] = useState(false);
  const [restoring, setRestoring] = useState<number | null>(null);

  const activeId = selectedId ?? data.experts[1]?.stableId ?? data.experts[0]?.stableId;

  useEffect(() => {
    if (!activeId) return;
    let cancelled = false;
    setLoading(true);
    api<Detail>(`/api/experts/${activeId}`)
      .then((d) => { if (!cancelled) setDetail(d); })
      .catch((e) => notify(e.message, true))
      .finally(() => { if (!cancelled) setLoading(false); });
    return () => { cancelled = true; };
  }, [activeId, data.model.revision, notify]);

  const experts = useMemo(() => {
    const q = query.toLowerCase().trim();
    const rows = data.experts.filter(
      (e) =>
        (family === "toutes" || e.functionCode === family) &&
        (!q || `${e.stableId} ${e.name} ${e.specialty} ${e.keywords.join(" ")} ${e.currentKey}`.toLowerCase().includes(q)),
    );
    if (sort === "version") rows.sort((a, b) => b.version - a.version || b.trainedTokens - a.trainedTokens);
    if (sort === "micro") rows.sort((a, b) => b.activeMicro - a.activeMicro);
    if (sort === "usages") rows.sort((a, b) => b.uses - a.uses);
    if (sort === "performance") rows.sort((a, b) => b.performance - a.performance);
    return rows;
  }, [data.experts, query, family, sort]);

  const restore = async (versionId: number) => {
    setRestoring(versionId);
    try {
      const r = await api<{ key: string; restoredFrom: string }>(`/api/experts/${activeId}`, {
        method: "POST",
        body: JSON.stringify({ action: "restaurer", versionId }),
      });
      notify(`Poids de ${r.restoredFrom} restaurés sous la nouvelle clé ${r.key}.`);
      await onChanged();
    } catch (e) {
      notify(e instanceof Error ? e.message : "Restauration impossible.", true);
    } finally {
      setRestoring(null);
    }
  };

  return (
    <div className="space-y-5">
      <header className="animate-rise">
        <Eyebrow>{fmt(data.experts.length)} macro-neurones · identité stable, versions retrouvables</Eyebrow>
        <h1 className="mt-2 text-3xl font-semibold tracking-tight sm:text-4xl">Les experts et leurs vraies synapses</h1>
        <p className="mt-3 max-w-3xl text-sm leading-relaxed text-muted">
          Le routeur apprend <span className="font-mono text-cream">T-0042</span>, jamais la clé entière : il n'a donc pas à
          réapprendre une identité à chaque entraînement. La clé, elle, sert à retrouver la bonne version des poids — et à
          revenir en arrière quand une session a fait plus de mal que de bien.
        </p>
      </header>

      <div className="grid items-start gap-5 xl:grid-cols-[1.05fr_1fr]">
        <Panel className="p-4 sm:p-5">
          <div className="flex flex-wrap gap-2">
            <label className="relative min-w-52 flex-1">
              <Search className="pointer-events-none absolute top-3 left-3 h-4 w-4 text-muted" />
              <input className={`${inputClass} pl-9`} value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Chercher un expert, un mot-clé, une clé…" />
            </label>
            <select className={`${inputClass} w-auto`} value={sort} onChange={(e) => setSort(e.target.value)}>
              <option value="identite">Par identité</option>
              <option value="version">Versions récentes</option>
              <option value="micro">Micro-neurones</option>
              <option value="usages">Plus sollicités</option>
              <option value="performance">Meilleurs retours</option>
            </select>
          </div>
          <div className="mt-3 flex flex-wrap gap-1.5">
            <button onClick={() => setFamily("toutes")} className={`rounded-full border px-3 py-1.5 text-xs font-bold ${family === "toutes" ? "border-lime bg-lime text-[#141a08]" : "border-line text-muted hover:text-cream"}`}>
              Toutes · {data.experts.length}
            </button>
            {Object.entries(FUNCTION_META).map(([code, meta]) => (
              <button
                key={code}
                onClick={() => setFamily(code)}
                className="rounded-full border px-3 py-1.5 text-xs font-bold transition"
                style={family === code ? { borderColor: meta.color, background: meta.color, color: "#141a08" } : { borderColor: "#272d21", color: meta.color }}
              >
                {code} {meta.label} · {data.experts.filter((e) => e.functionCode === code).length}
              </button>
            ))}
          </div>

          <div className="mt-4 grid max-h-[calc(100vh-330px)] min-h-96 gap-2 overflow-y-auto pr-1 sm:grid-cols-2">
            {experts.map((e) => (
              <button
                key={e.stableId}
                onClick={() => onSelect(e.stableId)}
                className={`rounded-xl border p-3.5 text-left transition ${activeId === e.stableId ? "border-lime/60 bg-lime/[0.06]" : "border-line bg-black/20 hover:border-cream/25"}`}
              >
                <span className="flex items-center justify-between gap-2">
                  <span className="flex items-center gap-2 font-mono text-xs font-black"><FunctionBadge code={e.functionCode} />{e.stableId}</span>
                  <span className="rounded-md bg-white/[0.06] px-1.5 py-0.5 font-mono text-[10px] font-bold text-amber">v{String(e.version).padStart(2, "0")}</span>
                </span>
                <span className="mt-2 block leading-tight font-bold">{e.name}</span>
                <span className="mt-1 line-clamp-2 block text-[11px] leading-snug text-muted">{e.specialty}</span>
                <Bar value={e.activeMicro / 7000} color={FUNCTION_META[e.functionCode]?.color} className="mt-3" />
                <span className="mt-1.5 flex justify-between font-mono text-[9px] text-muted">
                  <span>{fmt(e.activeMicro)} µ-neurones</span>
                  <span>{e.uses} usages</span>
                  <span>perte {dec(e.lastLoss, 3)}</span>
                </span>
              </button>
            ))}
            {!experts.length && <p className="p-6 text-sm text-muted">Aucun expert ne correspond. Entraînez-en un nouveau, c'est exactement le genre de trou qu'il faut combler.</p>}
          </div>
        </Panel>

        <div className="space-y-5 xl:sticky xl:top-5">
          {loading && !detail ? (
            <Panel className="p-8 text-muted"><Spinner label="Lecture des poids en mémoire longue…" /></Panel>
          ) : detail ? (
            <>
              <Panel className="overflow-hidden">
                <div className="p-5" style={{ background: FUNCTION_META[detail.expert.functionCode]?.soft }}>
                  <div className="flex flex-wrap items-start justify-between gap-3">
                    <div>
                      <FunctionBadge code={detail.expert.functionCode} withLabel />
                      <h2 className="mt-2 text-2xl font-semibold tracking-tight">{detail.expert.stableId} · {detail.expert.name}</h2>
                      <p className="mt-1 max-w-lg text-sm text-cream/75">{detail.expert.specialty}</p>
                    </div>
                    {loading && <Spinner />}
                  </div>
                  <KeyAnatomy keyText={detail.expert.currentKey} />
                </div>
                <div className="grid grid-cols-2 gap-4 p-5 sm:grid-cols-4">
                  <Mini label="µ-neurones actifs" value={fmt(detail.expert.activeMicro)} hint={`sur ${fmt(detail.expert.microCapacity)} adresses`} />
                  <Mini label="Synapses" value={fmt(detail.expert.synapses)} hint="poids non nuls en base" />
                  <Mini label="Jetons appris" value={fmt(detail.expert.trainedTokens)} hint={`${detail.expert.documentsCount} document(s)`} />
                  <Mini label="Perte finale" value={dec(detail.expert.lastLoss, 3)} hint="softmax échantillonnée" />
                  <Mini label="Usages" value={fmt(detail.expert.uses)} hint={`${dec(detail.expert.averageLatencyMs, 1)} ms en moyenne`} />
                  <Mini label="Retours" value={pct(detail.expert.performance)} hint={`${detail.expert.feedbackCount} retour(s), lissage bayésien`} />
                  <Mini label="Version" value={`v${String(detail.expert.version).padStart(2, "0")}`} hint={`${detail.versions.length} version(s) conservée(s)`} />
                  <Mini label="Densité" value={pct(detail.expert.activeMicro / detail.expert.microCapacity, 2)} hint="le reste vaut zéro" />
                </div>
                <div className="border-t border-line px-5 py-4">
                  <Eyebrow>Identité reconnue par le routeur</Eyebrow>
                  <div className="mt-2 flex flex-wrap gap-1.5">
                    {detail.expert.keywords.slice(0, 42).map((k) => (
                      <span key={k} className="rounded-full bg-white/[0.05] px-2 py-0.5 text-[11px] text-cream/80">{k}</span>
                    ))}
                  </div>
                </div>
              </Panel>

              <Panel className="p-5">
                <div className="flex items-center justify-between">
                  <div>
                    <Eyebrow>Historique des versions</Eyebrow>
                    <p className="mt-1 text-sm font-semibold">On n'écrase jamais une clé, on en ajoute une</p>
                  </div>
                  <History className="h-5 w-5 text-amber" />
                </div>
                <ol className="mt-4 max-h-80 space-y-2 overflow-y-auto pr-1">
                  {detail.versions.map((v, i) => (
                    <li key={v.id} className={`rounded-xl border p-3.5 ${i === 0 ? "border-amber/45 bg-amber/[0.06]" : "border-line bg-black/20"}`}>
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span className="font-mono text-xs font-black text-amber">{v.key}</span>
                        <span className="text-[10px] text-muted">{date(v.createdAt)}{i === 0 ? " · version active" : ""}</span>
                      </div>
                      <p className="mt-1.5 text-xs leading-relaxed text-cream/80">{v.note}</p>
                      <div className="mt-2 flex flex-wrap items-center justify-between gap-2 font-mono text-[10px] text-muted">
                        <span>{fmt(v.activeMicro)} µ-neurones · {fmt(v.synapses)} synapses · perte {dec(v.loss, 3)} · {v.modifiedCount} expert(s) dans {v.sessionCode}</span>
                        {i > 0 && (
                          <button className={`${ghostButton} px-2.5 py-1.5 text-[11px]`} disabled={restoring !== null} onClick={() => void restore(v.id)}>
                            {restoring === v.id ? <Spinner /> : <RotateCcw className="h-3.5 w-3.5" />} Restaurer ces poids
                          </button>
                        )}
                      </div>
                    </li>
                  ))}
                </ol>
              </Panel>

              <Panel className="p-5">
                <Eyebrow>Micro-neurones réels, lus en base à l'ouverture de cette fiche</Eyebrow>
                <p className="mt-1.5 text-xs leading-relaxed text-muted">
                  Chaque ligne est un micro-neurone matérialisé : son adresse parmi {fmt(detail.expert.microCapacity)}, le gain et le
                  biais que la rétropropagation lui a donnés, puis ses synapses les plus fortes vers le vocabulaire.
                </p>
                <div className="mt-4 max-h-96 space-y-1.5 overflow-y-auto pr-1">
                  {detail.microSample.map((n) => (
                    <div key={n.address} className="rounded-lg border border-line bg-black/20 px-3 py-2.5">
                      <p className="font-mono text-[10px] text-muted">
                        µ n° <strong className="text-cyan">{fmt(n.address)}</strong> · gain {dec(n.gain, 3)} · biais {dec(n.bias, 3)} · {n.synapseCount} synapse(s)
                      </p>
                      <p className="mt-1.5 flex flex-wrap gap-1">
                        {n.synapses.map((s, i) => (
                          <span key={i} className="rounded-md bg-white/[0.05] px-1.5 py-0.5 font-mono text-[10px]">
                            {s.token} <span className={s.weight >= 0 ? "text-lime" : "text-rose"}>{s.weight >= 0 ? "+" : ""}{dec(s.weight, 3)}</span>
                          </span>
                        ))}
                      </p>
                    </div>
                  ))}
                </div>
              </Panel>

              {detail.documents.length > 0 && (
                <Panel className="p-5">
                  <Eyebrow>Documents qui l'ont formé</Eyebrow>
                  <div className="mt-3 space-y-2.5">
                    {detail.documents.map((d) => (
                      <article key={d.id} className="border-l-2 border-line pl-3">
                        <p className="text-xs font-bold">{d.title} <span className="font-mono font-normal text-muted">· {d.sessionCode} · {d.source} · {fmt(d.tokenCount)} jetons</span></p>
                        <p className="mt-0.5 line-clamp-2 text-xs leading-relaxed text-muted">{d.preview}</p>
                      </article>
                    ))}
                  </div>
                </Panel>
              )}
            </>
          ) : null}
        </div>
      </div>
    </div>
  );
}

function KeyAnatomy({ keyText }: { keyText: string }) {
  const match = keyText.match(/^([A-Z])-(\d+)-v(\d+)-(B\d+)-mod(\d+)$/);
  if (!match) return <p className="mt-4 font-mono text-sm">{keyText}</p>;
  const [, code, number, version, session, modified] = match;
  const parts = [
    { text: code, label: FUNCTION_META[code]?.label ?? "Fonction", color: FUNCTION_META[code]?.color },
    { text: number, label: "identité stable", color: "#f0efdf" },
    { text: `v${version}`, label: "version des poids", color: "#f2c14e" },
    { text: session, label: "session d'entraînement", color: "#63d8e8" },
    { text: `mod${modified}`, label: `${Number(modified)} expert(s) modifié(s)`, color: "#ff7a9e" },
  ];
  return (
    <div className="mt-5 flex flex-wrap items-end gap-x-1 gap-y-3 rounded-2xl border border-line bg-black/35 p-4">
      <Sparkles className="mr-2 mb-1 h-4 w-4 text-amber" />
      {parts.map((part, i) => (
        <span key={part.label} className="flex items-end gap-1">
          {i > 0 && <span className="pb-5 font-mono text-xl text-muted">-</span>}
          <span>
            <span className="block font-mono text-xl font-black tracking-tight" style={{ color: part.color }}>{part.text}</span>
            <span className="mt-0.5 block max-w-28 text-[9px] leading-tight text-muted">{part.label}</span>
          </span>
        </span>
      ))}
    </div>
  );
}

function Mini({ label, value, hint }: { label: string; value: string; hint: string }) {
  return (
    <div>
      <Eyebrow>{label}</Eyebrow>
      <p className="mt-1 text-lg font-semibold tracking-tight">{value}</p>
      <p className="text-[10px] leading-snug text-muted">{hint}</p>
    </div>
  );
}
