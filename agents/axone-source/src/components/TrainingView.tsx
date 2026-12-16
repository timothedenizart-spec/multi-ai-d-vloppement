"use client";

import { useMemo, useState } from "react";
import { FileUp, GraduationCap, Plus, Sparkles, Trash2 } from "lucide-react";
import { FUNCTION_META, api, date, dec, fmt, type AppState, type Session } from "./types";
import { Bar, Eyebrow, Panel, Slider, Spinner, ghostButton, inputClass, primaryButton } from "./ui";

type Doc = {
  uid: number;
  title: string;
  question: string;
  content: string;
  target: string;
  functionCode: string;
  name: string;
  specialty: string;
  keywords: string;
};

type Result = {
  session: Session;
  vocabulary: number;
  details: {
    stableId: string; name: string; key: string; previousKey: string | null; isNew: boolean;
    documents: number; tokens: number; updates: number; lossFirst: number; lossLast: number;
    activeMicro: number; synapses: number; routing: { score: number; name: string } | null;
  }[];
};

const emptyDoc = (uid: number): Doc => ({
  uid, title: "", question: "", content: "", target: "auto", functionCode: "T", name: "", specialty: "", keywords: "",
});

const EXAMPLE: Partial<Doc> = {
  title: "Les volcans",
  question: "Comment naît un volcan ?",
  content:
    "Un volcan naît quand du magma, de la roche fondue venue des profondeurs, remonte par une fissure de la croûte terrestre. En surface, le magma devient de la lave, et les gaz qu'il contient décident si l'éruption sera tranquille ou explosive. Les volcans se rangent surtout le long des frontières entre plaques tectoniques, là où une plaque plonge sous une autre et fond lentement. Leurs pentes fertilisent les sols, ce qui explique pourquoi tant de villages vivent à leurs pieds malgré le danger.",
  target: "nouveau",
  functionCode: "T",
  name: "Volcans et tectonique",
  specialty: "Magma, plaques tectoniques et éruptions.",
  keywords: "volcan magma lave éruption plaque tectonique séisme",
};

export default function TrainingView({
  data,
  onChanged,
  onOpenExpert,
  notify,
}: {
  data: AppState;
  onChanged: () => Promise<void>;
  onOpenExpert: (id: string) => void;
  notify: (message: string, error?: boolean) => void;
}) {
  const [docs, setDocs] = useState<Doc[]>([emptyDoc(1)]);
  const [epochs, setEpochs] = useState(5);
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<Result | null>(null);

  const update = (uid: number, patch: Partial<Doc>) => setDocs((rows) => rows.map((d) => (d.uid === uid ? { ...d, ...patch } : d)));
  const targets = useMemo(() => {
    const explicit = new Set(docs.filter((d) => d.content.trim()).map((d) => (d.target === "nouveau" ? `nouveau-${d.uid}` : d.target)));
    return explicit.size;
  }, [docs]);
  const ready = docs.some((d) => d.content.trim().length >= 8);

  const train = async () => {
    setBusy(true);
    setResult(null);
    try {
      const r = await api<Result>("/api/train", {
        method: "POST",
        body: JSON.stringify({
          epochs,
          documents: docs
            .filter((d) => d.content.trim().length >= 8)
            .map((d) => ({
              title: d.title,
              question: d.question || undefined,
              content: d.content,
              target: d.target,
              functionCode: d.functionCode,
              name: d.name || undefined,
              specialty: d.specialty || undefined,
              keywords: d.keywords.split(/[\s,]+/).filter(Boolean),
            })),
        }),
      });
      setResult(r);
      notify(`Session ${r.session.code} validée : ${r.session.modifiedCount} macro-neurone(s) modifié(s), clés mod${String(r.session.modifiedCount).padStart(2, "0")}.`);
      setDocs([emptyDoc(Date.now())]);
      await onChanged();
    } catch (e) {
      notify(e instanceof Error ? e.message : "L'entraînement a échoué.", true);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="space-y-5">
      <header className="animate-rise">
        <Eyebrow>Session validée · descente de gradient · nouvelles clés</Eyebrow>
        <h1 className="mt-2 text-3xl font-semibold tracking-tight sm:text-4xl">Apprenez-lui quelque chose de vrai</h1>
        <p className="mt-3 max-w-3xl text-sm leading-relaxed text-muted">
          Une session peut contenir plusieurs documents. Le système décide d'abord de toutes leurs destinations, parce que le
          suffixe <span className="font-mono text-cream">modNN</span> doit connaître le nombre total de macro-neurones modifiés avant
          d'écrire la moindre clé. Un nouvel expert naît en v00 ; un expert existant monte d'une version, et son ancienne clé
          reste restaurable.
        </p>
      </header>

      <div className="grid items-start gap-5 xl:grid-cols-[1.35fr_1fr]">
        <div className="space-y-4">
          {docs.map((doc, index) => (
            <Panel key={doc.uid} className="p-5">
              <div className="flex items-center justify-between gap-3">
                <p className="font-mono text-xs font-black tracking-wider text-muted">DOCUMENT {String(index + 1).padStart(2, "0")}</p>
                <div className="flex gap-2">
                  {index === 0 && !doc.content && (
                    <button className={`${ghostButton} px-2.5 py-1.5 text-[11px]`} onClick={() => update(doc.uid, EXAMPLE)}>
                      <Sparkles className="h-3.5 w-3.5 text-amber" /> Charger l'exemple des volcans
                    </button>
                  )}
                  <label className={`${ghostButton} cursor-pointer px-2.5 py-1.5 text-[11px]`}>
                    <FileUp className="h-3.5 w-3.5" /> .txt / .md
                    <input
                      type="file"
                      accept=".txt,.md,text/plain"
                      className="hidden"
                      onChange={async (e) => {
                        const file = e.target.files?.[0];
                        if (!file) return;
                        update(doc.uid, { title: doc.title || file.name.replace(/\.[^.]+$/, ""), content: (await file.text()).slice(0, 30000) });
                      }}
                    />
                  </label>
                  {docs.length > 1 && (
                    <button className={`${ghostButton} px-2.5 py-1.5`} onClick={() => setDocs((r) => r.filter((d) => d.uid !== doc.uid))}>
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  )}
                </div>
              </div>

              <div className="mt-4 grid gap-3 sm:grid-cols-2">
                <label>
                  <span className="text-xs font-semibold">Titre ou sujet</span>
                  <input className={`${inputClass} mt-1.5`} value={doc.title} onChange={(e) => update(doc.uid, { title: e.target.value })} placeholder="Les volcans" />
                </label>
                <label>
                  <span className="text-xs font-semibold">Question à laquelle ce texte répond <span className="font-normal text-muted">(optionnel)</span></span>
                  <input className={`${inputClass} mt-1.5`} value={doc.question} onChange={(e) => update(doc.uid, { question: e.target.value })} placeholder="Comment naît un volcan ?" />
                </label>
              </div>
              <label className="mt-3 block">
                <span className="flex justify-between text-xs font-semibold">
                  Texte à apprendre
                  <span className="font-mono font-normal text-muted">{fmt(doc.content.length)} caractères</span>
                </span>
                <textarea
                  className={`${inputClass} mt-1.5 font-serif text-base leading-relaxed`}
                  rows={7}
                  value={doc.content}
                  onChange={(e) => update(doc.uid, { content: e.target.value })}
                  placeholder="Écrivez comme vous aimeriez que le modèle réponde. Un petit modèle apprend surtout la forme de ce qu'on lui montre : des phrases claires et complètes valent mieux qu'une liste de mots."
                />
              </label>

              <div className="mt-4">
                <span className="text-xs font-semibold">Destination du document</span>
                <div className="mt-1.5 grid gap-2 sm:grid-cols-3">
                  {[
                    { id: "auto", title: "Le routeur choisit", hint: "Le centroïde le plus proche reçoit le document" },
                    { id: "existant", title: "Un expert existant", hint: "Il monte d'une version" },
                    { id: "nouveau", title: "Un nouvel expert", hint: "Nouvelle identité, naissance en v00" },
                  ].map((option) => {
                    const active = option.id === "existant" ? doc.target !== "auto" && doc.target !== "nouveau" : doc.target === option.id;
                    return (
                      <button
                        key={option.id}
                        onClick={() => update(doc.uid, { target: option.id === "existant" ? data.experts[0]?.stableId ?? "auto" : option.id })}
                        className={`rounded-xl border p-3 text-left transition ${active ? "border-lime/60 bg-lime/[0.07]" : "border-line bg-black/20 hover:border-cream/25"}`}
                      >
                        <span className="block text-xs font-bold">{option.title}</span>
                        <span className="mt-0.5 block text-[11px] leading-snug text-muted">{option.hint}</span>
                      </button>
                    );
                  })}
                </div>
              </div>

              {doc.target !== "auto" && doc.target !== "nouveau" && (
                <select className={`${inputClass} mt-3`} value={doc.target} onChange={(e) => update(doc.uid, { target: e.target.value })}>
                  {data.experts.map((e) => (
                    <option key={e.stableId} value={e.stableId}>{e.currentKey} · {e.name}</option>
                  ))}
                </select>
              )}
              {doc.target === "nouveau" && (
                <div className="mt-3 grid gap-3 rounded-2xl border border-amber/30 bg-amber/[0.05] p-4 sm:grid-cols-2">
                  <label>
                    <span className="text-xs font-semibold">Fonction</span>
                    <select className={`${inputClass} mt-1.5`} value={doc.functionCode} onChange={(e) => update(doc.uid, { functionCode: e.target.value })}>
                      {Object.entries(FUNCTION_META).map(([code, meta]) => (
                        <option key={code} value={code}>{code} · {meta.label}</option>
                      ))}
                    </select>
                  </label>
                  <label>
                    <span className="text-xs font-semibold">Nom de l'expert</span>
                    <input className={`${inputClass} mt-1.5`} value={doc.name} onChange={(e) => update(doc.uid, { name: e.target.value })} placeholder="Volcans et tectonique" />
                  </label>
                  <label>
                    <span className="text-xs font-semibold">Spécialité</span>
                    <input className={`${inputClass} mt-1.5`} value={doc.specialty} onChange={(e) => update(doc.uid, { specialty: e.target.value })} placeholder="Ce qu'il sait faire, en une phrase" />
                  </label>
                  <label>
                    <span className="text-xs font-semibold">Mots de son identité</span>
                    <input className={`${inputClass} mt-1.5`} value={doc.keywords} onChange={(e) => update(doc.uid, { keywords: e.target.value })} placeholder="volcan magma lave éruption" />
                  </label>
                  <p className="text-[11px] leading-relaxed text-muted sm:col-span-2">
                    Ces mots pèsent lourd dans son centroïde : c'est eux que le routeur reconnaîtra. Les mots du document
                    s'y ajouteront à chaque session.
                  </p>
                </div>
              )}
            </Panel>
          ))}

          <div className="flex flex-wrap items-center gap-2.5">
            <button className={ghostButton} onClick={() => setDocs((r) => [...r, emptyDoc(Date.now() + r.length)])}>
              <Plus className="h-4 w-4" /> Ajouter un document à la même session
            </button>
            <span className="text-xs text-muted">
              {targets > 0 ? `Environ ${targets} destination(s) : les clés porteront probablement mod${String(Math.max(1, targets)).padStart(2, "0")}.` : "Plusieurs experts modifiés, un seul modNN partagé."}
            </span>
          </div>

          <Panel className="flex flex-col gap-4 p-5 sm:flex-row sm:items-center">
            <div className="flex-1">
              <Slider
                label="Époques d'entraînement"
                value={epochs}
                display={`${epochs}`}
                min={1}
                max={12}
                hint="Chaque époque relit la session entière, dans un ordre mélangé. Au-delà de huit, le modèle récite plus qu'il ne comprend."
                onChange={setEpochs}
              />
            </div>
            <button className={`${primaryButton} shrink-0 px-5 py-3`} disabled={!ready || busy} onClick={() => void train()}>
              {busy ? <Spinner label="Rétropropagation en cours…" /> : <><GraduationCap className="h-4.5 w-4.5" /> Valider la session {`B${String(data.model.sessionCounter + 1).padStart(4, "0")}`}</>}
            </button>
          </Panel>

          {result && (
            <Panel className="border-lime/40 p-5">
              <Eyebrow>Session {result.session.code} terminée</Eyebrow>
              <h2 className="mt-1.5 text-xl font-semibold">
                {result.session.modifiedCount} macro-neurone(s) modifié(s), {fmt(result.session.tokens)} jetons appris
              </h2>
              <p className="mt-1 text-xs text-muted">
                Perte moyenne {dec(result.session.lossBefore, 3)} → <strong className="text-lime">{dec(result.session.lossAfter, 3)}</strong> ·
                vocabulaire {fmt(result.vocabulary)} jetons · le réseau principal a aussi appris la session, à mi-dose.
              </p>
              <div className="mt-4 space-y-2.5">
                {result.details.map((d) => (
                  <button key={d.stableId} onClick={() => onOpenExpert(d.stableId)} className="w-full rounded-xl border border-line bg-black/25 p-4 text-left transition hover:border-lime/50">
                    <span className="flex flex-wrap items-center justify-between gap-2">
                      <strong>{d.stableId} · {d.name} {d.isNew && <span className="text-amber">· nouvel expert</span>}</strong>
                      <span className="font-mono text-xs font-black text-lime">{d.key}</span>
                    </span>
                    {d.previousKey && <span className="mt-0.5 block font-mono text-[10px] text-muted line-through">{d.previousKey}</span>}
                    {d.routing && <span className="mt-1 block text-[11px] text-muted">Le routeur l'a choisi tout seul, avec un score de {dec(d.routing.score, 3)}.</span>}
                    <span className="mt-3 grid grid-cols-[76px_1fr_64px] items-center gap-2 text-[11px]">
                      <span className="text-muted">perte avant</span><Bar value={d.lossFirst / 3} color="#ff8a3d" /><span className="text-right font-mono">{dec(d.lossFirst, 3)}</span>
                      <span className="text-muted">perte après</span><Bar value={d.lossLast / 3} /><span className="text-right font-mono text-lime">{dec(d.lossLast, 3)}</span>
                    </span>
                    <span className="mt-2 block font-mono text-[10px] text-muted">
                      {fmt(d.updates)} mises à jour de synapses · {fmt(d.activeMicro)} µ-neurones actifs · {fmt(d.synapses)} synapses
                    </span>
                  </button>
                ))}
              </div>
              <p className="mt-3 text-xs text-muted">Posez maintenant une question sur ce sujet dans l'inférence : le routage et les poids ont changé pour de vrai.</p>
            </Panel>
          )}
        </div>

        <div className="space-y-5">
          <Panel className="p-5">
            <Eyebrow>Ce que l'entraînement fait exactement</Eyebrow>
            <ol className="mt-4 space-y-3.5 text-sm leading-relaxed">
              {[
                ["1", "Destinations d'abord", "Le routeur place les documents automatiques, les nouveaux experts reçoivent leur identité, puis on compte les macro-neurones distincts."],
                ["2", "Prédire chaque jeton", "Les traits du contexte sont hachés vers des micro-neurones ; leur activation tanh produit des logits sur le vocabulaire en lice."],
                ["3", "Mesurer puis corriger", "Une softmax échantillonnée compare la prédiction au bon jeton et aux confusions les plus dures. Le gradient ajuste les synapses, puis remonte à travers tanh vers le gain et le biais."],
                ["4", "Reconnaissance", "Le centroïde de l'expert bouge vers le document et ses mots entrent dans l'identité. Le routeur garde l'identifiant stable."],
                ["5", "Version et mémoire", "Les poids, le centroïde et le document partent en base sous la nouvelle clé. L'ancienne version reste là, intacte."],
              ].map(([n, title, body]) => (
                <li key={n} className="flex gap-3">
                  <span className="flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-lime font-mono text-[11px] font-black text-[#141a08]">{n}</span>
                  <span><strong className="block text-[13px]">{title}</strong><span className="text-xs text-muted">{body}</span></span>
                </li>
              ))}
            </ol>
          </Panel>

          <Panel className="p-5">
            <Eyebrow>Sessions en mémoire longue</Eyebrow>
            <div className="mt-3 max-h-[520px] space-y-2 overflow-y-auto pr-1">
              {data.sessions.map((s) => (
                <article key={s.id} className="rounded-xl border border-line bg-black/20 p-3.5">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-mono text-xs font-black text-cyan">{s.code}</span>
                    <span className="rounded-full bg-white/[0.06] px-2 py-0.5 text-[10px] font-bold">{s.kind}</span>
                    <span className="text-[10px] text-muted">{date(s.createdAt)}</span>
                  </div>
                  <p className="mt-1.5 text-xs leading-relaxed text-cream/80">
                    {s.modifiedCount} expert(s) · {s.epochs} époques · {fmt(s.tokens)} jetons
                    {s.lossBefore ? <> · perte {dec(s.lossBefore, 3)} → {dec(s.lossAfter, 3)}</> : null}
                  </p>
                  {s.note && <p className="mt-1 text-[11px] leading-snug text-muted">{s.note}</p>}
                  <p className="mt-2 flex flex-wrap gap-1">
                    {s.keys.slice(0, 6).map((k) => <span key={k} className="rounded-md bg-white/[0.05] px-1.5 py-0.5 font-mono text-[9px] text-amber">{k}</span>)}
                    {s.keys.length > 6 && <span className="px-1 font-mono text-[9px] text-muted">+{s.keys.length - 6} clés</span>}
                  </p>
                </article>
              ))}
            </div>
          </Panel>
        </div>
      </div>
    </div>
  );
}
