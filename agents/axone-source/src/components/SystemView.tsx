"use client";

import { useState } from "react";
import { ArrowDown, Database, Download, RotateCcw, ShieldAlert } from "lucide-react";
import { FUNCTION_META, api, dec, fmt, pct, type AppState } from "./types";
import { Eyebrow, Panel, Stat, ghostButton } from "./ui";

export default function SystemView({ data, notify }: { data: AppState; notify: (m: string, e?: boolean) => void }) {
  const [confirm, setConfirm] = useState("");
  const [busy, setBusy] = useState(false);
  const totalMicro = data.experts.reduce((n, e) => n + e.activeMicro, 0);
  const totalSynapses = data.experts.reduce((n, e) => n + e.synapses, 0);

  const flow = [
    ["Entrée textuelle", "Ce que vous écrivez, jusqu'à 400 jetons de signal.", "#63d8e8"],
    ["Encodeur du signal", "Moyenne pondérée des jetons et de leurs bigrammes, 256 dimensions, racines légères pour que « trous noirs » rencontre « trou noir ».", "#63d8e8"],
    ["Couche de sélection", "Cinq familles comparées par leur meilleur membre et la moyenne de leurs trois premiers. Un premier macro-neurone en sort.", "#63d8e8"],
    ["Couche de reconnaissance", "Le signal rencontre les identités stables et leurs centroïdes appris. L'expert reconnu sert d'ancre au voisinage.", "#f2c14e"],
    ["Réseau local", "Jusqu'à 50 voisins, proches du signal et de l'ancre. Chacun reçoit un score et une probabilité, sans qu'aucun micro-neurone ne tourne.", "#f2c14e"],
    ["Expert(s) sélectionné(s)", "Un seul quand le signal est net, jusqu'à trois quand il hésite, le généraliste quand personne n'est fiable.", "#c8f169"],
    ["Réseau principal", "Il combine son propre jugement, l'interface de l'expert et les micro-neurones de l'expert, puis échantillonne le jeton suivant.", "#c8f169"],
    ["Évaluation et retour", "Perplexité, diversité, latence et usages sont enregistrés. Vos retours déplacent ensuite les scores du routeur, et parfois les poids eux-mêmes.", "#ff7a9e"],
  ];

  return (
    <div className="space-y-5">
      <header className="animate-rise">
        <Eyebrow>Système · ce qui est réel, ce qui est petit</Eyebrow>
        <h1 className="mt-2 max-w-4xl text-3xl leading-tight font-semibold tracking-tight sm:text-4xl">
          Un vrai modèle, à une échelle honnête
        </h1>
        <p className="mt-3 max-w-3xl text-sm leading-relaxed text-muted">
          Rien ici ne joue la comédie du calcul : les réponses sortent de poids appris par descente de gradient, les paquets
          mesurent la machine, et la mémoire longue est une base PostgreSQL. En revanche, ce modèle est minuscule à côté d'un
          grand modèle de langage. Il faut savoir les deux choses à la fois.
        </p>
      </header>

      <Panel className="grid gap-5 p-5 sm:grid-cols-2 xl:grid-cols-4">
        <Stat label="Macro-neurones" value={fmt(data.experts.length)} hint={Object.entries(FUNCTION_META).map(([c, m]) => `${c} ${data.experts.filter((e) => e.functionCode === c).length} ${m.label.toLowerCase()}`).join(" · ")} />
        <Stat label="Micro-neurones matérialisés" value={fmt(totalMicro + data.model.mainActiveMicro)} hint={`dont ${fmt(data.model.mainActiveMicro)} pour le réseau principal`} accent="#c8f169" />
        <Stat label="Synapses en base" value={fmt(totalSynapses + data.model.mainSynapses)} hint="Chacune est un flottant que vous pouvez exporter" />
        <Stat label="Vocabulaire" value={fmt(data.model.vocabulary)} hint={`${fmt(data.model.mainTrainedTokens)} jetons vus par le principal · révision ${data.model.revision}`} />
      </Panel>

      <div className="grid items-start gap-5 xl:grid-cols-[1fr_1.2fr]">
        <Panel className="p-5">
          <Eyebrow>Parcours d'une entrée</Eyebrow>
          <ol className="mt-4">
            {flow.map(([title, body, color], i) => (
              <li key={title}>
                <div className="rounded-xl border border-line bg-black/20 p-3.5" style={{ borderLeft: `3px solid ${color}` }}>
                  <p className="flex items-baseline gap-2 text-sm font-bold">
                    <span className="font-mono text-[10px]" style={{ color }}>{String(i + 1).padStart(2, "0")}</span>{title}
                  </p>
                  <p className="mt-1 text-xs leading-relaxed text-muted">{body}</p>
                </div>
                {i < flow.length - 1 && <ArrowDown className="mx-auto my-1 h-3.5 w-3.5 text-muted/60" />}
              </li>
            ))}
          </ol>
          <p className="mt-4 rounded-xl bg-black/25 p-3.5 text-xs leading-relaxed text-muted">
            L'ordonnanceur traverse tout ce parcours : chaque étape est une ou plusieurs unités de travail en mémoire longue,
            et les paquets ne franchissent jamais une barrière de phase.
          </p>
        </Panel>

        <div className="space-y-5">
          <Panel className="p-5">
            <Eyebrow>Les micro-neurones, sans tricher avec les chiffres</Eyebrow>
            <h2 className="mt-2 text-lg font-semibold">1 000 000 d'adresses par expert, quelques milliers de poids réels</h2>
            <div className="mt-3 space-y-3 text-sm leading-relaxed text-cream/85">
              <p>
                Chaque macro-neurone possède un million d'adresses de micro-neurones. Un trait du contexte — un trigramme, le
                croisement entre un mot du signal et le dernier jeton, un suffixe — est haché vers l'une de ces adresses.
                L'entraînement matérialise les adresses qu'il touche ; les autres ont des poids nuls, donc aucun effet, et il
                serait absurde de les stocker.
              </p>
              <p className="text-muted">
                Ce n'est pas un million de neurones denses en mémoire vive, et cette page ne prétendra pas le contraire. C'est un
                réseau épars, la même famille de technique que les grands modèles à experts utilisent pour ne pas payer tout le
                calcul à chaque entrée. Aujourd'hui, {pct((totalMicro / Math.max(1, data.experts.length)) / data.model.expertCapacity, 2)} des
                adresses d'un expert moyen portent des poids, et un jeton n'en active qu'une trentaine.
              </p>
            </div>
            <div className="mt-4 overflow-x-auto rounded-2xl border border-line bg-black/35 p-4 font-mono text-[11px] leading-relaxed text-cream/85">
              <p><span className="text-cyan">adresse</span> = hachage(trait du contexte) mod 1 000 000</p>
              <p><span className="text-cyan">activation</span> = tanh(gain × x + biais)</p>
              <p><span className="text-cyan">logit</span> = 0,50 × principal + 1,08 × Σ experts pondérés − pénalités de répétition</p>
              <p><span className="text-cyan">perte</span> = −log p(bon jeton | bon jeton + confusions dures + négatifs)</p>
              <p><span className="text-cyan">synapse</span> ← synapse − η × (p − y) × activation</p>
              <p><span className="text-cyan">gain, biais</span> ← rétropropagation à travers tanh</p>
              <p><span className="text-cyan">score routeur</span> = 0,62 cosinus + 0,38 identité + passé + confiance − latence − charge</p>
            </div>
          </Panel>

          <Panel className="p-5">
            <div className="flex items-center justify-between gap-3">
              <div>
                <Eyebrow>Mémoire longue · PostgreSQL</Eyebrow>
                <p className="mt-1 text-sm font-semibold">Ce qui survit à un redémarrage complet</p>
              </div>
              <Database className="h-5 w-5 text-amber" />
            </div>
            <dl className="mt-4 divide-y divide-line text-sm">
              {[
                ["model_state", "Vocabulaire, poids épars du réseau principal, compteurs de sessions et profil de débit de l'ordonnanceur."],
                ["experts", "Identité stable, clé active, centroïde appris, micro-neurones et statistiques de routage."],
                ["expert_versions", "Toutes les anciennes clés avec leurs poids. Une restauration crée une version de plus, elle n'efface rien."],
                ["work_units", "Le cœur du découpage : chaque unité d'inférence, son état, son résultat et le paquet qui l'a calculée."],
                ["compute_packets", "Budget, calcul réel, pause, puissance mesurée et raison de la taille de chaque paquet."],
                ["inference_jobs", "Signal, routage, jetons déjà générés et état exact du générateur aléatoire."],
                ["documents · training_sessions", "Ce que vous lui avez appris, et la session qui l'a transformé en poids."],
              ].map(([table, body]) => (
                <div key={table} className="grid gap-1 py-2.5 sm:grid-cols-[190px_1fr]">
                  <dt className="font-mono text-xs font-bold text-amber">{table}</dt>
                  <dd className="text-xs leading-relaxed text-muted">{body}</dd>
                </div>
              ))}
            </dl>
            <p className="mt-3 text-xs leading-relaxed text-muted">
              La mémoire de travail, elle, ne garde que le réseau principal et les experts récemment utilisés. On peut la perdre
              sans rien perdre d'autre : les poids reviennent de la base au paquet suivant.
            </p>
          </Panel>

          <Panel className="border-rose/30 p-5">
            <div className="flex gap-3">
              <ShieldAlert className="mt-0.5 h-5 w-5 shrink-0 text-rose" />
              <div>
                <Eyebrow>Limites qu'il vaut mieux connaître</Eyebrow>
                <ul className="mt-2.5 list-disc space-y-1.5 pl-4 text-sm leading-relaxed text-cream/85">
                  <li>Le corpus de départ tient en quelques dizaines de milliers de jetons. Hors de ce qu'il a lu, le modèle produit du français plausible plutôt que des faits.</li>
                  <li>Il n'a aucun accès à internet et aucune notion de vérité : une confiance de {pct(0.97)} veut dire « ce jeton ressemble à mon entraînement », pas « c'est vrai ».</li>
                  <li>Le routeur peut se tromper, surtout sur les questions courtes ou ambiguës. C'est précisément pour cela que le signal incertain active plusieurs experts.</li>
                  <li>L'entraînement reste synchrone et plafonné à 90 000 caractères par session. Seule l'inférence passe par l'ordonnanceur de paquets.</li>
                </ul>
              </div>
            </div>
          </Panel>

          <Panel className="p-5">
            <Eyebrow>Exporter ou repartir de zéro</Eyebrow>
            <div className="mt-3 flex flex-wrap items-center gap-2.5">
              <a href="/api/export" className={ghostButton}>
                <Download className="h-4 w-4" /> Télécharger tous les poids (JSON)
              </a>
              <span className="text-xs text-muted">Vocabulaire, réseau principal, centroïdes et synapses de chaque expert.</span>
            </div>
            <div className="mt-5 border-t border-line pt-4">
              <p className="text-xs leading-relaxed text-muted">
                Réinitialiser efface les poids, les versions, vos documents et la file, puis réentraîne le corpus initial au
                prochain chargement (comptez une vingtaine de secondes, c'est un vrai entraînement). Tapez
                <span className="font-mono text-cream"> REINITIALISER </span> pour confirmer.
              </p>
              <div className="mt-2.5 flex flex-wrap gap-2">
                <input
                  value={confirm}
                  onChange={(e) => setConfirm(e.target.value)}
                  className="rounded-xl border border-line bg-black/25 px-3 py-2.5 font-mono text-sm outline-none focus:border-rose/60"
                  placeholder="REINITIALISER"
                />
                <button
                  className={`${ghostButton} border-rose/40 text-rose`}
                  disabled={confirm !== "REINITIALISER" || busy}
                  onClick={async () => {
                    setBusy(true);
                    try {
                      await api("/api/reset", { method: "POST", body: JSON.stringify({ confirm }) });
                      notify("Mémoire longue effacée. Le réentraînement commence au rechargement.");
                      window.setTimeout(() => window.location.reload(), 700);
                    } catch (e) {
                      notify(e instanceof Error ? e.message : "Réinitialisation impossible.", true);
                      setBusy(false);
                    }
                  }}
                >
                  <RotateCcw className="h-4 w-4" /> Réinitialiser le modèle
                </button>
              </div>
              <p className="mt-3 font-mono text-[10px] text-muted">
                perte du principal {dec(data.model.mainLoss, 3)} · {fmt(data.model.sessionCounter)} session(s) · plongements de {data.model.embeddingDim} dimensions
              </p>
            </div>
          </Panel>
        </div>
      </div>
    </div>
  );
}
