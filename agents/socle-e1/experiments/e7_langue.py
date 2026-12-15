"""E7 — P.U.L.S.E. apprend-il à parler français ?

Protocole, sur les mêmes octets et le même découpage pour tout le monde :

1. corpus : trois livres du domaine public (Voltaire, Jules Verne), nettoyés,
   90 % entraînement / 10 % validation, 33 octets observés ;
2. références : uniforme, 3-gramme de caractères, GRU de ~124 k paramètres ;
3. modèle : P.U.L.S.E. de ~125 k paramètres (octets bruts, sans tête de copie) ;
4. mesures sur la validation : bits par caractère, mots dans le dictionnaire,
   trigrammes présents dans le corpus, longueur avant la première faute ;
5. échantillons bruts à température 0,7 et 0,2, plus 30 échantillons pour la
   vérification manuelle du niveau B ;
6. courbe d'échelle sur quatre tailles, puis projection chiffrée.

Le script écrit ``results/e7_langue.csv``, ``results/e7_echelle.csv``,
``results/e7_projection.csv`` et ``results/echantillons/``.  Les étapes sont
séparables (``--stage``) et les entraînements reprennent depuis leur point de
contrôle (``--resume``).

Usage::

    python experiments/e7_langue.py --stage all --max-minutes 15
    python experiments/e7_langue.py --stage scaling --scale-steps 800
    python experiments/e7_langue.py --stage main --resume
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pulse import corpus as corpus_mod  # noqa: E402
from pulse import langue  # noqa: E402

FIELDS = ["model", "params", "metric", "value", "steps", "tokens", "seconds", "notes"]
SCALE_FIELDS = [
    "d_model", "params", "steps", "tokens", "train_loss", "val_loss", "val_bpc",
    "seconds", "tokens_per_s",
]
PROJECTION_FIELDS = [
    "target", "target_bpc", "params", "tokens", "hours_cpu", "assumption",
]


def _upsert(path: Path, rows: list[dict], key: tuple[str, ...], fields: list[str]) -> None:
    """Merge new rows into an existing CSV, replacing rows with the same key."""
    existing: list[dict] = []
    if path.exists():
        with path.open(newline="", encoding="utf-8") as fh:
            existing = list(csv.DictReader(fh))
    merged: list[dict] = []
    for row in existing:
        if tuple(row.get(k, "") for k in key) in {
            tuple(str(r.get(k, "")) for k in key) for r in rows
        }:
            continue
        merged.append(row)
    merged.extend({k: r.get(k, "") for k in fields} for r in rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(merged)


def _row(model: str, params: int, metric: str, value: float, *, steps: int = 0,
         tokens: int = 0, seconds: float = 0.0, notes: str = "") -> dict:
    return {
        "model": model,
        "params": int(params),
        "metric": metric,
        "value": f"{float(value):.6f}" if math.isfinite(float(value)) else "nan",
        "steps": int(steps),
        "tokens": int(tokens),
        "seconds": f"{float(seconds):.2f}",
        "notes": notes,
    }


def _allowed_text() -> list[int]:
    return [ord(c) for c in corpus_mod.ALPHABET]


def _save_samples(directory: Path, prefix: str, samples: list[str]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for i, sample in enumerate(samples, 1):
        (directory / f"{prefix}_{i:02d}.txt").write_text(sample + "\n", encoding="utf-8")


def _metrics_for(samples: list[str], dictionary, trigrams) -> dict:
    return langue.sample_metrics(samples, dictionary, trigrams)


def _add_sample_rows(rows: list[dict], model: str, params: int, samples: list[str],
                     dictionary, trigrams, *, temperature: float,
                     steps: int = 0) -> None:
    metrics = _metrics_for(samples, dictionary, trigrams)
    tag = f"@{temperature:.1f}"
    for key in ("word_validity", "trigram_hit_rate", "no_fault_rate", "sentence_rate",
                "mean_words"):
        rows.append(_row(model, params, f"{key}{tag}", metrics[key], steps=steps))
    rows.append(_row(model, params, f"first_fault_chars{tag}", metrics["mean_chars"],
                     steps=steps))
    rows.append(_row(model, params, f"first_fault_median{tag}", metrics["median_chars"],
                     steps=steps))
    rows.append(_row(model, params, f"words{tag}", metrics["words"], steps=steps))
    rows.append(_row(model, params, f"trigrams{tag}", metrics["trigrams"], steps=steps))


def run_baselines(
    corpus: corpus_mod.Corpus,
    cfg: langue.LangueConfig,
    out: Path,
    dictionary,
    trigrams,
    *,
    train_gru_baseline: bool = True,
) -> tuple[list[dict], langue.CharNgram, dict]:
    """Uniforme, 3-gramme, puis GRU de taille comparable.

    The primary 3-gramme number is measured on the **same 32 windows** as
    P.U.L.S.E. and the GRU.  The full-validation number is kept separately.
    """
    rows: list[dict] = []

    uniform = langue.UniformByte(corpus.train_bytes)
    bpc = uniform.evaluate(corpus.val_bytes)
    rows.append(_row("uniform", 0, "val_bpc", bpc,
                     notes=f"uniforme sur {len(uniform.alphabet)} octets observés"))

    started = time.time()
    ngram = langue.CharNgram(order=3, alpha=0.5).fit(corpus.train_bytes)
    sequences = langue.validation_sequences(corpus, cfg)
    bpc_windows = ngram.bits_per_char_windows(sequences)
    bpc_full = ngram.bits_per_char(corpus.val_bytes)
    elapsed = time.time() - started
    rows.append(_row("ngram3", ngram.entries, "val_bpc", bpc_windows,
                     seconds=elapsed,
                     notes=f"32 fenêtres, mêmes que P.U.L.S.E. et le GRU ; ordre 3, add-0.5, {ngram.entries} contextes"))
    rows.append(_row("ngram3", ngram.entries, "val_bpc_full", bpc_full,
                     seconds=elapsed,
                     notes="validation complète (146 963 octets)"))

    if not train_gru_baseline:
        return rows, ngram, {"gru": None, "samples": []}

    started = time.time()
    gru = langue.train_gru(corpus, cfg)
    gru_tokens = int(gru["step"] * cfg.batch_size * cfg.seq_len)
    rows.append(_row("gru", gru["params"], "val_bpc", gru["final"]["val_bpc"],
                     steps=gru["step"], tokens=gru_tokens, seconds=gru["seconds"],
                     notes="mêmes lots, budget de 4 000 pas ; P.U.L.S.E. s'arrête au temps"))
    rows.append(_row("gru", gru["params"], "val_loss", gru["final"]["val_loss"],
                     steps=gru["step"], tokens=gru_tokens, seconds=gru["seconds"],
                     notes="perte de validation"))
    samples = langue.sample_texts(
        gru["model"], ["il "] * 10, 140, temperature=0.7, seed=207,
        allowed_bytes=_allowed_text(),
    )
    _save_samples(out / "echantillons", "gru_T0.7", samples)
    _add_sample_rows(rows, "gru", gru["params"], samples, dictionary, trigrams,
                     temperature=0.7, steps=gru["step"])
    return rows, ngram, {"gru": gru, "samples": samples}


def run_scaling(
    corpus: corpus_mod.Corpus,
    base_cfg: langue.LangueConfig,
    out: Path,
    sizes: list[int],
    steps: int,
    minutes: float,
) -> tuple[list[dict], dict]:
    """Train P.U.L.S.E. at four sizes, same data and same step budget."""
    rows: list[dict] = []
    for d_model in sizes:
        cfg = replace(
            base_cfg, d_model=int(d_model), max_steps=int(steps),
            max_seconds=float(minutes) * 60.0, eval_every=max(1, steps // 6),
            checkpoint_every=max(1, steps // 3), sample_every=10**9,
        )
        run_dir = out / f"e7_scale_d{d_model}"
        print(f"\n--- échelle d_model={d_model} ({steps} pas) ---", flush=True)
        result = langue.train(corpus, cfg, run_dir, verbose=True)
        final = langue.evaluate(result["model"], corpus, cfg)
        last = result["rows"][-1] if result["rows"] else {}
        tokens = int(last.get("tokens_seen", 0))
        seconds = float(result["elapsed"])
        row = {
            "d_model": int(d_model),
            "params": int(result["params"]),
            "steps": int(result["step"]),
            "tokens": tokens,
            "train_loss": f"{float(last.get('train_loss', float('nan'))):.6f}",
            "val_loss": f"{final['val_loss']:.6f}",
            "val_bpc": f"{final['val_bpc']:.6f}",
            "seconds": f"{seconds:.2f}",
            "tokens_per_s": f"{tokens / seconds:.1f}" if seconds > 0 else "0",
        }
        rows.append(row)
        _upsert(out / "e7_echelle.csv", rows, ("d_model",), SCALE_FIELDS)
    return rows, fit_power_law(rows)


def fit_power_law(scale_rows: list[dict]) -> dict:
    """Fit ``log bpc = intercept + slope * log params`` on the measured sizes."""
    pts = [(float(r["params"]), float(r["val_bpc"])) for r in scale_rows]
    pts = [(p, b) for p, b in pts if p > 0 and b > 0 and math.isfinite(b)]
    if len(pts) < 2:
        return {"ok": False, "reason": "need at least two points", "n": len(pts)}
    x = np.log(np.array([p for p, _ in pts], dtype=float))
    y = np.log(np.array([b for _, b in pts], dtype=float))
    slope, intercept = np.polyfit(x, y, 1)
    pred = slope * x + intercept
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return {
        "ok": bool(slope < 0),
        "n": len(pts),
        "slope": float(slope),
        "intercept": float(intercept),
        "r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0,
        "a": float(math.exp(intercept)),
        "alpha": float(-slope),
        "min_bpc": float(min(b for _, b in pts)),
        "max_params": float(max(p for p, _ in pts)),
    }


def project(fit: dict, scale_rows: list[dict], target_bpc: float,
            *, tokens_per_param: float = 20.0) -> dict:
    """Params and CPU hours to reach ``target_bpc`` under the measured return.

    The parameter count comes from the fitted curve.  The CPU hours assume
    ``tokens_per_param`` tokens of training and a throughput that falls as the
    inverse of the parameter count (measured on the largest run).  This is a
    projection, not a measurement; the assumptions are written in the CSV and
    in ``docs/LANGUE.md``.
    """
    if not fit.get("ok"):
        return {"ok": False, "reason": "the measured curve does not improve with size"}
    params = math.exp((math.log(target_bpc) - fit["intercept"]) / fit["slope"])
    ref = max(scale_rows, key=lambda r: float(r["params"]))
    ref_params = float(ref["params"])
    ref_tps = float(ref["tokens_per_s"])
    tokens = tokens_per_param * params
    hours = tokens / (ref_tps * (ref_params / params)) / 3600.0 if params > 0 else float("inf")
    return {
        "ok": True,
        "target_bpc": float(target_bpc),
        "params": params,
        "tokens": tokens,
        "hours_cpu": hours,
        "ref_params": ref_params,
        "ref_tokens_per_s": ref_tps,
        "tokens_per_param": tokens_per_param,
    }


def run_main(
    corpus: corpus_mod.Corpus,
    cfg: langue.LangueConfig,
    out: Path,
    dictionary,
    trigrams,
    *,
    resume: bool,
) -> list[dict]:
    """Train the delivered P.U.L.S.E. language model, then measure and sample."""
    rows: list[dict] = []
    sample_dir = out / "echantillons"
    sample_dir.mkdir(parents=True, exist_ok=True)
    journal = sample_dir / "journal.txt"
    if not resume or not journal.exists():
        journal.write_text("", encoding="utf-8")

    def on_eval(step: int, model, row: dict) -> None:
        if step == 0 or step % cfg.sample_every != 0:
            return
        sample = langue.sample_texts(
            model, "il ", cfg.sample_chars, temperature=cfg.temperature,
            seed=10_000 + step, allowed_bytes=_allowed_text(),
        )[0]
        with journal.open("a", encoding="utf-8") as fh:
            fh.write(f"step={step} bpc={float(row['val_bpc']):.4f}\n{sample}\n\n")

    print(f"\n--- P.U.L.S.E. {cfg.d_model} ({cfg.max_steps} pas max) ---", flush=True)
    result = langue.train(
        corpus, cfg, out / "e7_run", resume=resume, on_eval=on_eval, verbose=True
    )
    model = result["model"]
    params = int(result["params"])
    final = langue.evaluate(model, corpus, cfg)
    full = langue.evaluate(model, corpus, cfg, max_batches=10**9)

    rows.append(_row("pulse", params, "val_bpc", final["val_bpc"],
                     steps=result["step"], tokens=result["rows"][-1]["tokens_seen"]
                     if result["rows"] else 0,
                     seconds=result["elapsed"], notes="modèle livré"))
    rows.append(_row("pulse", params, "params", params,
                     steps=result["step"], notes="sans tête de copie, sans encodeur d'octets"))
    rows.append(_row("pulse", params, "steps", result["step"],
                     steps=result["step"], notes=result["stop_reason"]))
    rows.append(_row("pulse", params, "train_loss",
                     float(result["rows"][-1]["train_loss"]) if result["rows"] else float("nan"),
                     steps=result["step"]))
    rows.append(_row("pulse", params, "val_loss", final["val_loss"],
                     steps=result["step"]))
    rows.append(_row("pulse", params, "val_bpc_full", full["val_bpc"],
                     steps=result["step"],
                     tokens=result["rows"][-1]["tokens_seen"] if result["rows"] else 0,
                     seconds=result["elapsed"], notes="validation complète"))

    for temperature in (0.7, 0.2):
        samples = langue.sample_texts(
            model, ["il "] * 10, 140, temperature=temperature,
            seed=int(temperature * 1000) + 7, allowed_bytes=_allowed_text(),
        )
        _save_samples(sample_dir, f"pulse_T{temperature:.1f}", samples)
        _add_sample_rows(rows, "pulse", params, samples, dictionary, trigrams,
                         temperature=temperature, steps=result["step"])

    # Thirty samples for the manual level-B check: three batches of ten.
    hand: list[str] = []
    for batch in range(3):
        hand.extend(langue.sample_texts(
            model, ["il "] * 10, 120, temperature=0.7,
            seed=90_000 + batch, allowed_bytes=_allowed_text(),
        ))
    (sample_dir / "niveau_b_30.txt").write_text(
        "\n".join(f"{i:02d}. {s}" for i, s in enumerate(hand, 1)) + "\n",
        encoding="utf-8",
    )
    return rows


def run_eval(
    corpus: corpus_mod.Corpus, cfg: langue.LangueConfig, out: Path
) -> list[dict]:
    """Re-evaluate the saved checkpoint on the 32 windows and on all validation."""
    checkpoint = out / "e7_run" / "checkpoint.pt"
    if not checkpoint.exists():
        raise FileNotFoundError(f"missing checkpoint: {checkpoint}")
    model = langue.build_model(cfg)
    payload = langue.load_checkpoint(checkpoint, model)
    windows = langue.evaluate(model, corpus, cfg)
    full = langue.evaluate(model, corpus, cfg, max_batches=10**9)
    params = int(payload.get("params", model.num_parameters()))
    step = int(payload.get("step", 0))
    tokens = int(payload.get("tokens_seen", 0))
    elapsed = float(payload.get("elapsed", 0.0))
    return [
        _row("pulse", params, "val_bpc", windows["val_bpc"], steps=step,
             tokens=tokens, seconds=elapsed, notes="32 fenêtres (recalcul)"),
        _row("pulse", params, "val_bpc_full", full["val_bpc"], steps=step,
             tokens=tokens, seconds=elapsed, notes="validation complète"),
    ]


def write_projection(out: Path, fit: dict, scale_rows: list[dict]) -> list[dict]:
    rows: list[dict] = []
    if not fit.get("ok"):
        return rows
    targets = [("B (indice bpc<=1.5)", 1.5), ("C (indice bpc<=1.0)", 1.0)]
    for label, target in targets:
        projection = project(fit, scale_rows, target)
        if not projection.get("ok"):
            continue
        rows.append({
            "target": label,
            "target_bpc": f"{target:.2f}",
            "params": f"{projection['params']:.0f}",
            "tokens": f"{projection['tokens']:.0f}",
            "hours_cpu": f"{projection['hours_cpu']:.2f}",
            "assumption": (
                f"courbe mesurée (n={fit['n']}, R2={fit['r2']:.3f}, "
                f"alpha={fit['alpha']:.3f}); {projection['tokens_per_param']:.0f} jetons/paramètre; "
                f"débit CPU mesuré à {projection['ref_params']:.0f} paramètres"
            ),
        })
    _upsert(out / "e7_projection.csv", rows, ("target",), PROJECTION_FIELDS)
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="E7 — language modelling on French bytes")
    parser.add_argument("--stage", choices=["all", "baselines", "scaling", "main", "corpus", "eval"],
                        default="all")
    parser.add_argument("--root", default="data/corpus")
    parser.add_argument("--out", default="results")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--max-minutes", type=float, default=15.0)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--checkpoint-every", type=int, default=250)
    parser.add_argument("--sample-every", type=int, default=500)
    parser.add_argument("--sample-chars", type=int, default=80)
    parser.add_argument("--d-model", type=int, default=68)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-gru", action="store_true",
                        help="only recompute the uniform and 3-gramme rows")
    parser.add_argument("--scale-steps", type=int, default=800)
    parser.add_argument("--scale-minutes", type=float, default=6.0)
    parser.add_argument("--scale-models", type=int, nargs="+", default=[24, 36, 48, 68])
    args = parser.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    corpus = corpus_mod.load_corpus(args.root)
    print(json.dumps(corpus.summary(), ensure_ascii=False, indent=2)[:1200], flush=True)

    cfg = langue.LangueConfig(
        d_model=args.d_model, batch_size=args.batch, seq_len=args.seq_len,
        lr=args.lr, seed=args.seed, max_steps=args.steps,
        max_seconds=args.max_minutes * 60.0, eval_every=args.eval_every,
        checkpoint_every=args.checkpoint_every, sample_every=args.sample_every,
        sample_chars=args.sample_chars,
    )

    rows: list[dict] = []
    if args.stage == "corpus":
        print(json.dumps(corpus.summary(), ensure_ascii=False, indent=2))
        return 0
    if args.stage == "eval":
        new_rows = run_eval(corpus, cfg, out)
        _upsert(out / "e7_langue.csv", new_rows, ("model", "metric"), FIELDS)
        print(f"eval: {len(new_rows)} rows -> {out / 'e7_langue.csv'}")
        return 0

    dictionary = corpus_mod.load_dictionary(Path(args.root) / "dictionnaire.txt")
    trigrams = corpus_mod.corpus_trigrams(corpus.train)
    print(f"dictionnaire: {len(dictionary)} mots | trigrammes du corpus: {len(trigrams)}",
          flush=True)

    if args.stage in ("baselines", "all"):
        new_rows, _ngram, _ = run_baselines(
            corpus, cfg, out, dictionary, trigrams,
            train_gru_baseline=not args.skip_gru,
        )
        rows.extend(new_rows)
        _upsert(out / "e7_langue.csv", new_rows, ("model", "metric"), FIELDS)

    if args.stage in ("scaling", "all"):
        scale_rows, fit = run_scaling(
            corpus, cfg, out, args.scale_models, args.scale_steps, args.scale_minutes
        )
        projection = write_projection(out, fit, scale_rows)
        print("fit:", json.dumps(fit, ensure_ascii=False))
        for p in projection:
            print("projection:", p)
        if args.stage == "scaling":
            return 0

    if args.stage in ("main", "all"):
        new_rows = run_main(corpus, cfg, out, dictionary, trigrams, resume=args.resume)
        rows.extend(new_rows)
        _upsert(out / "e7_langue.csv", new_rows, ("model", "metric"), FIELDS)

    _upsert(out / "e7_langue.csv", rows, ("model", "metric"), FIELDS)
    print(f"\nrows: {len(rows)} -> {out / 'e7_langue.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
