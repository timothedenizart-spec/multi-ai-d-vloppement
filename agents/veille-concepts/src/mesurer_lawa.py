"""Mesure LAWA — moyenne uniforme des derniers checkpoints du pont (v7 ls005).

Protocole réduit 400 pas (identique à couche-experimentale) :
  - socle base_s{seed}.pt (605 538 p, 2800 pas) ;
  - phase 1 « joint » : 200 pas, batchs 3601..3800, socle lr 1,5e-3, pont lr 3e-3 ;
  - phase 2 « gelé »  : 200 pas, batchs 2801..3000, socle gelé, pont lr 3e-3 ;
  - AdamW wd 0,01, clip 1,0, batch 8, séquence 128, lissage 0,05, 1 thread.
Pendant la phase gelée : sauvegarde le state_dict du pont tous les 5 pas (dans un
dossier temporaire hors dépôt). Puis moyenne uniforme des k derniers checkpoints
espacés de ν pas (k=2,4,8 à ν=10 ; contrôles ν=25) et évaluation CE non lissée
sur wiki_ext et wiki_large. Contrôle apparié = dernier checkpoint seul (même run).

Usage :
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 python src/mesurer_lawa.py --single --seed 0
  python src/mesurer_lawa.py --aggregate-only --seeds 0,1,2
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
AGENT = HERE.parent
REPO_AGENTS = AGENT.parent
COUCHE = REPO_AGENTS / "couche-experimentale"
# Ordre : le module `common` de couche-experimentale (charge les bancs wiki)
# doit passer avant celui de confirmation-v7 ; v7_arms/v7_model/v3_model ne
# depend pas de `common`.
for _p in (REPO_AGENTS / "confirmation-v7" / "src", COUCHE / "vendor" / "socle_e1",
           COUCHE / "src", HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from common import (  # noqa: E402
    MemoryGuard, evaluate_phrases_batched, load_inputs, load_wiki_rows, make_cfg,
    peak_rss_gib, resolve_work_root, save_json,
)
from lawa import average_state_dicts  # noqa: E402
from pulse.langue import build_model  # noqa: E402
from pulse.tokenizer import token_batch  # noqa: E402
from v7_arms import PulseConfirm  # noqa: E402

LR_BASE = 1.5e-3
LR_BRIDGE = 3e-3
STEPS_DEFAULT = 400
START_BATCH_JOINT = 3600
START_BATCH_FROZEN = 2800
WEIGHT_DECAY = 0.01
CLIP = 1.0
BATCH_SIZE = 8
SEQ_LEN = 128
LABEL_SMOOTHING = 0.05
SAVE_EVERY = 5
WALL_LIMIT = 300.0
METRICS = ("wiki_ext", "wiki_large")

# variantes évaluées : (nom, k, espacement ν en pas)
VARIANTS = (
    ("k2_nu10", 2, 10),
    ("k4_nu10", 4, 10),
    ("k8_nu10", 8, 10),
    ("k4_nu25", 4, 25),
    ("k8_nu25", 8, 25),
)


def build_base(work_root: Path, seed: int):
    payload = torch.load(work_root / "base" / f"base_s{seed}.pt", map_location="cpu",
                         weights_only=False)
    cfg = make_cfg(seed, max_steps=2800)
    base = build_model(cfg)
    base.load_state_dict(payload["model"], strict=True)
    base.eval()
    return base


def sd_digest(sd: dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for key in sorted(sd):
        t = sd[key].detach().contiguous().cpu()
        h.update(key.encode())
        h.update(str(tuple(t.shape)).encode())
        h.update(t.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()[:16]


def select_variant(ckpts: dict[int, dict[str, torch.Tensor]], end_step: int,
                   k: int, nu: int):
    steps = [end_step - i * nu for i in range(k)]
    if any(s not in ckpts for s in steps):
        raise KeyError(f"checkpoints manquants pour k={k} nu={nu} : {steps}")
    steps = list(reversed(steps))
    return steps, average_state_dicts([ckpts[s] for s in steps])


def eval_state(model, tok, benches, sd):
    model.mlp.load_state_dict(sd, strict=True)
    ev = {}
    with torch.no_grad():
        for name, rows in benches.items():
            r = evaluate_phrases_batched(model, tok, rows, batch_size=16)
            ev[name] = {"bpc": r["test_bpc"], "tokens": r["test_tokens"],
                        "phrases": r["test_phrases"]}
    return ev


def run_single(seed: int, steps: int, joint_steps: int, out_dir: Path,
               work_root: Path, ckpt_root: Path, force: bool = False) -> int:
    torch.set_num_threads(1)
    frozen_steps = steps - joint_steps
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"lawa_s{seed}.json"
    if out_path.exists() and not force:
        print(f"[skip] {out_path.name} existe déjà", flush=True)
        return 0
    tag = f"lawa_s{seed}"
    guard = MemoryGuard(tag).start()
    started = time.monotonic()
    ckpt_dir = ckpt_root / f"seed{seed}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    base = build_base(work_root, seed)
    torch.manual_seed(seed)
    model = PulseConfirm(base, arm="ls005")
    tok, data = load_inputs(work_root)
    benches = {m: load_wiki_rows(f"{m}.csv") for m in METRICS}
    carries_old = False  # uniquement bancs wiki

    ls = model.label_smoothing
    stage_log = {}
    ckpts: dict[int, dict[str, torch.Tensor]] = {}
    phases = [("joint", START_BATCH_JOINT, joint_steps, True),
              ("frozen", START_BATCH_FROZEN, frozen_steps, False)]

    for phase, start_batch, n_steps, train_base in phases:
        if n_steps <= 0:
            stage_log[phase] = {"steps": 0}
            continue
        for p in model.base.parameters():
            p.requires_grad = bool(train_base)
        for p in model.bridge_params():
            p.requires_grad = True
        model.zero_grad(set_to_none=True)
        pg = []
        if train_base:
            pg.append({"params": model.base_params(), "lr": LR_BASE})
        pg.append({"params": model.bridge_params(), "lr": LR_BRIDGE})
        opt = torch.optim.AdamW(pg, weight_decay=WEIGHT_DECAY)
        model.train()
        tp = time.monotonic()
        last_loss = float("nan")
        for step in range(1, n_steps + 1):
            if time.monotonic() - started > WALL_LIMIT - 15.0:
                print(f"[{tag}] abandon: garde de temps ({time.monotonic()-started:.1f}s)",
                      flush=True)
                guard.stop()
                return 43
            x, y, _ = token_batch(data, BATCH_SIZE, SEQ_LEN, start_batch + step, seed=seed)
            opt.zero_grad(set_to_none=True)
            logits = model(x)["logits"]
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1),
                                   label_smoothing=ls)
            loss.backward()
            trainable = [p for p in model.parameters() if p.requires_grad]
            gnorm = float(torch.nn.utils.clip_grad_norm_(trainable, CLIP))
            opt.step()
            last_loss = float(loss.detach())
            if (not train_base) and step % SAVE_EVERY == 0:
                sd = {k: v.detach().clone().cpu() for k, v in model.mlp.state_dict().items()}
                ckpts[step] = sd
                torch.save({"step": step, "bridge": sd},
                           ckpt_dir / f"bridge_step{step:03d}.pt")
            if step == 1 or step % 50 == 0 or step == n_steps:
                print(f"[{tag} {phase}] {step}/{n_steps} loss {last_loss:.4f} "
                      f"g {gnorm:.3f} {time.monotonic()-tp:.1f}s rss {guard.peak:.3f}",
                      flush=True)
        stage_log[phase] = {
            "steps": n_steps, "start_batch": start_batch,
            "train_seconds": time.monotonic() - tp,
            "seconds_per_step": (time.monotonic() - tp) / n_steps,
            "last_loss": last_loss,
        }

    if time.monotonic() - started > WALL_LIMIT - 10.0:
        print(f"[{tag}] abandon avant éval: garde de temps", flush=True)
        guard.stop()
        return 43

    model.eval()
    eval_t0 = time.monotonic()
    evals = {}
    meta = {}
    # contrôle : dernier checkpoint seul (step = frozen_steps)
    end_step = frozen_steps
    final_sd = ckpts[end_step]
    ev_final = eval_state(model, tok, benches, final_sd)
    evals["final"] = ev_final
    meta["final"] = {"steps": [end_step], "digest": sd_digest(final_sd)}
    for name, k, nu in VARIANTS:
        steps_used, avg_sd = select_variant(ckpts, end_step, k, nu)
        ev = eval_state(model, tok, benches, avg_sd)
        evals[name] = ev
        max_diff = max(float((avg_sd[key] - final_sd[key]).abs().max())
                       for key in final_sd)
        meta[name] = {"k": k, "nu": nu, "steps": steps_used,
                      "digest": sd_digest(avg_sd),
                      "max_abs_diff_vs_final": max_diff,
                      "bitwise_equal_to_final": max_diff == 0.0}
    eval_seconds = time.monotonic() - eval_t0

    rec = {
        "seed": seed, "arm": "ls005",
        "protocol": {
            "name": "v7 ordre B réduit 400 pas (200 joint + 200 gelé)",
            "joint": {"steps": joint_steps, "batches": [START_BATCH_JOINT + 1, START_BATCH_JOINT + joint_steps],
                      "lr_socle": LR_BASE, "lr_pont": LR_BRIDGE},
            "frozen": {"steps": frozen_steps, "batches": [START_BATCH_FROZEN + 1, START_BATCH_FROZEN + frozen_steps],
                       "lr_pont": LR_BRIDGE},
            "adamw_weight_decay": WEIGHT_DECAY, "clip": CLIP,
            "batch_size": BATCH_SIZE, "seq_len": SEQ_LEN, "threads": 1,
            "label_smoothing": ls, "ckpt_save_every": SAVE_EVERY,
            "checkpoint_steps": sorted(ckpts),
            "checkpoint_dir": str(ckpt_dir),
            "variants": [{"name": n, "k": k, "nu": nu} for n, k, nu in VARIANTS],
            "control": "dernier checkpoint seul (step 200 de la phase gelée), même run",
            "benches": {"wiki_ext": "232 phrases / 10 800 jetons",
                        "wiki_large": "116 phrases / 4 611 jetons"},
            "params": model.param_counts(),
        },
        "stages": stage_log,
        "eval": evals,
        "variant_meta": meta,
        "train_seconds": sum(s.get("train_seconds", 0.0) for s in stage_log.values()),
        "eval_seconds": eval_seconds,
        "totals": {"seconds": time.monotonic() - started,
                   "peak_rss_gib": max(guard.stop(), peak_rss_gib()),
                   "mem_guard_limit_gib": guard.limit,
                   "wall_guard_ok_300s": (time.monotonic() - started) <= WALL_LIMIT},
    }
    save_json(out_path, rec)
    print(f"[{tag}] FINAL wiki_ext {evals['final']['wiki_ext']['bpc']:.6f} "
          f"wiki_large {evals['final']['wiki_large']['bpc']:.7f} "
          f"train {rec['train_seconds']:.1f}s total {rec['totals']['seconds']:.1f}s "
          f"rss {rec['totals']['peak_rss_gib']:.3f}", flush=True)
    for n, k, nu in VARIANTS:
        print(f"[{tag}] {n}: ext {evals[n]['wiki_ext']['bpc']:.6f} "
              f"({evals[n]['wiki_ext']['bpc'] - ev_final['wiki_ext']['bpc']:+.6f}) "
              f"large {evals[n]['wiki_large']['bpc']:.7f} "
              f"({evals[n]['wiki_large']['bpc'] - ev_final['wiki_large']['bpc']:+.7f})",
              flush=True)
    return 0


def paired_stats(deltas: list[float], base_mean: float) -> dict:
    n = len(deltas)
    mean = sum(deltas) / n
    sd = statistics.stdev(deltas) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0
    if se > 0:
        t = mean / se
        try:
            from scipy import stats
            p = float(2.0 * stats.t.sf(abs(t), df=n - 1))
        except Exception:
            p = float(math.erfc(abs(t) / math.sqrt(2.0)))
    else:
        t = float("inf") if mean != 0 else 0.0
        p = 0.0 if mean != 0 else 1.0
    return {"n": n, "mean_delta": mean, "se": se, "t": t, "p": p,
            "wins": sum(1 for d in deltas if d < 0), "deltas": deltas,
            "rel_pct": 100.0 * mean / base_mean if base_mean else float("nan")}


def aggregate(out_dir: Path, seeds: list[int]) -> dict:
    records = {}
    for s in seeds:
        p = out_dir / f"lawa_s{s}.json"
        if p.exists():
            records[s] = json.loads(p.read_text(encoding="utf-8"))
    if not records:
        raise SystemExit("aucun résultat lawa_s*.json")
    names = ["final"] + [v[0] for v in VARIANTS]
    rows = {}
    for s, rec in sorted(records.items()):
        rows[s] = {
            "control": {m: rec["eval"]["final"][m]["bpc"] for m in METRICS},
            "arms": {n: {m: rec["eval"][n][m]["bpc"] for m in METRICS}
                     for n in names if n != "final"},
            "seconds": rec["totals"]["seconds"],
            "train_seconds": rec["train_seconds"],
            "eval_seconds": rec["eval_seconds"],
            "peak_rss_gib": rec["totals"]["peak_rss_gib"],
            "wall_guard_ok_300s": rec["totals"]["wall_guard_ok_300s"],
        }
    comp = {}
    for n in names:
        if n == "final":
            continue
        comp[n] = {}
        for m in METRICS:
            deltas = [rows[s]["arms"][n][m] - rows[s]["control"][m] for s in sorted(rows)]
            base_mean = sum(rows[s]["control"][m] for s in sorted(rows)) / len(rows)
            arm_mean = sum(rows[s]["arms"][n][m] for s in sorted(rows)) / len(rows)
            e = paired_stats(deltas, base_mean)
            e.update({"seeds": sorted(rows), "base_mean": base_mean, "arm_mean": arm_mean})
            comp[n][m] = e
    resume = {
        "comparison": "LAWA - dernier checkpoint seul (même run, apparié)",
        "delta": "moyenne des k derniers checkpoints - dernier checkpoint (bpc ; négatif = meilleur)",
        "protocol": "v7 ordre B réduit 400 pas (200 joint + 200 gelé), ls005, graines 0..2",
        "variants": [{"name": n, "k": k, "nu": nu} for n, k, nu in VARIANTS],
        "seeds": sorted(rows),
        "rows": rows,
        "comparisons": comp,
        "timing": {
            "mean_total_seconds": sum(r["seconds"] for r in rows.values()) / len(rows),
            "mean_train_seconds": sum(r["train_seconds"] for r in rows.values()) / len(rows),
            "mean_eval_seconds": sum(r["eval_seconds"] for r in rows.values()) / len(rows),
            "max_peak_rss_gib": max(r["peak_rss_gib"] for r in rows.values()),
            "all_wall_guard_ok_300s": all(r["wall_guard_ok_300s"] for r in rows.values()),
        },
    }
    save_json(out_dir / "resume_lawa.json", resume)
    print("\n=== LAWA - dernier checkpoint (apparié) ===")
    for n, per in comp.items():
        for m, e in per.items():
            print(f"{n:8s} {m:10s} delta {e['mean_delta']:+.6f} SE {e['se']:.6f} "
                  f"t={e['t']:+.2f} p={e['p']:.4f} {e['wins']}/{e['n']} "
                  f"rel {e['rel_pct']:+.3f}% ctrl {e['base_mean']:.6f} arm {e['arm_mean']:.6f}")
    return resume


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--single", action="store_true")
    ap.add_argument("--aggregate-only", action="store_true")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--steps", type=int, default=STEPS_DEFAULT)
    ap.add_argument("--joint-steps", type=int, default=None)
    ap.add_argument("--work-root", default=None)
    ap.add_argument("--out-dir", default=str(AGENT / "mesures"))
    ap.add_argument("--ckpt-root", default=str(Path(tempfile.gettempdir()) / "pulse_lawa_ckpts"))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    if args.single:
        if args.seed is None:
            raise SystemExit("--single exige --seed")
        joint = args.joint_steps if args.joint_steps is not None else args.steps // 2
        return run_single(args.seed, args.steps, joint, out_dir,
                          resolve_work_root(args.work_root), Path(args.ckpt_root), args.force)
    if args.aggregate_only:
        aggregate(out_dir, seeds)
        return 0
    joint = args.joint_steps if args.joint_steps is not None else args.steps // 2
    work_root = resolve_work_root(args.work_root)
    rc = 0
    for seed in seeds:
        rc |= run_single(seed, args.steps, joint, out_dir, work_root,
                         Path(args.ckpt_root), args.force)
    aggregate(out_dir, seeds)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
