"""Mesure appariée GatedV sur v7 — 400 pas, deux phases, 1 thread.

Protocole réduit (mêmes graines, mêmes lots, mêmes pas, même lr pour le bras et le contrôle) :
  - socle PULSE base_s{seed}.pt (605 538 p, 2800 pas) ;
  - ordre B réduit à 400 pas :
      phase 1 « joint »  : 200 pas, batchs 3601..3800, socle dégelé (lr 1,5e-3),
                           pont (lr 3e-3) ;
      phase 2 « gelé »   : 200 pas, batchs 2801..3000, socle gelé, pont (lr 3e-3) ;
  - AdamW wd 0,01, clip 1,0, batch 8, séquence 128, lissage 0,05 (défaut v7 ls005),
    éval en CE non lissée ; 1 thread ; garde mémoire 5,80 Go ; run ≤ 5 min.
  - contrôle = gatedv=off (v7 ls005, identique au bit près) ;
  - bras     = gatedv=on (SiLU sur V de l'attention).

Bancs : bench/wiki_ext.csv (232 phrases, 10 800 jetons) et bench/wiki_large.csv
(116 phrases, 4 611 jetons). Delta = bras - contrôle (bpc, plus bas = mieux).

Usage :
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 \
      python src/mesurer_gatedv.py --single --arm on --seed 0
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 \
      python src/mesurer_gatedv.py --arms off,on --seeds 0,1,2 --steps 400
  python src/mesurer_gatedv.py --aggregate-only --seeds 0,1,2
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
AGENT = HERE.parent
for p in (HERE, AGENT / "vendor"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from common import (  # noqa: E402
    MemoryGuard, evaluate_phrases_batched, load_inputs, load_wiki_rows, make_cfg,
    peak_rss_gib, resolve_work_root, save_json,
)
from gatedv import PulseGatedV  # noqa: E402
from pulse.langue import build_model  # noqa: E402
from pulse.tokenizer import token_batch  # noqa: E402

LR_BASE = 1.5e-3
LR_BRIDGE = 3e-3
STEPS_DEFAULT = 400
START_BATCH_JOINT = 3600
START_BATCH_FROZEN = 2800
WEIGHT_DECAY = 0.01
CLIP = 1.0
BATCH_SIZE = 8
SEQ_LEN = 128
METRICS = ("wiki_ext", "wiki_large")
WALL_LIMIT = 300.0
ARMS = ("off", "on")


def build_base_exact(work_root: Path, seed: int):
    """Même séquence que train_v7 : graine -> build_model -> chargement des poids.

    L'état RNG après build_model est celui qu'utilise v7 pour initialiser le pont.
    """
    payload = torch.load(work_root / "base" / f"base_s{seed}.pt", map_location="cpu",
                         weights_only=False)
    torch.manual_seed(int(seed))
    cfg = make_cfg(seed, max_steps=2800)
    base = build_model(cfg)
    base.load_state_dict(payload["model"], strict=True)
    base.eval()
    return base


def run_single(arm: str, seed: int, steps: int, joint_steps: int, lr_base: float,
               lr_bridge: float, out_dir: Path, work_root: Path,
               force: bool = False) -> int:
    if arm not in ARMS:
        raise SystemExit(f"bras inconnu {arm!r} (choix : {ARMS})")
    torch.set_num_threads(1)
    frozen_steps = steps - joint_steps
    if frozen_steps < 0:
        raise SystemExit("joint_steps > steps")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"gatedv_{arm}_s{seed}.json"
    if out_path.exists() and not force:
        print(f"[skip] {out_path.name} existe déjà", flush=True)
        return 0
    tag = f"gatedv_{arm}_s{seed}"
    guard = MemoryGuard(tag).start()
    started = time.monotonic()

    base = build_base_exact(work_root, seed)
    model = PulseGatedV(base, seed=seed, gatedv=(arm == "on"))
    tok, data = load_inputs(work_root)
    benches = {m: load_wiki_rows(f"{m}.csv") for m in METRICS}
    ls = model.label_smoothing

    phases = [("joint", START_BATCH_JOINT, joint_steps, True),
              ("frozen", START_BATCH_FROZEN, frozen_steps, False)]
    stage_log = {}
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
            pg.append({"params": model.base_params(), "lr": lr_base})
        pg.append({"params": model.bridge_params(), "lr": lr_bridge})
        opt = torch.optim.AdamW(pg, weight_decay=WEIGHT_DECAY)
        model.train()
        tp = time.monotonic()
        last_loss = float("nan")
        for step in range(1, n_steps + 1):
            if time.monotonic() - started > 285.0:
                print(f"[{tag}] abandon: garde de temps interne atteinte", flush=True)
                guard.stop()
                return 43
            x, y, _ = token_batch(data, BATCH_SIZE, SEQ_LEN, start_batch + step, seed=seed)
            opt.zero_grad(set_to_none=True)
            out = model(x)
            logits = out["logits"]
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1),
                                   label_smoothing=ls)
            loss.backward()
            trainable = [p for p in model.parameters() if p.requires_grad]
            gnorm = float(torch.nn.utils.clip_grad_norm_(trainable, CLIP))
            opt.step()
            last_loss = float(loss.detach())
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

    if time.monotonic() - started > 270.0:
        print(f"[{tag}] abandon avant éval: garde de temps interne", flush=True)
        guard.stop()
        return 43

    model.eval()
    eval_t0 = time.monotonic()
    ev = {}
    with torch.no_grad():
        for name, rows in benches.items():
            r = evaluate_phrases_batched(model, tok, rows, batch_size=16)
            ev[name] = {"bpc": r["test_bpc"], "tokens": r["test_tokens"],
                        "phrases": r["test_phrases"]}
    eval_seconds = time.monotonic() - eval_t0

    rec = {
        "arm": arm, "gatedv": (arm == "on"), "seed": seed, "v7_variant": "d_mlp384",
        "protocol": {
            "name": "v7 ordre B réduit 400 pas",
            "joint": {"steps": joint_steps,
                      "batches": [START_BATCH_JOINT + 1, START_BATCH_JOINT + joint_steps],
                      "lr_socle": lr_base, "lr_pont": lr_bridge, "socle_degèle": True},
            "frozen": {"steps": frozen_steps,
                       "batches": [START_BATCH_FROZEN + 1, START_BATCH_FROZEN + frozen_steps],
                       "lr_pont": lr_bridge, "socle_degèle": False},
            "adamw_weight_decay": WEIGHT_DECAY, "clip": CLIP,
            "batch_size": BATCH_SIZE, "seq_len": SEQ_LEN, "threads": 1,
            "label_smoothing": ls,
            "base": f"base_s{seed}.pt (2800 pas)",
            "benches": {"wiki_ext": "232 phrases / 10 800 jetons",
                        "wiki_large": "116 phrases / 4 611 jetons"},
            "control": "gatedv=off (v7 ls005), mêmes graines/lots/pas/lr",
        },
        "params": model.param_counts(),
        "macs_per_token": model.macs_per_token(),
        "stages": stage_log,
        "eval": ev,
        "train_seconds": sum(s.get("train_seconds", 0.0) for s in stage_log.values()),
        "eval_seconds": eval_seconds,
        "totals": {"seconds": time.monotonic() - started,
                   "peak_rss_gib": max(guard.stop(), peak_rss_gib()),
                   "mem_guard_limit_gib": guard.limit,
                   "wall_guard_ok_300s": (time.monotonic() - started) <= WALL_LIMIT},
    }
    if time.monotonic() - started > WALL_LIMIT:
        print(f"[{tag}] run > 5 min", flush=True)
    save_json(out_path, rec)
    print(f"[{tag}] FINAL wiki_ext {ev['wiki_ext']['bpc']:.6f} "
          f"wiki_large {ev['wiki_large']['bpc']:.7f} "
          f"train {rec['train_seconds']:.1f}s total {rec['totals']['seconds']:.1f}s "
          f"rss {rec['totals']['peak_rss_gib']:.3f}", flush=True)
    return 0


def _betacf(a: float, b: float, x: float) -> float:
    """Fraction continue de Lentz pour la bêta incomplète régularisée."""
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < 1e-300:
        d = 1e-300
    d = 1.0 / d
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-300:
            d = 1e-300
        c = 1.0 + aa / c
        if abs(c) < 1e-300:
            c = 1e-300
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-300:
            d = 1e-300
        c = 1.0 + aa / c
        if abs(c) < 1e-300:
            c = 1e-300
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-14:
            break
    return h


def _betai(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
                  + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _student_p_two_sided(t: float, df: int) -> float:
    """p bilatéral Student exact via la bêta incomplète régularisée."""
    if df <= 0:
        return float("nan")
    if not math.isfinite(t):
        return 0.0
    x = df / (df + t * t)
    return _betai(df / 2.0, 0.5, x)


def _paired(deltas: list[float], base_mean: float) -> dict:
    n = len(deltas)
    mean = sum(deltas) / n
    sd = statistics.stdev(deltas) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0
    if se > 0:
        t = mean / se
        p = _student_p_two_sided(t, n - 1)
    else:
        t = float("inf") if mean != 0 else 0.0
        p = 0.0 if mean != 0 else 1.0
    return {"n": n, "mean_delta": mean, "se": se, "t": t, "p": p,
            "wins": sum(1 for d in deltas if d < 0), "deltas": deltas,
            "rel_pct": 100.0 * mean / base_mean if base_mean else float("nan")}


def aggregate(out_dir: Path, seeds: list[int], arm: str = "on") -> dict:
    def load(a: str, s: int):
        p = out_dir / f"gatedv_{a}_s{s}.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    rows = {}
    for s in seeds:
        ctrl = load("off", s)
        run = load(arm, s)
        if ctrl is None or run is None:
            continue
        rows[s] = {
            "control": {m: ctrl["eval"][m]["bpc"] for m in METRICS},
            "arm": {m: run["eval"][m]["bpc"] for m in METRICS},
            "delta": {m: run["eval"][m]["bpc"] - ctrl["eval"][m]["bpc"] for m in METRICS},
            "seconds_arm": run["totals"]["seconds"],
            "seconds_ctrl": ctrl["totals"]["seconds"],
            "rss_arm": run["totals"]["peak_rss_gib"],
            "rss_ctrl": ctrl["totals"]["peak_rss_gib"],
        }
    comp = {}
    for m in METRICS:
        if not rows:
            break
        common_seeds = sorted(rows)
        deltas = [rows[s]["delta"][m] for s in common_seeds]
        base_mean = sum(rows[s]["control"][m] for s in common_seeds) / len(common_seeds)
        arm_mean = sum(rows[s]["arm"][m] for s in common_seeds) / len(common_seeds)
        entry = _paired(deltas, base_mean)
        entry.update({"seeds": common_seeds, "base_mean": base_mean, "arm_mean": arm_mean})
        comp[m] = entry
    resume = {
        "comparison": f"gatedv={arm} - gatedv=off (v7 ls005)",
        "delta": "bras - contrôle (bpc, négatif = meilleur)",
        "protocol": "v7 ordre B réduit : 200 pas joints + 200 pas gelés, 400 pas, "
                    "graines appariées, mêmes lots, même lr ; bancs wiki_ext/wiki_large",
        "seeds": sorted(rows),
        "rows": rows,
        "comparisons": comp,
    }
    save_json(out_dir / "resume.json", resume)
    print(f"\n=== Écart apparié gatedv={arm} - off ===")
    for m, e in comp.items():
        print(f"{m:10s} delta {e['mean_delta']:+.6f} SE {e['se']:.6f} "
              f"t={e['t']:+.2f} p={e['p']:.4f} {e['wins']}/{e['n']} "
              f"rel {e['rel_pct']:+.3f}% ctrl {e['base_mean']:.6f} bras {e['arm_mean']:.6f}")
    return resume


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--single", action="store_true")
    ap.add_argument("--arm", default="on")
    ap.add_argument("--arms", default="off,on")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--steps", type=int, default=STEPS_DEFAULT)
    ap.add_argument("--joint-steps", type=int, default=None,
                    help="pas de phase 1 (défaut : moitié de --steps)")
    ap.add_argument("--lr-base", type=float, default=LR_BASE)
    ap.add_argument("--lr-bridge", type=float, default=LR_BRIDGE)
    ap.add_argument("--work-root", default=None)
    ap.add_argument("--out-dir", default=str(AGENT / "mesures"))
    ap.add_argument("--aggregate-only", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    if args.aggregate_only:
        aggregate(out_dir, seeds, arm=args.arm)
        return 0
    if args.single:
        if args.seed is None:
            raise SystemExit("--single exige --seed N")
        joint = args.joint_steps if args.joint_steps is not None else args.steps // 2
        return run_single(args.arm, args.seed, args.steps, joint, args.lr_base,
                          args.lr_bridge, out_dir, resolve_work_root(args.work_root),
                          args.force)

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    joint = args.joint_steps if args.joint_steps is not None else args.steps // 2
    work_root = resolve_work_root(args.work_root)
    failed = False
    for arm in arms:
        for seed in seeds:
            rc = run_single(arm, seed, args.steps, joint, args.lr_base, args.lr_bridge,
                            out_dir, work_root, args.force)
            if rc != 0:
                failed = True
    aggregate(out_dir, seeds, arm="on" if "on" in arms else arms[-1])
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
