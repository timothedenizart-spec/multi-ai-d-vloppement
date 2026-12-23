"""Confirmation v7 : entraine les bras (600 pas conjoints + 800 geles, socle v7),
evalue sur les bancs independants wiki_ext / wiki_large et agrege les ecarts apparies.

Usage :
  # un run (entrainement + evaluation)
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 \
      python src/mesurer_v7.py --single --arm relu2 --seed 0
  # evaluer un checkpoint v7 d_mlp384 deja entraine (controle apparie) sur les bancs wiki
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 \
      python src/mesurer_v7.py --eval-ckpt --arm base384 --seed 0
  # lot de runs (1 ou 2 processus max)
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 \
      python src/mesurer_v7.py --arms relu2,swiglu256,ls005,all3 --seeds 0,1,2,3,4,5 --jobs 2
  # agregat seul
  python src/mesurer_v7.py --aggregate-only

Prerequis locaux hors depot : sprint-ponts (socles base_s*.pt, e10_tok.pt), et pour le
controle les checkpoints v7 d_mlp384 deja entraines (repo/agents/assemblage-v7/work/full).
Aucun poids n'est ecrit ni commite. Garde memoire dynamique :
min(RAM totale - 3,0 Go, RAM libre - 1,5 Go, 12,0 Go).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
AGENT = HERE.parent
BRANCH = AGENT.parents[1]
WORKSPACE = BRANCH.parent

for p in (AGENT / "vendor" / "socle_e1", HERE, AGENT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from common import (  # noqa: E402
    evaluate_phrases_batched, evaluate_val_batched, make_cfg,
)
from pulse.langue import build_model  # noqa: E402
from pulse.tokenizer import BPETokenizer, BPECharFallback, TokenizedCorpus, token_batch  # noqa: E402
from v7_arms import ARMS, DEFAULT_ARM, PulseConfirm  # noqa: E402

LR_BASE = 1.5e-3
LR_BRIDGE = 3e-3
JOINT_STEPS = 600
FROZEN_STEPS = 800
START_BATCH_JOINT = 3600
START_BATCH_FROZEN = 2800
WEIGHT_DECAY = 0.01
CLIP = 1.0
BATCH_SIZE = 8
SEQ_LEN = 128
METRICS = ("wiki_ext", "wiki_large")
SEEDS_PRIMARY = (0, 1, 2, 3, 4, 5)
SEEDS_REPL = (6, 7, 8, 9)


def find_sprint_dir() -> Path:
    cands = [os.environ.get("PULSE_SPRINT_DIR", "")]
    for anc in [HERE, *HERE.parents]:
        cands.append(str(anc / "sprint-ponts" / "agents" / "sprint-ponts"))
    cands.append(str(WORKSPACE / "sprint-ponts" / "agents" / "sprint-ponts"))
    for c in cands:
        if not c:
            continue
        p = Path(c)
        if (p / "work" / "base" / "base_s0.pt").exists() and (p / "work" / "e10_tok.pt").exists():
            return p
    raise FileNotFoundError("sprint-ponts introuvable (base_s0.pt + e10_tok.pt). Definir PULSE_SPRINT_DIR.")


def find_path(env_name: str, rel_candidates: list[str]) -> Path:
    env = os.environ.get(env_name)
    cands = ([Path(env)] if env else []) + [WORKSPACE / r for r in rel_candidates]
    for c in cands:
        if c.is_file():
            return c
    raise FileNotFoundError(f"fichier introuvable ({env_name}) : {cands}")


class MemoryGuard:
    """Tue le processus (code 42) si le RSS depasse la garde dynamique."""

    def __init__(self, label: str, interval: float = 0.05):
        import psutil
        vm = psutil.virtual_memory()
        total_gb = vm.total / (1024 ** 3)
        avail_gb = vm.available / (1024 ** 3)
        self.limit = max(1.0, min(total_gb - 3.0, avail_gb - 1.5, 12.0))
        self.label = label
        self.interval = interval
        self.peak = 0.0
        self._stop = __import__("threading").Event()
        self._thread = __import__("threading").Thread(target=self._loop, daemon=True)

    def _loop(self) -> None:
        import psutil
        proc = psutil.Process()
        while not self._stop.is_set():
            rss = proc.memory_info().rss / (1024 ** 3)
            if rss > self.peak:
                self.peak = rss
            if rss > self.limit:
                print(f"[MEMORY GUARD] {self.label}: RSS {rss:.3f} > {self.limit:.2f} GiB",
                      file=sys.stderr, flush=True)
                os._exit(42)
            self._stop.wait(self.interval)

    def start(self):
        self._thread.start()
        return self

    def stop(self) -> float:
        self._stop.set()
        self._thread.join(timeout=1.0)
        import psutil
        self.peak = max(self.peak, psutil.Process().memory_info().rss / (1024 ** 3))
        return self.peak


def load_rows(path: Path) -> list[dict]:
    return list(csv.DictReader(path.open(encoding="utf-8")))


def load_tok():
    bpe = BPETokenizer.load(AGENT / "assets" / "e10_bpe1024.json")
    return BPECharFallback.load(AGENT / "assets" / "e10_bpe1024_oov.json", bpe)


def build_model_arm(sprint: Path, seed: int, arm: str | None = DEFAULT_ARM) -> PulseConfirm:
    """Construit le pont v7. arm=None utilise le reglage par defaut (ls005)."""
    payload = torch.load(sprint / "work" / "base" / f"base_s{seed}.pt",
                         map_location="cpu", weights_only=False)
    cfg = make_cfg(seed, max_steps=2800)
    base = build_model(cfg)
    base.load_state_dict(payload["model"], strict=True)
    base.eval()
    if arm is None:
        model = PulseConfirm(base)
    else:
        model = PulseConfirm(base, arm=arm)
    model.eval()
    return model


def eval_wiki(model, tok, benches) -> dict:
    ev = {}
    with torch.no_grad():
        for name, rows in benches.items():
            r = evaluate_phrases_batched(model, tok, rows, batch_size=16)
            ev[name] = {"bpc": r["test_bpc"], "tokens": r["test_tokens"],
                        "phrases": r["test_phrases"]}
    return ev


def run_single(arm: str, seed: int, use_default: bool = False) -> int:
    torch.set_num_threads(1)
    sprint = find_sprint_dir()
    out_dir = AGENT / "mesures"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / (f"defaut_s{seed}.json" if use_default else f"v7_{arm}_s{seed}.json")
    if out_path.exists():
        print(f"[skip] {out_path.name} existe deja", flush=True)
        return 0
    tag = f"defaut_s{seed}" if use_default else f"{arm}_s{seed}"
    guard = MemoryGuard(f"confirm_{tag}").start()
    t0 = time.time()
    model = build_model_arm(sprint, seed, None if use_default else arm)
    tok = load_tok()
    data = TokenizedCorpus.load(sprint / "work" / "e10_tok.pt")
    benches = {m: load_rows(AGENT / "bench" / f"{m}.csv") for m in METRICS}
    carries_old = (arm == "base384" and seed == 0)
    if carries_old:
        rows_old_large = load_rows(find_path("PULSE_OLD_LARGE", [
            "sprint-ponts/agents/assemblage-v7/assets/test_large_v3.csv"]))
        rows_old_ext = load_rows(find_path("PULSE_OLD_EXT", [
            "sprint-ponts/agents/sprint-ponts/work/test_ext_v6.csv",
            "sprint-ponts/agents/assemblage-v7/work/test_ext_v6.csv"]))

    ls = model.label_smoothing
    phases = [("joint", START_BATCH_JOINT, JOINT_STEPS, True),
              ("frozen", START_BATCH_FROZEN, FROZEN_STEPS, False)]
    stage_log = {}
    for phase, start_batch, n_steps, train_base in phases:
        for p in model.base.parameters():
            p.requires_grad = bool(train_base)
        for p in model.bridge_params():
            p.requires_grad = True
        pg = []
        if train_base:
            pg.append({"params": model.base_params(), "lr": LR_BASE})
        pg.append({"params": model.bridge_params(), "lr": LR_BRIDGE})
        opt = torch.optim.AdamW(pg, weight_decay=WEIGHT_DECAY)
        model.train()
        tp = time.time()
        last_loss = float("nan")
        for step in range(1, n_steps + 1):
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
            if step == 1 or step % 100 == 0 or step == n_steps:
                print(f"[{tag} {phase}] {step}/{n_steps} loss {last_loss:.4f} "
                      f"g {gnorm:.3f} {time.time()-tp:.1f}s rss {guard.peak:.3f}", flush=True)
        stage_log[phase] = {
            "steps": n_steps, "start_batch": start_batch,
            "train_seconds": time.time() - tp,
            "seconds_per_step": (time.time() - tp) / n_steps,
            "last_loss": last_loss,
        }

    model.eval()
    eval_t0 = time.time()
    ev = eval_wiki(model, tok, benches)
    extra_eval = {}
    if carries_old:
        extra_eval["val_full"] = evaluate_val_batched(model, data, 128, max_windows=None,
                                                      batch_size=32)
        extra_eval["val_sub256"] = evaluate_val_batched(model, data, 128, max_windows=256,
                                                        batch_size=8)
        extra_eval["old_test_large"] = evaluate_phrases_batched(model, tok, rows_old_large,
                                                                batch_size=16)
        extra_eval["old_test_ext"] = evaluate_phrases_batched(model, tok, rows_old_ext,
                                                              batch_size=16)
        known_path = WORKSPACE / "sprint-ponts" / "agents" / "assemblage-v7" / "mesures" / "arm_d_mlp384_s0.json"
        known = json.loads(known_path.read_text(encoding="utf-8"))["final"]
        pairs = [
            ("val_bpc_full", extra_eval["val_full"]["val_bpc"], known["val_bpc_full"]),
            ("val_bpc_sub256", extra_eval["val_sub256"]["val_bpc"], known["val_bpc_sub256"]),
            ("test_bpc_large", extra_eval["old_test_large"]["test_bpc"], known["test_bpc_large"]),
            ("test_bpc_ext", extra_eval["old_test_ext"]["test_bpc"], known["test_bpc_ext"]),
        ]
        max_diff = max(abs(a - b) for _, a, b in pairs)
        extra_eval["reproduction"] = {
            "known_json": str(known_path),
            "known_arm": "v7 d_mlp384 s0",
            "pairs": {k: {"got": a, "known": b, "abs_diff": abs(a - b)} for k, a, b in pairs},
            "max_abs_diff": max_diff,
            "bit_exact": bool(max_diff == 0.0),
        }
        print(f"[{tag}] reproduction vs v7 d_mlp384 s0 : max_abs_diff={max_diff!r} "
              f"bit_exact={max_diff == 0.0}", flush=True)
    eval_seconds = time.time() - eval_t0

    controle_defaut = None
    if use_default:
        ref_path = out_dir / f"v7_{arm}_s{seed}.json"
        if ref_path.exists():
            ref = json.loads(ref_path.read_text(encoding="utf-8"))
            pairs = {}
            max_diff = 0.0
            for m in METRICS:
                for field in ("bpc", "tokens", "phrases"):
                    a = ev[m][field]
                    b = ref["eval"][m][field]
                    d = abs(a - b) if isinstance(a, float) else (0.0 if a == b else float("inf"))
                    max_diff = max(max_diff, float(d))
                    pairs[f"eval.{m}.{field}"] = {"got": a, "ref": b, "abs_diff": float(d)}
            for phase in stage_log:
                a = stage_log[phase]["last_loss"]
                b = ref["stages"][phase]["last_loss"]
                d = abs(a - b)
                max_diff = max(max_diff, float(d))
                pairs[f"stages.{phase}.last_loss"] = {"got": a, "ref": b, "abs_diff": float(d)}
            controle_defaut = {
                "reference": str(ref_path), "arm_reference": ref["arm"],
                "pairs": pairs, "max_abs_diff": max_diff,
                "bit_exact": bool(max_diff == 0.0),
            }
            print(f"[{tag}] controle defaut vs {ref_path.name} : "
                  f"max_abs_diff={max_diff!r} bit_exact={max_diff == 0.0}", flush=True)

    rec = {
        "arm": arm, "seed": seed, "default_path": bool(use_default),
        "controle_defaut": controle_defaut,
        "protocol": {
            "name": "v7 ordre B",
            "joint": {"steps": JOINT_STEPS, "batches": [3601, 4200],
                      "lr_socle": LR_BASE, "lr_bridge": LR_BRIDGE, "socle_degèle": True},
            "frozen": {"steps": FROZEN_STEPS, "batches": [2801, 3600],
                       "lr_bridge": LR_BRIDGE, "socle_degèle": False},
            "adamw_weight_decay": WEIGHT_DECAY, "clip": CLIP,
            "batch_size": BATCH_SIZE, "seq_len": SEQ_LEN, "threads": 1,
            "label_smoothing": ls,
            "base": f"base_s{seed}.pt (2800 pas)",
            "benches": {"wiki_ext": "232 phrases / 10 800 jetons",
                        "wiki_large": "116 phrases / 4 611 jetons"},
        },
        "params": model.param_counts(),
        "macs_per_token": model.macs_per_token(),
        "stages": stage_log,
        "eval": ev,
        "extra_eval": extra_eval,
        "train_seconds": sum(s["train_seconds"] for s in stage_log.values()),
        "eval_seconds": eval_seconds,
        "totals": {"seconds": time.time() - t0, "peak_rss_gib": guard.stop(),
                   "mem_guard_limit_gib": guard.limit,
                   "wall_guard_ok_300s": (time.time() - t0) <= 300.0},
    }
    out_path.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[{tag}] FINAL wiki_ext {ev['wiki_ext']['bpc']:.6f} "
          f"wiki_large {ev['wiki_large']['bpc']:.7f} "
          f"train {rec['train_seconds']:.1f}s total {rec['totals']['seconds']:.1f}s "
          f"rss {rec['totals']['peak_rss_gib']:.3f}", flush=True)
    return 0


def eval_existing_ckpt(arm: str, seed: int, force: bool = False) -> int:
    """Evalue le checkpoint v7 d_mlp384 deja entraine (controle apparie)."""
    torch.set_num_threads(1)
    out_dir = AGENT / "mesures"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"base384_eval_s{seed}.json"
    if out_path.exists() and not force:
        print(f"[skip] {out_path.name} existe deja", flush=True)
        return 0
    ckpt = find_path("PULSE_V7_FULL", [
        f"repo/agents/assemblage-v7/work/full/v7_d_mlp384_s{seed}.pt"])
    guard = MemoryGuard(f"confirm_baseeval_s{seed}").start()
    t0 = time.time()
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = make_cfg(seed, max_steps=2800)
    base = build_model(cfg)
    model = PulseConfirm(base, arm="base384")
    model.load_state_dict(payload["model"], strict=True)
    model.eval()
    tok = load_tok()
    benches = {m: load_rows(AGENT / "bench" / f"{m}.csv") for m in METRICS}
    ev = eval_wiki(model, tok, benches)
    rec = {
        "arm": "base384", "seed": seed, "source": "existing_v7_ckpt",
        "checkpoint": str(ckpt),
        "variant_in_ckpt": payload.get("variant"),
        "stage": payload.get("stage"),
        "params": model.param_counts(),
        "macs_per_token": model.macs_per_token(),
        "eval": ev,
        "seconds": time.time() - t0,
        "peak_rss_gib": guard.stop(),
        "mem_guard_limit_gib": guard.limit,
    }
    out_path.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[base384 s{seed} ckpt] wiki_ext {ev['wiki_ext']['bpc']:.6f} "
          f"wiki_large {ev['wiki_large']['bpc']:.7f} {rec['seconds']:.1f}s", flush=True)
    return 0


# ---------- statistiques et agregation ----------

def _paired(deltas: list[float], base_mean: float) -> dict:
    from scipy import stats
    n = len(deltas)
    mean = sum(deltas) / n
    sd = statistics.stdev(deltas) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0
    if se == 0.0:
        t = float("inf") if mean != 0 else 0.0
        p = 0.0 if mean != 0 else 1.0
    else:
        t = mean / se
        p = float(2.0 * stats.t.sf(abs(t), df=n - 1))
    return {"n": n, "mean_delta": mean, "se": se, "t": t, "p": p,
            "wins": sum(1 for d in deltas if d < 0), "deltas": deltas,
            "rel_pct": 100.0 * mean / base_mean if base_mean else float("nan")}


def aggregate() -> dict:
    out_dir = AGENT / "mesures"
    def load_eval(fname: str):
        p = out_dir / fname
        if not p.exists():
            return None
        d = json.loads(p.read_text(encoding="utf-8"))
        return d["eval"]

    # Controles : evaluation des checkpoints v7 d_mlp384 existants.
    ctrl = {}
    for s in list(SEEDS_PRIMARY) + list(SEEDS_REPL):
        ev = load_eval(f"base384_eval_s{s}.json")
        if ev is not None:
            ctrl[s] = ev
    arms_res = {}
    for arm in ("relu2", "swiglu256", "ls005", "all3"):
        rows = {}
        for s in list(SEEDS_PRIMARY) + list(SEEDS_REPL):
            ev = load_eval(f"v7_{arm}_s{s}.json")
            if ev is not None:
                rows[s] = ev
        if rows:
            first = json.loads((out_dir / f"v7_{arm}_s{sorted(rows)[0]}.json")
                               .read_text(encoding="utf-8"))
            arms_res[arm] = {
                "params": first["params"], "macs_per_token": first["macs_per_token"],
                "seeds": sorted(rows),
                "by_metric": {m: {"by_seed": {str(s): rows[s][m]["bpc"] for s in sorted(rows)},
                                  "mean": sum(rows[s][m]["bpc"] for s in rows) / len(rows)}
                              for m in METRICS},
            }
    ctrl_res = {}
    if ctrl:
        first_c = json.loads((out_dir / f"base384_eval_s{sorted(ctrl)[0]}.json")
                             .read_text(encoding="utf-8"))
        ctrl_res = {
            "params": first_c["params"], "macs_per_token": first_c["macs_per_token"],
            "seeds": sorted(ctrl),
            "source": "checkpoints v7 d_mlp384 deja entraines, reevalues sur wiki",
            "by_metric": {m: {"by_seed": {str(s): ctrl[s][m]["bpc"] for s in sorted(ctrl)},
                              "mean": sum(ctrl[s][m]["bpc"] for s in ctrl) / len(ctrl)}
                          for m in METRICS},
        }

    comparisons = {"primary_seeds_0_5": {}, "replication_seeds_6_9": {}}
    for bucket, seeds in (("primary_seeds_0_5", SEEDS_PRIMARY),
                          ("replication_seeds_6_9", SEEDS_REPL)):
        for arm in ("relu2", "swiglu256", "ls005", "all3"):
            if arm not in arms_res or not ctrl:
                continue
            common = [s for s in seeds if s in arms_res[arm]["seeds"] and s in ctrl]
            if not common:
                continue
            comp = {}
            for m in METRICS:
                deltas = [arms_res[arm]["by_metric"][m]["by_seed"][str(s)]
                          - ctrl_res["by_metric"][m]["by_seed"][str(s)] for s in common]
                base_mean = sum(ctrl_res["by_metric"][m]["by_seed"][str(s)] for s in common) / len(common)
                entry = _paired(deltas, base_mean)
                entry["seeds"] = common
                entry["base_mean"] = base_mean
                entry["arm_mean"] = sum(arms_res[arm]["by_metric"][m]["by_seed"][str(s)]
                                        for s in common) / len(common)
                comp[m] = entry
            comparisons[bucket][f"{arm} - base384"] = comp

    # Analyse d'additivite sur les graines primaires :
    # residu par graine = delta(all3) - (delta(relu2) + delta(swiglu256) + delta(ls005))
    additivity = {}
    if all(a in arms_res for a in ("relu2", "swiglu256", "ls005", "all3")) and ctrl:
        common = [s for s in SEEDS_PRIMARY
                  if all(s in arms_res[a]["seeds"] for a in ("relu2", "swiglu256", "ls005", "all3"))
                  and s in ctrl]
        if common:
            for m in METRICS:
                cb = lambda a, s: arms_res[a]["by_metric"][m]["by_seed"][str(s)] - ctrl_res["by_metric"][m]["by_seed"][str(s)]
                resid = [cb("all3", s) - (cb("relu2", s) + cb("swiglu256", s) + cb("ls005", s))
                         for s in common]
                sum_single = [cb("relu2", s) + cb("swiglu256", s) + cb("ls005", s) for s in common]
                additivity[m] = {
                    "sum_of_singles_mean_delta": sum(sum_single) / len(sum_single),
                    "all3_mean_delta": sum(cb("all3", s) for s in common) / len(common),
                    "interaction_mean": sum(resid) / len(resid),
                    "interaction": _paired(resid, 0.0),
                    "seeds": common,
                }

    repro = None
    rp = out_dir / "v7_base384_s0.json"
    if rp.exists():
        repro = json.loads(rp.read_text(encoding="utf-8")).get("extra_eval", {}).get("reproduction")

    out = {
        "protocol": "v7 ordre B : 600 pas conjoints (socle degèle, lr 1.5e-3 / pont 3e-3, "
                    "batchs 3601..4200) puis 800 pas geles (socle fige, pont lr 3e-3, "
                    "batchs 2801..3600) ; AdamW wd 0.01, clip 1.0, batch 8, seq 128, 1 thread",
        "delta": "bras - base384 (negatif = meilleur)",
        "control": ctrl_res,
        "arms": arms_res,
        "comparisons": comparisons,
        "additivity": additivity,
        "reproduction_base384_s0": repro,
    }
    (out_dir / "resume.json").write_text(json.dumps(out, indent=2, ensure_ascii=False),
                                         encoding="utf-8")
    print("\n=== Moyennes absolues (bpc) ===")
    if ctrl_res:
        print("base384   " + "  ".join(f"{m} {ctrl_res['by_metric'][m]['mean']:.6f}" for m in METRICS))
    for arm, d in arms_res.items():
        print(f"{arm:10s} " + "  ".join(
            f"{m} {d['by_metric'][m]['mean']:.6f}" for m in METRICS))
    for bucket in comparisons:
        print(f"\n=== Ecarts apparies vs base384 — {bucket} ===")
        for name, comp in comparisons[bucket].items():
            for m in METRICS:
                if m not in comp:
                    continue
                s = comp[m]
                print(f"{name:22s} {m:10s} delta {s['mean_delta']:+.6f} SE {s['se']:.6f} "
                      f"t={s['t']:+.2f} p={s['p']:.4f} {s['wins']}/{s['n']} "
                      f"rel {s['rel_pct']:+.3f}% seeds={s['seeds']}")
    if additivity:
        print("\n=== Additivite (all3 - somme des 3 isoles) ===")
        for m, a in additivity.items():
            print(f"{m:10s} somme_isoles {a['sum_of_singles_mean_delta']:+.6f} | "
                  f"all3 {a['all3_mean_delta']:+.6f} | interaction {a['interaction_mean']:+.6f} "
                  f"SE {a['interaction']['se']:.6f} p={a['interaction']['p']:.4f}")
    if repro:
        print(f"\nReproduction base384 s0 : bit_exact={repro['bit_exact']} "
              f"max_abs_diff={repro['max_abs_diff']!r}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--single", action="store_true")
    ap.add_argument("--default-control", action="store_true",
                    help="un run par le chemin par defaut (ls005), compare au bras ls005 mesure")
    ap.add_argument("--eval-ckpt", action="store_true")
    ap.add_argument("--arm", default=DEFAULT_ARM)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--arms", default="relu2,swiglu256,ls005,all3")
    ap.add_argument("--seeds", default="0,1,2,3,4,5")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--aggregate-only", action="store_true")
    args = ap.parse_args()

    if args.aggregate_only:
        aggregate()
        return 0
    if args.eval_ckpt:
        if args.arm != "base384" or args.seed is None:
            raise SystemExit("--eval-ckpt exige --arm base384 --seed N")
        return eval_existing_ckpt(args.arm, args.seed, args.force)
    if args.default_control:
        if args.seed is None:
            raise SystemExit("--default-control exige --seed N")
        arm = args.arm or DEFAULT_ARM
        if arm != DEFAULT_ARM:
            raise SystemExit(f"--default-control exige le bras par defaut {DEFAULT_ARM!r}")
        return run_single(arm, args.seed, use_default=True)
    if args.single:
        if args.arm not in ARMS or args.seed is None:
            raise SystemExit("--single exige --arm <bras> --seed N")
        return run_single(args.arm, args.seed)

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    for a in arms:
        if a not in ARMS:
            raise SystemExit(f"bras inconnu {a!r} (choix : {ARMS})")
    jobs = [(a, s) for a in arms for s in seeds
            if not (AGENT / "mesures" / f"v7_{a}_s{s}.json").exists()]
    print(f"[mesurer_v7] {len(jobs)} runs a faire, {args.jobs} en parallele", flush=True)
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["PYTHONHASHSEED"] = "0"
    pending = list(jobs)
    running = []
    failed = []
    logs = AGENT / "work" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    while pending or running:
        while pending and len(running) < args.jobs:
            arm, seed = pending.pop(0)
            log_fh = (logs / f"run_{arm}_s{seed}.log").open("w", encoding="utf-8")
            cmd = [sys.executable, str(Path(__file__).resolve()), "--single",
                   "--arm", arm, "--seed", str(seed)]
            proc = subprocess.Popen(cmd, env=env, stdout=log_fh, stderr=subprocess.STDOUT)
            running.append((proc, (arm, seed), log_fh))
        time.sleep(2.0)
        still = []
        for proc, key, log_fh in running:
            rc = proc.poll()
            if rc is None:
                still.append((proc, key, log_fh))
                continue
            log_fh.close()
            if rc != 0:
                failed.append((key, rc))
                print(f"[mesurer_v7] ECHEC {key} rc={rc}", flush=True)
            else:
                print(f"[mesurer_v7] OK {key}", flush=True)
        running = still
    aggregate()
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
