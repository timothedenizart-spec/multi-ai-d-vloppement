"""Script unique : entraine et evalue les pistes de structure sur le banc Wikipedia.

Usage :
  # tout refaire (base384, swiglu256, deep2_150 x 6 graines, 1 thread chacun)
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 \
      python agents/ajustements-structure/src/run_struct.py --jobs 3

  # un seul run
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 \
      python agents/ajustements-structure/src/run_struct.py --arm swiglu256 --seed 0 --single

  # agreger seulement (relit mesures/wiki_bench_*.json)
  python agents/ajustements-structure/src/run_struct.py --aggregate-only

Protocole apparie : socle fige base_s{seed}.pt (2800 pas), 400 pas pont seul,
lots 2801..3200, lr 3e-3, AdamW wd 0.01, clip 1.0, batch 8, seq 128, 1 thread,
garde memoire 5.80 Gio. Banc : bench/wiki_ext.csv et bench/wiki_large.csv
(branche freebuff/verification-sprint, zero recouvrement train/val).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
AGENT = HERE.parent
BRANCH_ROOT = AGENT.parents[1]
for p in (AGENT / "vendor", HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from pulse.langue import LangueConfig, build_model  # noqa: E402
from pulse.tokenizer import BPETokenizer, BPECharFallback, TokenizedCorpus, token_batch  # noqa: E402
from struct_model import PulseStruct  # noqa: E402

try:
    import psutil
except ImportError:
    psutil = None

LR_BRIDGE = 3e-3
FROZEN_STEPS = 400
START_BATCH = 2800
MEM_LIMIT_GIB = 5.80
LN2 = math.log(2.0)
ARMS = ["base384", "swiglu256", "deep2_150"]
SEEDS = [0, 1, 2, 3, 4, 5]
METRICS = ["wiki_ext", "wiki_large"]


def find_sprint_dir() -> Path:
    env = os.environ.get("SPRINT_DIR")
    cands = []
    if env:
        cands.append(Path(env))
    for anc in [HERE, *HERE.parents]:
        cands.append(anc / "sprint-ponts" / "agents" / "sprint-ponts")
    for c in cands:
        if (c / "work" / "base" / "base_s0.pt").exists() and (c / "work" / "e10_tok.pt").exists():
            return c
    raise FileNotFoundError(
        "Dossier sprint-ponts introuvable (base_s*.pt + work/e10_tok.pt). "
        "Definir SPRINT_DIR ou placer le dossier sprint-ponts a cote de ce worktree."
    )


class MemoryGuard:
    def __init__(self, label: str, limit_gib: float = MEM_LIMIT_GIB, interval: float = 0.05):
        self.label = label
        self.limit = float(limit_gib)
        self.interval = float(interval)
        self.peak = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self) -> None:
        proc = psutil.Process()
        while not self._stop.is_set():
            rss = proc.memory_info().rss / (1024 ** 3)
            if rss > self.peak:
                self.peak = rss
            if rss > self.limit:
                print(f"[MEMORY GUARD] {self.label}: RSS {rss:.3f} GiB > {self.limit:.2f} GiB",
                      file=sys.stderr, flush=True)
                os._exit(42)
            self._stop.wait(self.interval)

    def start(self):
        self._thread.start()
        return self

    def stop(self) -> float:
        self._stop.set()
        self._thread.join(timeout=1.0)
        if psutil is not None:
            rss = psutil.Process().memory_info().rss / (1024 ** 3)
            self.peak = max(self.peak, rss)
        return self.peak


def load_rows(path: Path) -> list[dict]:
    return list(csv.DictReader(path.open(encoding="utf-8")))


def make_cfg(seed: int) -> LangueConfig:
    return LangueConfig(
        d_model=48, n_heads=2, n_subspaces=2, tie_output=True,
        adapter_hidden=4842, vocab_size=1024, tokenizer="bpe1024_oov",
        seq_len=128, batch_size=8, lr=3e-3, weight_decay=0.01, grad_clip=1.0,
        seed=int(seed), max_steps=2800, max_seconds=1e9,
        eval_every=500, checkpoint_every=500, val_seq_len=128, val_batches=64,
    )


@torch.no_grad()
def evaluate_phrases_batched(model: torch.nn.Module, tok, rows: list[dict],
                             batch_size: int = 16) -> dict:
    """Meme bpc que evaluate_test_phrases (sprint-ponts/common.py), lots tries par longueur."""
    model.eval()
    items = []
    for row in rows:
        ids, lens = tok.encode_with_lengths(row["text"])
        items.append((ids[:-1], ids[1:], lens[1:]))
    items.sort(key=lambda z: len(z[0]))
    total_nll = total_chars = total_tokens = 0
    for i in range(0, len(items), batch_size):
        chunk = items[i: i + batch_size]
        maxlen = max(len(x) for x, _, _ in chunk)
        xs, ys, yls = [], [], []
        for x, y, yl in chunk:
            pad = maxlen - len(x)
            xs.append(x + [0] * pad)
            ys.append(y + [0] * pad)
            yls.append(yl + [0] * pad)
        x = torch.tensor(xs, dtype=torch.long)
        y = torch.tensor(ys, dtype=torch.long)
        yl = torch.tensor(yls, dtype=torch.long)
        logits = model(x)["logits"]
        logp = F.log_softmax(logits, dim=-1)
        nll_tok = -logp.gather(-1, y.unsqueeze(-1)).squeeze(-1)
        real = yl > 0
        total_nll += float((nll_tok * real).sum())
        total_tokens += int(real.sum())
        total_chars += int(yl.sum())
    model.train()
    return {"test_bpc": total_nll / (total_chars * LN2), "test_nll": total_nll,
            "test_chars": total_chars, "test_tokens": total_tokens,
            "test_phrases": len(rows)}


def run_single(arm: str, seed: int, steps: int = FROZEN_STEPS, lr: float = LR_BRIDGE,
               force: bool = False) -> int:
    torch.set_num_threads(1)
    sprint = find_sprint_dir()
    out_dir = AGENT / "mesures"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"wiki_bench_{arm}_s{seed}.json"
    if out_path.exists() and not force:
        print(f"[skip] {out_path.name} existe deja", flush=True)
        return 0
    guard = MemoryGuard(f"struct_{arm}_s{seed}").start()
    t0 = time.time()
    payload = torch.load(sprint / "work" / "base" / f"base_s{seed}.pt",
                         map_location="cpu", weights_only=False)
    base = build_model(make_cfg(seed))
    base.load_state_dict(payload["model"], strict=True)
    base.eval()
    for p in base.parameters():
        p.requires_grad = False
    model = PulseStruct(base, variant=arm)
    model.eval()
    for p in model.base.parameters():
        p.requires_grad = False
    for p in model.bridge_params():
        p.requires_grad = True

    bpe = BPETokenizer.load(AGENT / "assets" / "e10_bpe1024.json")
    tok = BPECharFallback.load(AGENT / "assets" / "e10_bpe1024_oov.json", bpe)
    data = TokenizedCorpus.load(sprint / "work" / "e10_tok.pt")

    opt = torch.optim.AdamW([{"params": model.bridge_params(), "lr": lr}],
                            weight_decay=0.01)
    logs = AGENT / "work" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    log_fh = (logs / f"struct_{arm}_s{seed}.jsonl").open("w", encoding="utf-8")
    model.train()
    train_t0 = time.time()
    for step in range(1, steps + 1):
        x, y, _ = token_batch(data, 8, 128, START_BATCH + step, seed=seed)
        opt.zero_grad(set_to_none=True)
        logits = model(x)["logits"]
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(model.bridge_params(), 1.0))
        opt.step()
        if step <= 2 or step % 50 == 0 or step == steps:
            row = {"arm": arm, "seed": seed, "step": step, "lm_loss": float(loss.detach()),
                   "grad_norm": gnorm, "elapsed_s": time.time() - train_t0,
                   "rss_gib": guard.peak}
            log_fh.write(json.dumps(row) + "\n")
            log_fh.flush()
            print(f"[{arm} s{seed}] {step}/{steps} lm {row['lm_loss']:.4f} "
                  f"g {gnorm:.3f} {row['elapsed_s']:.1f}s", flush=True)
    train_seconds = time.time() - train_t0

    benches = {name: load_rows(AGENT / "bench" / f"{name}.csv") for name in METRICS}
    ev = {}
    eval_t0 = time.time()
    model.eval()
    with torch.no_grad():
        for name, rows in benches.items():
            r = evaluate_phrases_batched(model, tok, rows, batch_size=16)
            ev[name] = {"bpc": r["test_bpc"], "tokens": r["test_tokens"],
                        "phrases": r["test_phrases"]}
    eval_seconds = time.time() - eval_t0
    params = model.param_counts()
    macs = model.macs_per_token()
    peak = guard.stop()
    rec = {
        "arm": arm, "seed": seed,
        "params": params,
        "macs_per_token": macs,
        "eval": ev,
        "protocol": {
            "base": f"base_s{seed}.pt (2800 pas, fige)", "phase": "frozen bridge only",
            "start_batch": START_BATCH, "steps": steps, "lr_bridge": lr,
            "weight_decay": 0.01, "clip": 1.0, "batch_size": 8, "seq_len": 128,
            "threads": 1, "eval_batch": 16,
            "bench": "wiki_ext (232 phrases / 10 800 jetons), wiki_large (116 / 4 611)",
        },
        "train_seconds": train_seconds,
        "eval_seconds": eval_seconds,
        "totals": {"seconds": time.time() - t0, "peak_rss_gib": peak},
    }
    out_path.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
    ckpt_dir = AGENT / "work" / "full"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "seed": seed, "variant": arm},
               ckpt_dir / f"struct_{arm}_s{seed}.pt")
    log_fh.close()
    print(f"[{arm} s{seed}] FINAL wiki_ext {ev['wiki_ext']['bpc']:.6f} "
          f"wiki_large {ev['wiki_large']['bpc']:.6f} train {train_seconds:.1f}s "
          f"eval {eval_seconds:.1f}s rss {peak:.3f}", flush=True)
    return 0


# ---------- statistiques et agregation ----------

def _betacf(a, b, x):
    maxit, eps, fpmin = 200, 3e-14, 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, maxit + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betainc(a, b, x):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    bt = math.exp(lbeta + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def p_two_sided(t: float, df: int) -> float:
    return float(_betainc(df / 2.0, 0.5, df / (df + t * t)))


def stats(deltas: list[float]) -> dict:
    n = len(deltas)
    mean = sum(deltas) / n
    if n > 1:
        var = sum((x - mean) ** 2 for x in deltas) / (n - 1)
        sd = math.sqrt(var)
        se = sd / math.sqrt(n)
    else:
        sd = se = 0.0
    t = mean / se if se > 0 else 0.0
    p = p_two_sided(t, n - 1) if n > 1 and se > 0 else 1.0
    return {"n": n, "mean": mean, "sd": sd, "se": se, "t": t, "p": p,
            "wins": sum(1 for x in deltas if x < 0), "deltas": list(deltas)}


def load_bpc(arm: str, seed: int, metric: str, out_dir: Path):
    p = out_dir / f"wiki_bench_{arm}_s{seed}.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))["eval"][metric]["bpc"]


def aggregate(out_dir: Path, comparisons: list[tuple[str, str]], seeds: list[int]) -> dict:
    out = {"seeds": seeds, "comparisons": {}, "arms": {}}
    for arm_a, arm_b in comparisons:
        comp = {}
        for metric in METRICS:
            ds, used, va_list, vb_list = [], [], [], []
            for s in seeds:
                va, vb = load_bpc(arm_a, s, metric, out_dir), load_bpc(arm_b, s, metric, out_dir)
                if va is None or vb is None:
                    continue
                ds.append(va - vb)
                used.append(s)
                va_list.append(va)
                vb_list.append(vb)
            if not ds:
                continue
            st = stats(ds)
            ma = sum(va_list) / len(va_list)
            mb = sum(vb_list) / len(vb_list)
            st["seeds"] = used
            st["mean_a"] = ma
            st["mean_b"] = mb
            st["rel_pct_a_vs_b"] = 100.0 * st["mean"] / mb if mb else 0.0
            comp[metric] = st
        out["comparisons"][f"{arm_a}_minus_{arm_b}"] = comp
    for arm in ARMS:
        for metric in METRICS:
            vals = [load_bpc(arm, s, metric, out_dir) for s in seeds]
            vals = [v for v in vals if v is not None]
            if vals:
                mean = sum(vals) / len(vals)
                var = sum((v - mean) ** 2 for v in vals) / len(vals)
                out["arms"].setdefault(arm, {})[metric] = {
                    "n": len(vals), "mean": mean, "std": math.sqrt(var)}
    return out


def print_aggregate(out: dict) -> None:
    for name, comp in out["comparisons"].items():
        print(name)
        for m in METRICS:
            if m not in comp:
                continue
            s = comp[m]
            print(f"  {m:10s} delta {s['mean']:+.6f} | SE {s['se']:.6f} | "
                  f"{s['wins']}/{s['n']} | t={s['t']:.2f} p={s['p']:.4f} | "
                  f"rel {s['rel_pct_a_vs_b']:+.4f}% | "
                  f"deltas {[round(x, 6) for x in s['deltas']]}")
    print("moyennes par bras:")
    for arm, d in out["arms"].items():
        print(" ", arm, {m: round(v["mean"], 6) for m, v in d.items()})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--single", action="store_true")
    ap.add_argument("--steps", type=int, default=FROZEN_STEPS)
    ap.add_argument("--lr", type=float, default=LR_BRIDGE)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--seeds", default=",".join(str(s) for s in SEEDS))
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--aggregate-only", action="store_true")
    args = ap.parse_args()

    out_dir = AGENT / "mesures"
    out_dir.mkdir(parents=True, exist_ok=True)
    comparisons = [("swiglu256", "base384"), ("deep2_150", "base384")]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    if args.aggregate_only:
        out = aggregate(out_dir, comparisons, seeds)
        (out_dir / "resume.json").write_text(json.dumps(out, indent=2, ensure_ascii=False),
                                             encoding="utf-8")
        print_aggregate(out)
        return 0

    if args.single or (args.arm and args.seed is not None):
        return run_single(args.arm, args.seed, args.steps, args.lr, args.force)

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    todo = [(a, s) for a in arms for s in seeds
            if args.force or not (out_dir / f"wiki_bench_{a}_s{s}.json").exists()]
    print(f"[run_struct] {len(todo)} runs a faire, {args.jobs} en parallele", flush=True)
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["PYTHONHASHSEED"] = "0"
    logs = AGENT / "work" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    pending = list(todo)
    running: list[tuple[subprocess.Popen, tuple[str, int], object]] = []
    failed = []
    while pending or running:
        while pending and len(running) < args.jobs:
            arm, seed = pending.pop(0)
            log_fh = (logs / f"run_{arm}_s{seed}.log").open("w", encoding="utf-8")
            cmd = [sys.executable, str(Path(__file__).resolve()), "--arm", arm,
                   "--seed", str(seed), "--single", "--steps", str(args.steps),
                   "--lr", str(args.lr)]
            if args.force:
                cmd.append("--force")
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
                print(f"[run_struct] ECHEC {key} rc={rc}", flush=True)
            else:
                print(f"[run_struct] OK {key}", flush=True)
        running = still
    out = aggregate(out_dir, comparisons, seeds)
    (out_dir / "resume.json").write_text(json.dumps(out, indent=2, ensure_ascii=False),
                                         encoding="utf-8")
    print_aggregate(out)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
