"""Script unique : entraine les bras (controle base384 + ajustements d'apprentissage),
evalue sur les bancs Wikipedia independants wiki_ext / wiki_large et agrege les
ecarts apparies (delta, SE, p-value, graines gagnantes).

Protocole (identique a la verification independante) :
- socle PULSE fige base_s{seed}.pt (605 538 parametres, 2800 pas) ;
- pont DenseBridgeMLP 48->384->48 (37 440 parametres) entraine seul ;
- 400 pas, lots token_batch(batch=8, seq=128, pas 2801..3200, seed=seed) ;
- AdamW lr 3e-3, wd 0.01, clip 1.0, 1 thread, graines 0..5 ;
- garde memoire 5.80 GiB ; chaque run <= 5 min ;
- evaluation : evaluate_phrases_batched identique, batch 16, eval(), no_grad.

Bras (tous sans changement de nombre de parametres) :
- base384   : controle (aucun ajustement).
- cosine    : warmup 20 pas lineaire puis decroissance cosinus jusqu'a 10 % du lr crete.
- ls005     : lissage des etiquettes 0.05 dans la perte d'entropie croisee.
- ema099    : moyenne exponentielle des poids du pont (decroissance 0.99), poids EMA evalues.
- dropout10 : dropout 0.10 sur l'activation cachee du pont (entrainement seulement).
- init025   : sortie du pont initialisee a l'echelle 0.25 au lieu de 0.5.

Usage :
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python src/mesurer.py                # tout (6 bras x 6 graines) + agregat
  python src/mesurer.py --arms base384,cosine --seeds 0,1 --workers 2
  python src/mesurer.py --single --arm cosine --seed 0
  python src/mesurer.py --aggregate-only

Les fichiers work/ (poids) ne sont jamais ecrits ni commites.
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
WORKSPACE = HERE.parents[3]

ARMS = ("base384", "cosine", "ls005", "ema099", "dropout10", "init025", "lr270", "lr330")
DEFAULT_ARMS = "base384,cosine,ls005,ema099,lr270,lr330"
SEEDS = (0, 1, 2, 3, 4, 5)
METRICS = ("wiki_ext", "wiki_large")
LR = 3e-3
ARM_LR = {"lr270": LR * 0.9, "lr330": LR * 1.1}
STEPS = 400
START_BATCH = 2800
MEM_LIMIT_GIB = 5.80

# Chemins du materiel partage (socle, tokenizer, corpus tokenise), hors dossier agent.
_SPRINT_CANDIDATES = [
    os.environ.get("PULSE_SPRINT_DIR", ""),
    str(WORKSPACE / "sprint-ponts" / "agents" / "sprint-ponts"),
    str(AGENT.parents[1] / "sprint-ponts" / "agents" / "sprint-ponts"),
    str(Path.cwd() / "sprint-ponts" / "agents" / "sprint-ponts"),
    str(Path.cwd().parent / "sprint-ponts" / "agents" / "sprint-ponts"),
]


def find_sprint_dir() -> Path:
    for cand in _SPRINT_CANDIDATES:
        if not cand:
            continue
        p = Path(cand)
        if (p / "assets" / "e10_bpe1024.json").exists() and \
           (p / "work" / "base" / "base_s0.pt").exists():
            return p
    raise FileNotFoundError(
        "sprint-ponts introuvable (assets/e10_bpe1024.json + work/base/base_s0.pt). "
        "Definir PULSE_SPRINT_DIR."
    )


SPRINT = find_sprint_dir()
OUT_DIR = AGENT / "mesures"

for p in (SPRINT / "vendor" / "socle_e1", SPRINT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from common import evaluate_phrases_batched, make_cfg  # noqa: E402
from pulse.langue import build_model  # noqa: E402
from pulse.tokenizer import BPETokenizer, BPECharFallback, TokenizedCorpus, token_batch  # noqa: E402
from sprint_model import PulseSprint  # noqa: E402


class MemoryGuard:
    """Tue le processus (code 42) si le RSS depasse la garde de 5,80 Go."""

    def __init__(self, label: str, limit_gib: float = MEM_LIMIT_GIB, interval: float = 0.05):
        self.label = label
        self.limit = float(limit_gib)
        self.peak = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self) -> None:
        import psutil
        proc = psutil.Process()
        while not self._stop.is_set():
            rss = proc.memory_info().rss / (1024 ** 3)
            if rss > self.peak:
                self.peak = rss
            if rss > self.limit:
                print(f"[MEMORY GUARD] {self.label}: RSS {rss:.3f} GiB > {self.limit:.2f}", flush=True)
                os._exit(42)
            self._stop.wait(0.05)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(timeout=1.0)
        import psutil
        self.peak = max(self.peak, psutil.Process().memory_info().rss / (1024 ** 3))


def load_rows(name: str) -> list[dict]:
    path = AGENT / "bench" / f"{name}.csv"
    return list(csv.DictReader(path.open(encoding="utf-8")))


def load_assets():
    bpe = BPETokenizer.load(SPRINT / "assets" / "e10_bpe1024.json")
    tok = BPECharFallback.load(SPRINT / "assets" / "e10_bpe1024_oov.json", bpe)
    data = TokenizedCorpus.load(SPRINT / "work" / "e10_tok.pt")
    return tok, data


def build_arm(seed: int, arm: str) -> PulseSprint:
    payload = torch.load(SPRINT / "work" / "base" / f"base_s{seed}.pt",
                         map_location="cpu", weights_only=False)
    cfg = make_cfg(seed, max_steps=2800)
    base = build_model(cfg)
    base.load_state_dict(payload["model"], strict=True)
    base.eval()
    for p in base.parameters():
        p.requires_grad = False
    # Meme ordre d'initialisation RNG que le controle pour tous les bras.
    model = PulseSprint(base, variant="base384", hidden=384)
    if arm == "init025":
        with torch.no_grad():
            model.mlp.out.weight.mul_(0.5)  # 0.5 -> 0.25, memes tirages
    elif arm == "dropout10":
        drop = torch.nn.Dropout(0.1)
        mlp = model.mlp

        def forward_with_dropout(h, _m=mlp, _d=drop):
            hn = _m.norm(h)
            delta = _m.out(_d(_m.act(_m.inp(hn))))
            return _m.gate * delta

        mlp.forward = forward_with_dropout
    model.eval()
    for p in model.base.parameters():
        p.requires_grad = False
    for p in model.bridge_params():
        p.requires_grad = True
    return model


def lr_at(step: int, steps: int) -> float:
    warmup = 20
    if step <= warmup:
        return LR * step / warmup
    frac = (step - warmup) / max(1, steps - warmup)
    return LR * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac)))


def run_single(arm: str, seed: int, steps: int, threads: int) -> int:
    torch.set_num_threads(threads)
    tag = f"{arm}_s{seed}"
    t0 = time.time()
    lr_arm = ARM_LR.get(arm, LR)
    with MemoryGuard(f"ajust_{tag}") as guard:
        model = build_arm(seed, arm)
        tok, data = load_assets()
        opt = torch.optim.AdamW([{"params": model.bridge_params(), "lr": lr_arm}],
                                weight_decay=0.01)
        ema = None
        if arm == "ema099":
            ema = {n: p.detach().clone() for n, p in model.named_parameters()
                   if p.requires_grad}
        model.train()
        train_t0 = time.time()
        last_loss = float("nan")
        last_grad = float("nan")
        for step in range(1, steps + 1):
            if arm == "cosine":
                opt.param_groups[0]["lr"] = lr_at(step, steps)
            x, y, _ = token_batch(data, 8, 128, START_BATCH + step, seed=seed)
            opt.zero_grad(set_to_none=True)
            logits = model(x)["logits"]
            if arm == "ls005":
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                       y.reshape(-1), label_smoothing=0.05)
            else:
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
            loss.backward()
            last_grad = float(torch.nn.utils.clip_grad_norm_(model.bridge_params(), 1.0))
            opt.step()
            last_loss = float(loss.detach())
            if ema is not None:
                with torch.no_grad():
                    for n, p in model.named_parameters():
                        if p.requires_grad:
                            ema[n].mul_(0.99).add_(p.detach(), alpha=0.01)
        train_seconds = time.time() - train_t0

        benches = {m: load_rows(m) for m in METRICS}
        model.eval()

        def evaluate_current():
            ev = {}
            with torch.no_grad():
                for m, rows in benches.items():
                    r = evaluate_phrases_batched(model, tok, rows, batch_size=16)
                    ev[m] = {"bpc": r["test_bpc"], "tokens": r["test_tokens"],
                             "phrases": r["test_phrases"]}
            return ev

        raw_eval = evaluate_current() if ema is not None else None
        if ema is not None:
            with torch.no_grad():
                for n, p in model.named_parameters():
                    if p.requires_grad:
                        p.copy_(ema[n])
            ev = evaluate_current()
            # poids EMA deplaces dans les parametres : recharger le pont brut
            # n'est pas necessaire pour l'evaluation retenue (EMA).
        else:
            ev = evaluate_current()

        params = model.param_counts()
        rec = {
            "arm": arm, "seed": seed, "params": params,
            "eval": ev,
            "train_seconds": train_seconds,
            "totals": {"seconds": time.time() - t0, "peak_rss_gib": guard.peak},
            "last_train_loss": last_loss, "last_grad_norm": last_grad,
            "protocol": {"base": f"base_s{seed}.pt (2800 pas)", "steps": steps,
                         "start_batch": START_BATCH, "lr": lr_arm, "weight_decay": 0.01,
                         "clip": 1.0, "batch_size": 8, "seq_len": 128,
                         "threads": threads, "criterion": "wiki_ext / wiki_large"},
        }
        if raw_eval is not None:
            rec["eval_raw"] = raw_eval
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        (OUT_DIR / f"{arm}_s{seed}.json").write_text(
            json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[{tag}] wiki_ext {ev['wiki_ext']['bpc']:.6f} "
              f"wiki_large {ev['wiki_large']['bpc']:.6f} "
              f"train {train_seconds:.1f}s total {rec['totals']['seconds']:.1f}s "
              f"rss {guard.peak:.3f}", flush=True)
    return 0


# ---------- agregat ----------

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


def available_arms() -> list[str]:
    found = []
    for p in sorted(OUT_DIR.glob("*_s*.json")):
        parts = p.stem.rsplit("_s", 1)
        if len(parts) == 2 and parts[1].isdigit() and parts[0] in ARMS and parts[0] not in found:
            found.append(parts[0])
    return found


def load_bpc(arm: str, seed: int, metric: str):
    p = OUT_DIR / f"{arm}_s{seed}.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))["eval"][metric]["bpc"]


def stats(deltas: list[float], base_vals: list[float], used_seeds: list[int]) -> dict:
    n = len(deltas)
    mean = sum(deltas) / n
    sd = math.sqrt(sum((d - mean) ** 2 for d in deltas) / (n - 1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0
    t = mean / se if se > 0 else 0.0
    p = p_two_sided(t, n - 1) if n > 1 and se > 0 else 1.0
    base_mean = sum(base_vals) / len(base_vals) if base_vals else float("nan")
    rel_pct = (mean / base_mean * 100.0) if base_mean else float("nan")
    return {"n": n, "mean_delta": mean, "sd": sd, "se": se, "t": t, "p": p,
            "wins": sum(1 for d in deltas if d < 0), "rel_pct": rel_pct,
            "seeds": used_seeds,
            "delta_per_seed": {str(s): d for s, d in zip(used_seeds, deltas)}}


def aggregate() -> dict:
    present = available_arms()
    all_seeds = sorted({int(p.stem.rsplit("_s", 1)[1])
                        for p in OUT_DIR.glob("*_s*.json")
                        if p.stem.rsplit("_s", 1)[-1].isdigit()})
    out = {"arms": {}, "comparisons": {}, "comparisons_replication": {},
           "protocol": {"steps": STEPS, "seeds": all_seeds, "metrics": list(METRICS),
                        "delta": "bras - base384 (negatif = meilleur)",
                        "bench": "wiki_ext (232 / 10800), wiki_large (116 / 4611)"}}
    for arm in present:
        arm_stats = {}
        for metric in METRICS:
            vals = [load_bpc(arm, s, metric) for s in all_seeds]
            vals = [v for v in vals if v is not None]
            if vals:
                m = sum(vals) / len(vals)
                sd = math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) - 1)) if len(vals) > 1 else 0.0
                arm_stats[metric] = {"n": len(vals), "mean": m, "std": sd}
        if arm_stats:
            out["arms"][arm] = arm_stats
    for arm in present:
        if arm == "base384":
            continue
        comp = {}
        repl = {}
        for metric in METRICS:
            ds, vs, used = [], [], []
            ds_r, vs_r, used_r = [], [], []
            for s in all_seeds:
                va, vb = load_bpc(arm, s, metric), load_bpc("base384", s, metric)
                if va is None or vb is None:
                    continue
                ds.append(va - vb); vs.append(vb); used.append(s)
                if s not in SEEDS:
                    ds_r.append(va - vb); vs_r.append(vb); used_r.append(s)
            if ds:
                comp[metric] = stats(ds, vs, used)
            if ds_r:
                repl[metric] = stats(ds_r, vs_r, used_r)
        if comp:
            out["comparisons"][f"{arm}_minus_base384"] = comp
        if repl:
            out["comparisons_replication"][f"{arm}_minus_base384"] = repl
    (OUT_DIR / "resume.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== Moyennes absolues (bpc) ===")
    for arm, d in out["arms"].items():
        print(f"{arm:10s} " + "  ".join(
            f"{m} {d[m]['mean']:.6f}" if m in d else f"{m} -" for m in METRICS))
    print("\n=== Ecarts apparies vs base384 (n=6, negatif = meilleur) ===")
    for label, table in (("APPARIE", out["comparisons"]),
                         ("REPLICATION (graines hors 0-5)", out["comparisons_replication"])):
        print(f"\n=== {label} vs base384 (negatif = meilleur) ===")
        for name, comp in table.items():
            for m in METRICS:
                if m not in comp:
                    continue
                s = comp[m]
                print(f"{name:22s} {m:10s} delta {s['mean_delta']:+.6f} SE {s['se']:.6f} "
                      f"t={s['t']:+.2f} p={s['p']:.4f} {s['wins']}/{s['n']} "
                      f"rel {s['rel_pct']:+.3f}% seeds={s['seeds']}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default=DEFAULT_ARMS)
    ap.add_argument("--seeds", default=",".join(str(s) for s in SEEDS))
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--single", action="store_true")
    ap.add_argument("--arm", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--aggregate-only", action="store_true")
    args = ap.parse_args()

    if args.aggregate_only:
        aggregate()
        return 0
    if args.single:
        if args.arm is None or args.seed is None:
            raise SystemExit("--single exige --arm et --seed")
        return run_single(args.arm, args.seed, args.steps, threads=1)

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    for a in arms:
        if a not in ARMS:
            raise SystemExit(f"bras inconnu {a!r} (choix : {ARMS})")
    jobs = [(a, s) for a in arms for s in seeds
            if not (OUT_DIR / f"{a}_s{s}.json").exists()]
    if not jobs:
        print("tous les runs existent deja ; agregat seul", flush=True)
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["PYTHONHASHSEED"] = "0"
    if args.workers <= 1:
        for a, s in jobs:
            r = subprocess.run([sys.executable, str(Path(__file__).resolve()),
                                "--single", "--arm", a, "--seed", str(s),
                                "--steps", str(args.steps)], env=env)
            if r.returncode != 0:
                raise SystemExit(f"echec {a} s{s} rc={r.returncode}")
    else:
        from concurrent.futures import ThreadPoolExecutor
        cmds = [(a, s) for a, s in jobs]
        def launch(job):
            a, s = job
            r = subprocess.run([sys.executable, str(Path(__file__).resolve()),
                                "--single", "--arm", a, "--seed", str(s),
                                "--steps", str(args.steps)], env=env)
            if r.returncode != 0:
                raise RuntimeError(f"echec {a} s{s} rc={r.returncode}")
            return (a, s)
        with ThreadPoolExecutor(max_workers=int(args.workers)) as ex:
            for a, s in ex.map(launch, cmds):
                print(f"[fini] {a} s{s}", flush=True)
    aggregate()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
