"""Script unique — ajustements du noyau (mecanique interne du bloc-pont 48->384->48).

Protocole apparie identique a la verification independante (branche
freebuff/verification-sprint) :
- socle PULSE fige base_s{seed}.pt (605 538 parametres, 2800 pas) ;
- bloc-pont DenseBridgeMLP 48 -> 384 -> 48 (37 440 parametres) entraine seul ;
- 400 pas, lots token_batch(batch=8, seq=128, pas 2801..3200, seed=seed) ;
- AdamW lr 3e-3, wd 0.01, clip 1.0, 1 thread, graines 0..5 ;
- garde memoire 5.80 GiB ; chaque run <= 5 min ;
- evaluation : evaluate_phrases_batched identique, batch 16, eval(), no_grad,
  bancs independants bench/wiki_ext.csv (232 phrases, 10 800 jetons) et
  bench/wiki_large.csv (116 phrases, 4 611 jetons).

Bras (une seule modification isolee par bras, cout chiffre dans le RAPPORT) :
- base384   : controle (aucun ajustement).
- rmsnorm   : RMSNorm (sans centrage, sans biais) a la place de LayerNorm.
- nobias    : biais retires des deux couches lineaires du bloc (inp, out).
- tie       : poids d'entree et de sortie partages (out utilise inp.weight.T).
- relu2     : activation ReLU au carre a la place de GELU.
- softcap   : plafonnement des logits finaux : L -> 10 * tanh(L / 10).
- scalargate: porte de sortie scalaire (1 parametre) au lieu du vecteur 48.

Usage :
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python src/mesurer.py
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python src/mesurer.py --arms rmsnorm --seeds 0 --workers 1
  python src/mesurer.py --single --arm rmsnorm --seed 0
  python src/mesurer.py --aggregate-only

Prerequis locaux non commits : dossier sprint-ponts (assets tokenizer,
work/e10_tok.pt, work/base/base_s0..5.pt). Definir PULSE_SPRINT_DIR si besoin.
Les poids (work/) ne sont jamais ecrits dans le depot.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
AGENT = HERE.parent
WORKSPACE = HERE.parents[3]

ARMS = ("base384", "rmsnorm", "nobias", "tie", "relu2", "softcap", "scalargate")
SEEDS = (0, 1, 2, 3, 4, 5)
METRICS = ("wiki_ext", "wiki_large")
LR = 3e-3
STEPS = 400
START_BATCH = 2800
MEM_LIMIT_GIB = 5.80
SOFTCAP = 10.0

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
    """Tue le processus (code 42) si le RSS depasse 5,80 Go."""

    def __init__(self, label: str, limit_gib: float = MEM_LIMIT_GIB):
        self.label = label
        self.limit = float(limit_gib)
        self.peak = 0.0
        import threading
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
                print(f"[MEMORY GUARD] {self.label}: RSS {rss:.3f} > {self.limit:.2f}", flush=True)
                os._exit(42)
            self._stop.wait(0.05)

    def __enter__(self) -> "MemoryGuard":
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)
        import psutil
        self.peak = max(self.peak, psutil.Process().memory_info().rss / (1024 ** 3))


class RMSNorm(nn.Module):
    """Normalisation racine-moyenne-carree, sans centrage ni biais."""

    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight


class NoyauPulse(nn.Module):
    """Socle PULSE fige + bloc-pont a mecanique interne modifiee (un seul ecart)."""

    def __init__(self, base: nn.Module, arm: str = "base384"):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(f"bras inconnu {arm!r} (choix : {ARMS})")
        self.arm = arm
        # Meme construction / memes tirages RNG que le controle base384.
        self.inner = PulseSprint(base, variant="base384", hidden=384)
        self.base = self.inner.base
        self.mlp = self.inner.mlp
        self.d_model = base.d_model
        if arm == "rmsnorm":
            self.mlp.norm = RMSNorm(self.d_model)
        elif arm == "nobias":
            self.mlp.inp.bias = None
            self.mlp.out.bias = None
        elif arm == "tie":
            # out.weight n'est plus utilise ni optimise : il est retire des params.
            self.mlp.out.weight.requires_grad_(False)
        elif arm == "scalargate":
            self.mlp.gate = nn.Parameter(torch.tensor(0.1))

    def bridge_params(self) -> list[nn.Parameter]:
        params = list(self.mlp.parameters())
        if self.arm == "tie":
            params = [p for p in params if p is not self.mlp.out.weight]
        return params

    def _act(self, x: torch.Tensor) -> torch.Tensor:
        if self.arm == "relu2":
            return F.relu(x).square()
        return F.gelu(x)

    def _block(self, h: torch.Tensor) -> torch.Tensor:
        mlp = self.mlp
        hn = mlp.norm(h)
        x = self._act(mlp.inp(hn))
        if self.arm == "tie":
            delta = F.linear(x, mlp.inp.weight.t()) + mlp.out.bias
        else:
            delta = mlp.out(x)
        return mlp.gate * delta

    def forward(self, x: torch.Tensor) -> dict:
        h = self.base.emb(x)
        h = h + self.base.memory(h)
        h = h + self._block(h)
        ctm = self.base.ctm(h)
        h = h + ctm["latents"][:, -1]
        h = self.base.refine(h, detach_between_steps=True)["out"]
        for k, (branch, gate) in enumerate(zip(self.base.branches, self.base.gates)):
            h = h + gate * branch(self.base.ortho.project_out(h, n_locked=k))
        if self.base.adapter is not None:
            h = h + self.base.adapter(h)
        logits = self.base.head(self.base.norm(h)) + self.base.aux_scale * ctm["logits"].mean(dim=1)
        if self.arm == "softcap":
            logits = SOFTCAP * torch.tanh(logits / SOFTCAP)
        return {"logits": logits}

    def param_counts(self) -> dict:
        base = int(sum(p.numel() for p in self.base.parameters()))
        bridge = int(sum(p.numel() for p in self.bridge_params()))
        return {"base": base, "bridge": bridge, "total": base + bridge}


def load_rows(name: str) -> list[dict]:
    path = AGENT / "bench" / f"{name}.csv"
    if not path.exists():
        cand = []
        if os.environ.get("PULSE_BENCH_DIR"):
            cand.append(Path(os.environ["PULSE_BENCH_DIR"]))
        cand.append(AGENT.parent / "verification-sprint" / "agents" / "verification-sprint" / "bench")
        for d in cand:
            if (d / f"{name}.csv").exists():
                path = d / f"{name}.csv"
                break
    return list(csv.DictReader(path.open(encoding="utf-8")))


def load_assets():
    bpe = BPETokenizer.load(SPRINT / "assets" / "e10_bpe1024.json")
    tok = BPECharFallback.load(SPRINT / "assets" / "e10_bpe1024_oov.json", bpe)
    data = TokenizedCorpus.load(SPRINT / "work" / "e10_tok.pt")
    return tok, data


def build_arm(seed: int, arm: str) -> NoyauPulse:
    payload = torch.load(SPRINT / "work" / "base" / f"base_s{seed}.pt",
                         map_location="cpu", weights_only=False)
    cfg = make_cfg(seed, max_steps=2800)
    base = build_model(cfg)
    base.load_state_dict(payload["model"], strict=True)
    base.eval()
    for p in base.parameters():
        p.requires_grad = False
    model = NoyauPulse(base, arm=arm)
    for p in model.base.parameters():
        p.requires_grad = False
    for p in model.bridge_params():
        p.requires_grad = True
    return model


def run_single(arm: str, seed: int, steps: int) -> int:
    torch.set_num_threads(1)
    tag = f"{arm}_s{seed}"
    t0 = time.time()
    with MemoryGuard(f"noyau_{tag}") as guard:
        model = build_arm(seed, arm)
        tok, data = load_assets()
        opt = torch.optim.AdamW([{"params": model.bridge_params(), "lr": LR}],
                                weight_decay=0.01)
        model.train()
        train_t0 = time.time()
        last_loss = float("nan")
        last_grad = float("nan")
        for step in range(1, steps + 1):
            x, y, _ = token_batch(data, 8, 128, START_BATCH + step, seed=seed)
            opt.zero_grad(set_to_none=True)
            logits = model(x)["logits"]
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
            loss.backward()
            last_grad = float(torch.nn.utils.clip_grad_norm_(model.bridge_params(), 1.0))
            opt.step()
            last_loss = float(loss.detach())
        train_seconds = time.time() - train_t0

        benches = {m: load_rows(m) for m in METRICS}
        model.eval()
        ev = {}
        with torch.no_grad():
            for m, rows in benches.items():
                r = evaluate_phrases_batched(model, tok, rows, batch_size=16)
                ev[m] = {"bpc": r["test_bpc"], "tokens": r["test_tokens"],
                         "phrases": r["test_phrases"]}
        rec = {
            "arm": arm, "seed": seed, "params": model.param_counts(), "eval": ev,
            "train_seconds": train_seconds,
            "totals": {"seconds": time.time() - t0, "peak_rss_gib": guard.peak,
                       "wall_guard_ok": (time.time() - t0) <= 300.0},
            "last_train_loss": last_loss, "last_grad_norm": last_grad,
            "protocol": {"base": f"base_s{seed}.pt (2800 pas)",
                         "checkpoint": str(SPRINT / "work" / "base" / f"base_s{seed}.pt"),
                         "steps": steps, "start_batch": START_BATCH, "lr": LR,
                         "weight_decay": 0.01, "clip": 1.0, "batch_size": 8,
                         "seq_len": 128, "threads": 1,
                         "bench": "wiki_ext (232 / 10 800 jetons), wiki_large (116 / 4 611 jetons)"},
        }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{arm}_s{seed}.json"
    out.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[{arm} s{seed}] wiki_ext {ev['wiki_ext']['bpc']:.6f} "
          f"wiki_large {ev['wiki_large']['bpc']:.6f} train {train_seconds:.1f}s "
          f"total {rec['totals']['seconds']:.1f}s rss {guard.peak:.3f}", flush=True)
    return 0


def _paired(deltas: list[float], base_mean: float) -> dict:
    from scipy import stats
    import statistics
    n = len(deltas)
    mean = sum(deltas) / n
    sd = statistics.stdev(deltas) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n else float("nan")
    if se == 0.0:
        t = float("inf") if mean != 0 else 0.0
        p = 0.0 if mean != 0 else 1.0
    else:
        t = mean / se
        p = float(2.0 * stats.t.sf(abs(t), df=n - 1))
    return {"mean_delta": mean, "se": se, "t": t, "p": p,
            "wins": sum(1 for d in deltas if d < 0), "n": n,
            "rel_pct": 100.0 * mean / base_mean if base_mean else float("nan"),
            "deltas": deltas}


def _discover_seeds(arm: str) -> list[int]:
    seeds = []
    for p in OUT_DIR.glob(f"{arm}_s*.json"):
        try:
            seeds.append(int(p.stem.split("_s")[-1]))
        except ValueError:
            pass
    return sorted(seeds)


def aggregate() -> dict:
    arms_res = {}
    for arm in ARMS:
        rows = {}
        for seed in _discover_seeds(arm):
            p = OUT_DIR / f"{arm}_s{seed}.json"
            d = json.loads(p.read_text(encoding="utf-8"))
            rows[seed] = d["eval"]
        if not rows:
            continue
        primary = [s for s in sorted(rows) if s in SEEDS] or sorted(rows)
        arm_entry = {"seeds": sorted(rows), "primary_seeds": primary}
        for m in METRICS:
            vals = [rows[s][m]["bpc"] for s in primary]
            arm_entry[m] = {"mean": sum(vals) / len(vals),
                            "by_seed": {str(s): rows[s][m]["bpc"] for s in sorted(rows)}}
        first = json.loads((OUT_DIR / f"{arm}_s{sorted(rows)[0]}.json").read_text(encoding="utf-8"))
        arm_entry["params"] = first["params"]
        arms_res[arm] = arm_entry

    def compare(arm: str, base: dict, seed_list: list[int]) -> dict:
        comp = {}
        for m in METRICS:
            deltas = [arms_res[arm][m]["by_seed"][str(s)] - base[m]["by_seed"][str(s)]
                      for s in seed_list]
            base_mean = sum(base[m]["by_seed"][str(s)] for s in seed_list) / len(seed_list)
            comp[m] = _paired(deltas, base_mean)
            comp[m]["by_seed_arm"] = {str(s): arms_res[arm][m]["by_seed"][str(s)] for s in seed_list}
            comp[m]["by_seed_base"] = {str(s): base[m]["by_seed"][str(s)] for s in seed_list}
        return comp

    comparisons = {}
    replication = {}
    if "base384" in arms_res:
        base = arms_res["base384"]
        for arm in ARMS:
            if arm == "base384" or arm not in arms_res:
                continue
            common = [s for s in SEEDS
                      if s in arms_res[arm]["seeds"] and s in base["seeds"]]
            if common:
                comparisons[f"{arm} - base384"] = compare(arm, base, common)
            rep = [s for s in arms_res[arm]["seeds"]
                   if s >= 6 and s in base["seeds"]]
            if rep:
                replication[f"{arm} - base384"] = compare(arm, base, rep)
    out = {"arms": arms_res, "comparisons": comparisons, "replication": replication,
           "protocol": {"steps": STEPS, "seeds": list(SEEDS), "lr": LR,
                        "start_batch": START_BATCH, "threads": 1,
                        "mem_limit_gib": MEM_LIMIT_GIB,
                        "benches": list(METRICS)}}
    (OUT_DIR / "resume.json").write_text(json.dumps(out, indent=2, ensure_ascii=False),
                                        encoding="utf-8")
    print("\n=== Moyennes absolues (bpc) ===")
    for arm, d in arms_res.items():
        print(f"{arm:10s} " + "  ".join(f"{m} {d[m]['mean']:.6f}" for m in METRICS))
    print("\n=== Ecarts apparies vs base384 (graines 0..5, negatif = meilleur) ===")
    for name, comp in comparisons.items():
        for m in METRICS:
            s = comp[m]
            print(f"{name:22s} {m:10s} delta {s['mean_delta']:+.6f} SE {s['se']:.6f} "
                  f"t={s['t']:+.2f} p={s['p']:.4f} {s['wins']}/{s['n']} "
                  f"rel {s['rel_pct']:+.3f}%")
    if replication:
        print("\n=== Replication independante (graines 6..9) ===")
        for name, comp in replication.items():
            for m in METRICS:
                s = comp[m]
                print(f"{name:22s} {m:10s} delta {s['mean_delta']:+.6f} SE {s['se']:.6f} "
                      f"t={s['t']:+.2f} p={s['p']:.4f} {s['wins']}/{s['n']} "
                      f"rel {s['rel_pct']:+.3f}%")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default=",".join(ARMS))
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
        return run_single(args.arm, args.seed, args.steps)

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    for a in arms:
        if a not in ARMS:
            raise SystemExit(f"bras inconnu {a!r} (choix : {ARMS})")
    jobs = [(a, s) for a in arms for s in seeds]
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["PYTHONHASHSEED"] = "0"
    import subprocess
    if args.workers <= 1:
        for a, s in jobs:
            r = subprocess.run([sys.executable, str(Path(__file__).resolve()),
                                "--single", "--arm", a, "--seed", str(s),
                                "--steps", str(args.steps)], env=env)
            if r.returncode != 0:
                raise SystemExit(f"echec {a} s{s} rc={r.returncode}")
    else:
        from concurrent.futures import ThreadPoolExecutor

        def launch(job):
            a, s = job
            out = OUT_DIR / f"{a}_s{s}.json"
            if out.exists():
                return (a, s, 0)
            r = subprocess.run([sys.executable, str(Path(__file__).resolve()),
                                "--single", "--arm", a, "--seed", str(s),
                                "--steps", str(args.steps)], env=env)
            return (a, s, r.returncode)

        with ThreadPoolExecutor(max_workers=int(args.workers)) as ex:
            for a, s, rc in ex.map(launch, jobs):
                print(f"[fini] {a} s{s} rc={rc}", flush=True)
                if rc != 0:
                    raise RuntimeError(f"echec {a} s{s} rc={rc}")
    aggregate()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
