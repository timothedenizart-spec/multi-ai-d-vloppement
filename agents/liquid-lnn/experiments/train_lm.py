"""Entraînement d'un bras (compréhension, famille a).

Exemple :
  python3 -m experiments.train_lm --arm read4 --steps 700 --seed 1234

Mesures écrites : results/comprehension.csv (BPC val/test) et results/compute.csv
(paramètres, s/pas, pic RSS, norme de gradient max, instabilité).
Un seul bras à la fois : le script est mono-processus, mono-thread maitrisé.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pulse_lnn.model import TinyLM, ModelConfig, lm_loss  # noqa: E402
from pulse_lnn.tokenizer import BPETokenizer  # noqa: E402
from pulse_lnn.utils import PeakRSS, append_csv, rss_mb, set_seed  # noqa: E402

ARMS = {
    "base":    dict(mode="base",    units=4),
    "placebo": dict(mode="placebo", units=4),
    "read4":   dict(mode="read",    units=4),
    "loop4":   dict(mode="loop",    units=4),
    "read16":  dict(mode="read",    units=16),
    "loose4":  dict(mode="loose",   units=4),
}

DATA = "data/corpus"

def get_data(n_merges: int = 256) -> dict:
    """Corpus français naturel (Project Gutenberg) préparé par experiments/fetch_corpus.py."""
    tok_path = os.path.join(DATA, "bpe.json")
    txt = {}
    for split in ("train", "val", "test"):
        p = os.path.join(DATA, f"{split}.txt")
        if not os.path.exists(p):
            raise FileNotFoundError(
                f"{p} absent : lancez python3 -m experiments.fetch_corpus")
        with open(p, encoding="utf-8") as f:
            txt[split] = f.read()

    if not os.path.exists(tok_path):
        tok = BPETokenizer(n_merges)
        tok.train(txt["train"])
        tok.save(tok_path)
    tok = BPETokenizer.load(tok_path)
    ids = {k: torch.tensor(tok.encode(v), dtype=torch.long) for k, v in txt.items()}
    chars = {k: len(v) for k, v in txt.items()}
    tok_per_char = {k: len(ids[k]) / chars[k] for k in txt}
    return dict(tok=tok, ids=ids, chars=chars, tpc=tok_per_char)


def batch_from(ids: torch.Tensor, batch: int, seqlen: int, gen: torch.Generator):
    ix = torch.randint(0, len(ids) - seqlen - 1, (batch,), generator=gen)
    return torch.stack([ids[i:i + seqlen + 1] for i in ix])


@torch.no_grad()
def evaluate(model, ids, tpc, batch=32, seqlen=96, n_batches=12, gen=None) -> float:
    model.eval()
    gen = gen or torch.Generator().manual_seed(7)
    tot, chars = 0.0, 0.0
    for _ in range(n_batches):
        x = batch_from(ids, batch, seqlen, gen)
        loss = lm_loss(model(x), x)
        nt = (x.shape[1] - 1) * x.shape[0]
        tot += float(loss) * nt
        chars += nt / tpc
    model.train()
    return (tot / chars) / math.log(2)  # bits par caractère


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=list(ARMS))
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seqlen", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--d-emb", type=int, default=64)
    ap.add_argument("--d-hidden", type=int, default=96)
    ap.add_argument("--placebo-mid", type=int, default=0,
                    help="largeur du MLP placebo (0 = apparié à read4)")
    ap.add_argument("--tag", default="", help="nom de bras pour le checkpoint et les CSV")
    args = ap.parse_args()
    args.tag = args.tag or args.arm

    torch.set_num_threads(args.threads)
    set_seed(args.seed)
    t0 = time.perf_counter()
    data = get_data()
    V = data["tok"].vocab_size
    spec = ARMS[args.arm]
    model = TinyLM(ModelConfig(vocab_size=V, mode=spec["mode"], liquid_units=spec["units"],
                               d_emb=args.d_emb, d_hidden=args.d_hidden,
                               placebo_mid=args.placebo_mid))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.1)
    gen = torch.Generator().manual_seed(args.seed)

    print(f"[{args.tag}] V={V} params={model.n_params()} liquid={model.liquid_params()}",
          flush=True)

    grad_max, step_times, unstable = 0.0, [], False
    curve = []
    for step in range(1, args.steps + 1):
        ts = time.perf_counter()
        x = batch_from(data["ids"]["train"], args.batch, args.seqlen, gen)
        loss = lm_loss(model(x), x)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        grad_max = max(grad_max, gn)
        if not math.isfinite(float(loss.detach())) or not math.isfinite(gn):
            unstable = True
            print(f"[{args.arm}] instable au pas {step}", flush=True)
            break
        opt.step()
        sched.step()
        step_times.append(time.perf_counter() - ts)
        if step % 50 == 0:
            print(f"[{args.arm}] step {step} loss {float(loss):.3f} grad {gn:.2f}", flush=True)
        if step in (args.steps // 3, 2 * args.steps // 3):
            bpc_v = evaluate(model, data["ids"]["val"], data["tpc"]["val"])
            curve.append((step, round(bpc_v, 4)))
            print(f"[{args.arm}] step {step} bpc_val {bpc_v:.4f}", flush=True)

    bpc_val = evaluate(model, data["ids"]["val"], data["tpc"]["val"], n_batches=30)
    bpc_test = evaluate(model, data["ids"]["test"], data["tpc"]["test"], n_batches=30)
    med = sorted(step_times[len(step_times) // 2:])[len(step_times[len(step_times) // 2:]) // 2]
    peak = PeakRSS().read()
    wall = time.perf_counter() - t0

    os.makedirs("results/ckpt", exist_ok=True)
    torch.save({"cfg": model.cfg.__dict__, "state": model.state_dict()},
               f"results/ckpt/{args.tag}_s{args.seed}.pt")

    print(f"[{args.arm}] BPC val {bpc_val:.4f} test {bpc_test:.4f} "
          f"s/step {med:.3f} peakRSS {peak:.0f}MB grad_max {grad_max:.2f}", flush=True)

    append_csv("results/comprehension_r2.csv", {
        "arm": args.tag, "mode": spec["mode"], "units": spec["units"],
        "seed": args.seed, "steps": args.steps, "batch": args.batch,
        "seqlen": args.seqlen, "params": model.n_params(),
        "liquid_params": model.liquid_params(),
        "bpc_val": round(bpc_val, 4), "bpc_test": round(bpc_test, 4),
        "bpc_val_curve": json.dumps(curve), "unstable": unstable,
        "wall_s": round(wall, 1),
    })
    append_csv("results/compute_r2.csv", {
        "arm": args.tag, "seed": args.seed, "params": model.n_params(),
        "liquid_params": model.liquid_params(), "placebo_mid": model.cfg.placebo_mid,
        "d_emb": args.d_emb, "d_hidden": args.d_hidden,
        "sec_per_step_median": round(med, 4), "steps": args.steps,
        "peak_rss_mb": round(peak, 1), "rss_end_mb": round(rss_mb(), 1),
        "grad_norm_max": round(grad_max, 3), "diverged": unstable,
        "threads": args.threads, "wall_s": round(wall, 1),
    })


if __name__ == "__main__":
    main()
