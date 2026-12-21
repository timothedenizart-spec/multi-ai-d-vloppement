"""Banc reel systeme-deux-phases : identite au bit pres et duree par levier.

Construit le modele reel (poids ref_v6), execute les memes pas que
phase1_train.py avec ou sans leviers, puis compare :
  - SHA256 de l'etat du modele (tous tenseurs/buffers),
  - SHA256 de l'etat des 3 optimiseurs AdamW,
  - pertes l_lm / l_rec / l_jepa / total au bit pres,
  - normes et nombres d'elements non nuls des gradients par groupe.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

import torch

WORKSPACE = Path(__file__).resolve().parents[4]
SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

import phase1_train as p1  # noqa: E402
from optimisations import Optimisations, parser_leveaux  # noqa: E402
from systeme_common import ASSETS, load_tokenizer, rss_mo, state_hash  # noqa: E402
from systeme_model import build_extended  # noqa: E402
from systeme_corpus import ShardedCorpus  # noqa: E402


def hash_structure(obj) -> str:
    h = hashlib.sha256()

    def rec(o, path: str) -> None:
        if torch.is_tensor(o):
            h.update(path.encode())
            h.update(str(tuple(o.shape)).encode())
            h.update(str(o.dtype).encode())
            h.update(o.detach().contiguous().numpy().tobytes())
        elif isinstance(o, dict):
            for k in sorted(o, key=str):
                rec(o[k], path + "/" + str(k))
        elif isinstance(o, (list, tuple)):
            for i, v in enumerate(o):
                rec(v, path + f"/{i}")
        else:
            h.update(path.encode())
            h.update(repr(o).encode())

    rec(obj, "")
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--leveaux", default="")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--start-step", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--corpus", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    leveaux = parser_leveaux(args.leveaux)
    torch.set_num_threads(args.threads)
    model, _, _ = build_extended(seed=args.seed)
    tok = load_tokenizer()
    model.set_tok(tok)
    model.train()
    labels = torch.tensor(json.loads((ASSETS / "task_labels_v3.json").read_text(encoding="utf-8"))["labels"],
                          dtype=torch.long)
    proj = p1.jepa_projection(args.seed)
    if args.corpus:
        corpus_root = Path(args.corpus)
    else:
        corpus_root = SRC.parent / "work" / "shards" / "frwiki_livres_100m"
        if not (corpus_root / "manifest.json").exists():
            corpus_root = WORKSPACE / "systeme-deux-phases" / "agents" / "systeme-deux-phases" / "work" / "shards" / "frwiki_livres_100m"
    corpus = ShardedCorpus(corpus_root)
    opts, groups = p1.make_optimizers(model, 3e-3, 0.01)
    active = ["socle", "pont_v6", "jepa", "reconnaissance"]

    opt = Optimisations(leveaux).activer(model, groups)
    records = []
    times = []
    try:
        n_total = args.warmup + args.steps
        for k in range(n_total):
            step = args.start_step + k
            t0 = time.perf_counter()
            x, y, _ = corpus.batch(step, args.seed, 8, 128)
            for o in opts.values():
                o.zero_grad(set_to_none=True)
            l_lm, l_rec, l_jepa = p1.compute_losses(model, x, y, labels, proj)
            total = l_lm + 0.1 * l_rec + 0.1 * l_jepa
            if not bool(torch.isfinite(total)):
                raise RuntimeError(f"perte non finie au pas {step}: {float(total)}")
            total.backward()
            gstats = {name: p1.grad_stats(groups[name]) for name in groups}
            p1.clip_groups(groups, active, 1.0)
            for o in opts.values():
                o.step()
            dt = time.perf_counter() - t0
            if k >= args.warmup:
                times.append(dt)
                records.append({
                    "step": step,
                    "l_lm": float(l_lm.detach()),
                    "l_rec": float(l_rec.detach()),
                    "l_jepa": float(l_jepa.detach()),
                    "total": float(total.detach()),
                    "gardiens": gstats,
                })
    finally:
        opt.fermer()
    model_sha = state_hash(model)
    opt_sha = hash_structure({k: o.state_dict() for k, o in opts.items()})
    losses_payload = json.dumps(records, sort_keys=True).encode()
    res = {
        "leveaux": list(leveaux),
        "steps": args.steps, "warmup": args.warmup, "start_step": args.start_step,
        "seed": args.seed, "threads": args.threads,
        "model_sha256": model_sha, "optimizers_sha256": opt_sha,
        "pertes_sha256": hashlib.sha256(losses_payload).hexdigest(),
        "secondes_par_pas_median": round(statistics.median(times), 4),
        "secondes_par_pas_moyenne": round(statistics.mean(times), 4),
        "secondes_par_pas_min": round(min(times), 4),
        "jetons_par_seconde": round(1024.0 / statistics.median(times), 1),
        "step_times_s": [round(t, 4) for t in times],
        "rss_mo": rss_mo(),
        "records": records,
    }
    if args.out:
        Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("leveaux", "steps", "threads", "model_sha256",
                                          "optimizers_sha256", "pertes_sha256",
                                          "secondes_par_pas_median", "secondes_par_pas_moyenne",
                                          "jetons_par_seconde", "rss_mo")}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
