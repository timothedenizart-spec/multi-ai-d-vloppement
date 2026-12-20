"""Profil leger d'un pas reel : sections et cout des boucles Python (lecture seule)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve()
SRC = HERE.parents[1] / "src"
sys.path.insert(0, str(SRC))

import phase1_train as p1  # noqa: E402
from optimisations import Optimisations, parser_leveaux  # noqa: E402
from systeme_common import ASSETS, load_tokenizer, rss_mo  # noqa: E402
from systeme_model import build_extended  # noqa: E402
from systeme_corpus import ShardedCorpus  # noqa: E402
from sgjepa_data import word_index_batch, pool_word_tensor  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--leveaux", default="tout")
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--start-step", type=int, default=1000)
    ap.add_argument("--corpus", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    torch.set_num_threads(1)
    model, _, _ = build_extended(seed=0)
    tok = load_tokenizer()
    model.set_tok(tok)
    model.train()
    labels = torch.tensor(json.loads((ASSETS / "task_labels_v3.json").read_text(encoding="utf-8"))["labels"],
                          dtype=torch.long)
    proj = p1.jepa_projection(0)
    corpus_path = Path(args.corpus) if args.corpus else (
        SRC.parent / "work" / "shards" / "frwiki_livres_100m")
    if not (corpus_path / "manifest.json").exists():
        corpus_path = SRC.parents[3] / "systeme-deux-phases" / "agents" / "systeme-deux-phases" / "work" / "shards" / "frwiki_livres_100m"
    corpus = ShardedCorpus(corpus_path)
    opts, groups = p1.make_optimizers(model, 3e-3, 0.01)
    active = ["socle", "pont_v6", "jepa", "reconnaissance"]
    optl = Optimisations(parser_leveaux(args.leveaux)).activer(model, groups)
    acc = {}
    times = []

    def add(k, dt):
        acc[k] = acc.get(k, 0.0) + dt

    try:
        for k in range(args.warmup + args.steps):
            step = args.start_step + k
            t0 = time.perf_counter()
            t = time.perf_counter()
            x, y, yl = corpus.batch(step, 0, 8, 128)
            add("batch", time.perf_counter() - t)
            for o in opts.values():
                o.zero_grad(set_to_none=True)
            t = time.perf_counter()
            wi, nw = word_index_batch(x, tok)
            add("word_index_batch", time.perf_counter() - t)
            t = time.perf_counter()
            out = model(x, word_index=wi, return_internals=True)
            add("forward_modele", time.perf_counter() - t)
            t = time.perf_counter()
            logits = out["logits"]
            l_lm = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
            add("l_lm", time.perf_counter() - t)
            t = time.perf_counter()
            kl = out["key_task_logits"]
            l_rec = torch.nn.functional.cross_entropy(kl.reshape(-1, kl.shape[-1]), labels[y].reshape(-1))
            add("l_rec", time.perf_counter() - t)
            t = time.perf_counter()
            proj_tok = proj[x]
            tgt_w, valid_t, _ = pool_word_tensor(proj_tok, wi, nw)
            tgt_w = torch.nn.functional.normalize(tgt_w, dim=-1)
            add("jepa_cible", time.perf_counter() - t)
            t = time.perf_counter()
            z_w = out["z_words"]
            b, w, _ = z_w.shape
            c_seq = torch.zeros(b, w, 40, dtype=z_w.dtype)
            c_seq[..., 1] = 1.0
            c = model.jepa_action(c_seq)
            pred, _ = model.jepa_predictor(z_w, c)
            add("jepa_gru", time.perf_counter() - t)
            t = time.perf_counter()
            pred_n = torch.nn.functional.normalize(pred[:, :-1], dim=-1)
            mse = (pred_n - tgt_w[:, 1:]).pow(2).mean(dim=-1)
            mask = (out["word_valid"][:, :-1] & valid_t[:, 1:]).to(mse.dtype)
            l_jepa = (mse * mask).sum() / mask.sum().clamp(min=1.0)
            add("jepa_mse", time.perf_counter() - t)
            total = l_lm + 0.1 * l_rec + 0.1 * l_jepa
            t = time.perf_counter()
            total.backward()
            add("backward", time.perf_counter() - t)
            t = time.perf_counter()
            gstats = {name: p1.grad_stats(groups[name]) for name in groups}
            add("grad_stats", time.perf_counter() - t)
            t = time.perf_counter()
            p1.clip_groups(groups, active, 1.0)
            add("clip", time.perf_counter() - t)
            t = time.perf_counter()
            for o in opts.values():
                o.step()
            add("opt_step", time.perf_counter() - t)
            dt = time.perf_counter() - t0
            if k >= args.warmup:
                times.append(dt)
    finally:
        optl.fermer()
    n = args.steps + args.warmup
    res = {
        "leveaux": list(optl.leveaux), "steps": args.steps, "warmup": args.warmup,
        "secondes_par_pas": round(sum(times) / len(times), 4),
        "jetons_par_seconde": round(1024.0 / (sum(times) / len(times)), 1),
        "rss_mo": rss_mo(),
        "sections_ms_moyenne": {k: round(v * 1000 / n, 2) for k, v in acc.items()},
    }
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
