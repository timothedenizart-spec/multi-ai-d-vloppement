"""Profil reel d'un pas d'entrainement systeme-deux-phases (lecture seule).

Ne touche pas au run en cours : construit le modele depuis les poids ref_v6,
charge le corpus en lecture et execute quelques pas avec les memes fonctions
que phase1_train.py. Chronometre chaque section et produit un tableau des
operateurs torch principaux.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

WORKSPACE = Path(__file__).resolve().parents[4]
SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

import phase1_train as p1  # noqa: E402
from systeme_common import ASSETS, load_tokenizer, rss_mo  # noqa: E402
from systeme_model import build_extended  # noqa: E402
from systeme_corpus import ShardedCorpus  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--profiler", action="store_true")
    ap.add_argument("--leveaux", default="")
    ap.add_argument("--out", default=None)
    ap.add_argument("--corpus", default=str(WORKSPACE / "systeme-deux-phases" / "agents" / "systeme-deux-phases" / "work" / "shards" / "frwiki_livres_100m"))
    args = ap.parse_args()
    torch.set_num_threads(1)
    model, payload, _ = build_extended(seed=0)
    tok = load_tokenizer()
    model.set_tok(tok)
    model.train()
    labels = torch.tensor(json.loads((ASSETS / "task_labels_v3.json").read_text(encoding="utf-8"))["labels"],
                          dtype=torch.long)
    proj = p1.jepa_projection(0)
    corpus = ShardedCorpus(args.corpus)
    opts, groups = p1.make_optimizers(model, 3e-3, 0.01)
    active = ["socle", "pont_v6", "jepa", "reconnaissance"]
    from optimisations import Optimisations, parser_leveaux
    optl = Optimisations(parser_leveaux(args.leveaux)).activer(model, groups)

    sections = ["batch", "zero_grad", "forward", "losses", "backward",
                "grad_stats", "clip", "opt_step"]
    acc = {k: 0.0 for k in sections}
    total = 0.0

    def one_step(step: int) -> float:
        nonlocal total
        t_all = time.perf_counter()
        t0 = time.perf_counter()
        x, y, _ = corpus.batch(step, 0, 8, 128)
        t1 = time.perf_counter(); acc["batch"] += t1 - t0
        for opt in opts.values():
            opt.zero_grad(set_to_none=True)
        t2 = time.perf_counter(); acc["zero_grad"] += t2 - t1
        out = model(x, return_internals=True)
        t3 = time.perf_counter(); acc["forward"] += t3 - t2
        logits = out["logits"]
        import torch.nn.functional as F
        l_lm = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        key_logits = out["key_task_logits"]
        l_rec = F.cross_entropy(key_logits.reshape(-1, key_logits.shape[-1]), labels[y].reshape(-1))
        wi = out.get("word_index")
        if wi is None:
            from sgjepa_data import word_index_batch
            wi, n_words = word_index_batch(x, model.tok)
        else:
            n_words = max(int(wi.max().item()) + 1, 1)
        proj_tok = proj[x]
        from sgjepa_data import pool_word_tensor
        tgt_w, valid_t, _ = pool_word_tensor(proj_tok, wi, n_words)
        tgt_w = F.normalize(tgt_w, dim=-1)
        z_w = out["z_words"]
        b, w, _ = z_w.shape
        from actions import D_COND, ID_IDENTITE
        c_seq = torch.zeros(b, w, D_COND, dtype=z_w.dtype)
        c_seq[..., ID_IDENTITE] = 1.0
        c = model.jepa_action(c_seq)
        pred, _ = model.jepa_predictor(z_w, c)
        if w > 1:
            pred_n = F.normalize(pred[:, :-1], dim=-1)
            mse = (pred_n - tgt_w[:, 1:]).pow(2).mean(dim=-1)
            mask = (out["word_valid"][:, :-1] & valid_t[:, 1:]).to(mse.dtype)
            l_jepa = (mse * mask).sum() / mask.sum().clamp(min=1.0)
        else:
            l_jepa = (pred * 0.0).sum()
        loss = l_lm + 0.1 * l_rec + 0.1 * l_jepa
        t4 = time.perf_counter(); acc["losses"] += t4 - t3
        loss.backward()
        t5 = time.perf_counter(); acc["backward"] += t5 - t4
        gstats = {name: p1.grad_stats(groups[name]) for name in groups}
        t6 = time.perf_counter(); acc["grad_stats"] += t6 - t5
        p1.clip_groups(groups, active, 1.0)
        t7 = time.perf_counter(); acc["clip"] += t7 - t6
        for opt in opts.values():
            opt.step()
        t8 = time.perf_counter(); acc["opt_step"] += t8 - t7
        total += t8 - t_all
        return float(loss.detach())

    for s in range(args.warmup):
        one_step(1000 + s)
    for k in acc:
        acc[k] = 0.0
    total = 0.0
    losses = []
    step_times = []
    if args.profiler:
        with profile(activities=[ProfilerActivity.CPU]) as prof:
            for s in range(args.steps):
                t0 = time.perf_counter()
                losses.append(one_step(1000 + args.warmup + s))
                step_times.append(time.perf_counter() - t0)
        table = prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=35)
    else:
        for s in range(args.steps):
            t0 = time.perf_counter()
            losses.append(one_step(1000 + args.warmup + s))
            step_times.append(time.perf_counter() - t0)
        table = ""
    n = args.steps
    dur = sum(step_times)
    out = {
        "steps": n, "warmup": args.warmup, "threads": torch.get_num_threads(),
        "secondes_par_pas": round(dur / n, 4),
        "jetons_par_seconde": round(1024.0 * n / dur, 1),
        "rss_mo": rss_mo(),
        "step_times_s": [round(t, 4) for t in step_times],
        "sections_ms_moyenne": {k: round(v * 1000.0 / n, 2) for k, v in acc.items()},
        "sections_part_pct": {k: round(100.0 * v / max(dur, 1e-9), 1) for k, v in acc.items()},
        "losses": losses,
        "profiler_top": table,
    }
    optl.fermer()
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("steps", "threads", "secondes_par_pas",
                                          "jetons_par_seconde", "rss_mo", "step_times_s",
                                          "sections_ms_moyenne", "sections_part_pct")},
                     ensure_ascii=False, indent=2))
    if table:
        print(table)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
