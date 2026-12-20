"""Detail du temps par sous-bloc (forward) et par perte (backward), lecture seule."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

WORKSPACE = Path(__file__).resolve().parents[4]
SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

import phase1_train as p1  # noqa: E402
from systeme_common import ASSETS, load_tokenizer, rss_mo  # noqa: E402
from systeme_model import build_extended  # noqa: E402
from systeme_corpus import ShardedCorpus  # noqa: E402
from sgjepa_data import pool_word_tensor, word_index_batch  # noqa: E402


def main() -> int:
    torch.set_num_threads(1)
    model, _, _ = build_extended(0)
    tok = load_tokenizer()
    model.set_tok(tok)
    model.train()
    labels = torch.tensor(json.loads((ASSETS / "task_labels_v3.json").read_text(encoding="utf-8"))["labels"],
                          dtype=torch.long)
    proj = p1.jepa_projection(0)
    corpus_root = SRC.parent / "work" / "shards" / "frwiki_livres_100m"
    if not (corpus_root / "manifest.json").exists():
        corpus_root = WORKSPACE / "systeme-deux-phases" / "agents" / "systeme-deux-phases" / "work" / "shards" / "frwiki_livres_100m"
    corpus = ShardedCorpus(corpus_root)
    opts, groups = p1.make_optimizers(model, 3e-3, 0.01)
    active = ["socle", "pont_v6", "jepa", "reconnaissance"]

    # Timers par module (forward), via hooks.
    times: dict[str, float] = {}
    depth = [0]

    def hook_factory(name):
        def pre(mod, inp):
            depth[0] += 1
            mod.__dict__["_t_in"] = time.perf_counter()
        def post(mod, inp, out):
            t = time.perf_counter()
            dt = t - mod.__dict__.get("_t_in", t)
            if depth[0] <= 2:
                times[name] = times.get(name, 0.0) + dt
            depth[0] -= 1
        return pre, post

    named = {
        "delta": model.base.memory.delta, "ngram": model.base.memory.ngram,
        "key": model.key, "mlp": model.mlp, "ctm": model.base.ctm,
        "refine": model.base.refine, "adapter": model.base.adapter,
        "head": model.base.head, "jepa_action": model.jepa_action,
        "jepa_predictor": model.jepa_predictor,
    }
    for name, mod in named.items():
        if mod is None:
            continue
        pre, post = hook_factory(name)
        mod.register_forward_pre_hook(pre)
        mod.register_forward_hook(post)
    # deep submodules for jepa_predictor layers
    for i, layer in enumerate(model.jepa_predictor.layers):
        pre, post = hook_factory(f"jepa_gru_layer{i}")
        layer.register_forward_pre_hook(pre)
        layer.register_forward_hook(post)

    steps = 3
    totals = {"forward": 0.0, "losses": 0.0, "backward": 0.0, "total": 0.0}
    bwd_split = {"l_lm": 0.0, "l_rec": 0.0, "l_jepa": 0.0}
    for s in range(steps + 1):
        times.clear()
        x, y, _ = corpus.batch(1000 + s, 0, 8, 128)
        t0 = time.perf_counter()
        out = model(x, return_internals=True)
        t1 = time.perf_counter()
        logits = out["logits"]
        l_lm = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        kl = out["key_task_logits"]
        l_rec = F.cross_entropy(kl.reshape(-1, kl.shape[-1]), labels[y].reshape(-1))
        wi = out["word_index"]
        n_words = max(int(wi.max().item()) + 1, 1)
        tw, vt, _ = pool_word_tensor(proj[x], wi, n_words)
        tw = F.normalize(tw, dim=-1)
        zw = out["z_words"]
        b, w, _ = zw.shape
        c_seq = torch.zeros(b, w, 40, dtype=zw.dtype)
        c_seq[..., 14] = 1.0
        c = model.jepa_action(c_seq)
        pred, _ = model.jepa_predictor(zw, c)
        pn = F.normalize(pred[:, :-1], dim=-1)
        mse = (pn - tw[:, 1:]).pow(2).mean(dim=-1)
        mask = (out["word_valid"][:, :-1] & vt[:, 1:]).to(mse.dtype)
        l_jepa = (mse * mask).sum() / mask.sum().clamp(min=1.0)
        total = l_lm + 0.1 * l_rec + 0.1 * l_jepa
        t2 = time.perf_counter()
        for opt in opts.values():
            opt.zero_grad(set_to_none=True)
        total.backward()
        t3 = time.perf_counter()
        gstats = {name: p1.grad_stats(groups[name]) for name in groups}
        p1.clip_groups(groups, active, 1.0)
        for opt in opts.values():
            opt.step()
        t4 = time.perf_counter()
        if s == 0:
            continue
        totals["forward"] += t1 - t0
        totals["losses"] += t2 - t1
        totals["backward"] += t3 - t2
        totals["total"] += t4 - t0
        for k, v in times.items():
            totals[k] = totals.get(k, 0.0) + v
    # backward separe de chaque perte, sur un pas supplementaire sans step d'optimiseur
    x, y, _ = corpus.batch(2000, 0, 8, 128)
    opts_zero = lambda: [opt.zero_grad(set_to_none=True) for opt in opts.values()]
    opts_zero()
    out = model(x, return_internals=True)
    logits = out["logits"]
    l_lm = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
    kl = out["key_task_logits"]
    l_rec = F.cross_entropy(kl.reshape(-1, kl.shape[-1]), labels[y].reshape(-1))
    wi = out["word_index"]
    n_words = max(int(wi.max().item()) + 1, 1)
    tw, vt, _ = pool_word_tensor(proj[x], wi, n_words)
    tw = F.normalize(tw, dim=-1)
    zw = out["z_words"]
    b, w, _ = zw.shape
    c_seq = torch.zeros(b, w, 40, dtype=zw.dtype)
    c_seq[..., 14] = 1.0
    c = model.jepa_action(c_seq)
    pred, _ = model.jepa_predictor(zw, c)
    pn = F.normalize(pred[:, :-1], dim=-1)
    mse = (pn - tw[:, 1:]).pow(2).mean(dim=-1)
    mask = (out["word_valid"][:, :-1] & vt[:, 1:]).to(mse.dtype)
    l_jepa = (mse * mask).sum() / mask.sum().clamp(min=1.0)
    tb = time.perf_counter(); l_lm.backward(retain_graph=True); bwd_split["l_lm"] = time.perf_counter() - tb
    tb = time.perf_counter(); l_rec.backward(retain_graph=True); bwd_split["l_rec"] = time.perf_counter() - tb
    tb = time.perf_counter(); l_jepa.backward(); bwd_split["l_jepa"] = time.perf_counter() - tb
    n = steps
    res = {
        "steps": n, "threads": torch.get_num_threads(), "rss_mo": rss_mo(),
        "total_ms": round(1000 * totals["total"] / n, 1),
        "forward_ms": round(1000 * totals["forward"] / n, 1),
        "losses_ms": round(1000 * totals["losses"] / n, 1),
        "backward_ms": round(1000 * totals["backward"] / n, 1),
        "forward_modules_ms": {k: round(1000 * v / n, 1) for k, v in sorted(times.items(),
                                                                             key=lambda kv: -kv[1])},
        "backward_separe_ms": {k: round(1000 * v, 1) for k, v in bwd_split.items()},
    }
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
