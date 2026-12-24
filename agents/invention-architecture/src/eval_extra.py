"""Validation avant intégration : Gutenberg val.txt, banc E1 copie, calibration.

- Gutenberg val.txt : mêmes fenêtres que token_val_windows / evaluate_val_batched de
  confirmation-v7 (seq 128, toutes les fenêtres 4101, batch 32), tokenizer e10_bpe1024.
- Banc E1 copie (socle-e1, pulse/tasks.py copy_task ; protocole experiments/e1_generation.py) :
  séquences tenues à l'écart (graines 9 000 000 + i, batch 16, longueur 33, 28 symboles,
  4 lots), exactitude teacher-forced et en génération libre.
- Calibration sur wiki_ext / wiki_large : bpc non lissé, entropie moyenne des logits
  (nats), confiance top-1 moyenne, exactitude top-1, ECE 15 bins.

Contrôle : chargé depuis les checkpoints v7 d_mlp384 existants (assemblage-v7 work/full).
ANTI : chargé depuis work/ckpt/v7full_{label}_s{seed}_final.pt (hors dépôt).
Aucun poids n'est écrit dans le dépôt.
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from common import (
    AGENT_DIR, MemoryGuard, evaluate_phrases_batched, load_bench_rows, load_inputs,
    make_cfg, peak_rss_gib, resolve_work_root, save_json,
)
from pulse.langue import build_model as build_pulse_model
from pulse import tasks as e1_tasks
from models_arch import PulseArch

LN2 = math.log(2.0)
E1_EVAL_SEED_BASE = 9_000_000
E1_N_EVAL = 4
E1_BATCH = 16
E1_LENGTH = 33
E1_SYMBOLS = e1_tasks.N_SYMBOLS


def find_ctrl_ckpt(seed: int) -> Path:
    """Checkpoint final du contrôle ls005 (label ctrl_val), sauvé hors dépôt."""
    c = AGENT_DIR / "work" / "ckpt" / f"v7full_ctrl_val_s{seed}_final.pt"
    if c.is_file():
        return c
    raise FileNotFoundError(f"checkpoint final ctrl ls005 introuvable: {c}")


def build_model(work_root: Path, seed: int, arm: str, ckpt: Path) -> PulseArch:
    payload = torch.load(work_root / "base" / f"base_s{seed}.pt", map_location="cpu",
                         weights_only=False)
    cfg = make_cfg(seed, max_steps=2800)
    base = build_pulse_model(cfg)
    base.load_state_dict(payload["model"], strict=True)
    base.eval()
    for p in base.parameters():
        p.requires_grad = False
    model = PulseArch(base, arm=("anti" if arm == "anti" else "ctrl"))
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = ck["model"]
    if arm == "ctrl":
        missing, unexpected = model.load_state_dict(sd, strict=False)
        allowed_missing = {"mlp.utility", "mlp.utility_steps", "mlp.meta_m", "mlp.prev_out"}
        if set(missing) - allowed_missing or unexpected:
            raise SystemExit(f"chargement ctrl inattendu: missing={missing} unexpected={unexpected}")
    else:
        model.load_state_dict(sd, strict=True)
    model.eval()
    return model


@torch.no_grad()
def eval_val(model, data, seq_len: int = 128, batch_size: int = 32) -> dict:
    """Copie de evaluate_val_batched de confirmation-v7 (toutes les fenêtres)."""
    model.eval()
    ids, lens = data.val_ids, data.val_lens
    n_windows = ids.numel() // (seq_len + 1)
    count = n_windows
    starts = [int(i * n_windows / count) * (seq_len + 1) for i in range(count)]
    xs = torch.stack([ids[s : s + seq_len] for s in starts])
    ys = torch.stack([ids[s + 1 : s + seq_len + 1] for s in starts])
    yls = torch.stack([lens[s + 1 : s + seq_len + 1] for s in starts])
    total_nll = 0.0
    total_tokens = 0
    total_chars = 0
    t0 = time.time()
    for i in range(0, count, batch_size):
        x = xs[i : i + batch_size]
        y = ys[i : i + batch_size]
        yl = yls[i : i + batch_size]
        logits = model(x)["logits"]
        nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1),
                              reduction="sum")
        total_nll += float(nll)
        total_tokens += int(y.numel())
        total_chars += int(yl.sum())
    return {
        "val_bpc": total_nll / (total_chars * LN2),
        "val_loss": total_nll / max(total_tokens, 1),
        "val_tokens": total_tokens,
        "val_chars": total_chars,
        "windows": count,
        "seconds": time.time() - t0,
    }


@torch.no_grad()
def eval_calibrated(model, tok, rows: list[dict], batch_size: int = 16) -> dict:
    """bpc + calibration (entropie des logits, ECE 15 bins) sur un banc de phrases."""
    model.eval()
    items = []
    for row in rows:
        ids, lens = tok.encode_with_lengths(row["text"])
        items.append((ids[:-1], ids[1:], lens[1:]))
    items.sort(key=lambda z: len(z[0]))
    total_nll = 0.0
    total_chars = total_tokens = 0
    ent_sum = 0.0
    maxp_sum = 0.0
    correct = 0
    bins = 15
    bin_conf = [0.0] * bins
    bin_acc = [0.0] * bins
    bin_n = [0] * bins
    t0 = time.time()
    for i in range(0, len(items), batch_size):
        chunk = items[i : i + batch_size]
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
        probs = logp.exp()
        ent = -(probs * logp).sum(dim=-1)
        maxp, pred = probs.max(dim=-1)
        n_real = int(real.sum())
        total_nll += float((nll_tok * real).sum())
        total_tokens += n_real
        total_chars += int(yl.sum())
        ent_sum += float((ent * real).sum())
        maxp_sum += float((maxp * real).sum())
        corr = ((pred == y) & real)
        correct += int(corr.sum())
        conf_r = maxp[real].reshape(-1)
        acc_r = corr[real].reshape(-1).float()
        idx = torch.clamp((conf_r * bins).long(), 0, bins - 1)
        for b in range(bins):
            m = idx == b
            n = int(m.sum())
            if n:
                bin_conf[b] += float(conf_r[m].sum())
                bin_acc[b] += float(acc_r[m].sum())
                bin_n[b] += n
    ece = sum(abs(bin_conf[b] / bin_n[b] - bin_acc[b] / bin_n[b]) * bin_n[b]
              for b in range(bins) if bin_n[b]) / max(1, total_tokens)
    return {
        "bpc": total_nll / (total_chars * LN2),
        "entropy_nats": ent_sum / max(1, total_tokens),
        "entropy_bits": ent_sum / max(1, total_tokens) / LN2,
        "top1_acc": correct / max(1, total_tokens),
        "mean_max_prob": maxp_sum / max(1, total_tokens),
        "ece_15": ece,
        "tokens": total_tokens,
        "phrases": len(rows),
        "seconds": time.time() - t0,
    }


@torch.no_grad()
def free_generate(model, prefix: torch.Tensor, n_new: int) -> torch.Tensor:
    generated = prefix
    for _ in range(n_new):
        logits = model(generated)["logits"][:, -1]
        generated = torch.cat([generated, logits.argmax(dim=-1, keepdim=True)], dim=1)
    return generated[:, prefix.shape[1] :]


@torch.no_grad()
def eval_e1_copy(model, n_eval: int = E1_N_EVAL, batch_size: int = E1_BATCH,
                 length: int = E1_LENGTH, symbols: int = E1_SYMBOLS,
                 seed_base: int = E1_EVAL_SEED_BASE) -> dict:
    model.eval()
    half = (length - 1) // 2
    prompt_len = half + 2
    batches = [
        e1_tasks.make("copy", seed=seed_base + i, batch_size=batch_size,
                      length=length, n_symbols=symbols)
        for i in range(n_eval)
    ]
    correct_t = total_t = 0
    loss_sum = 0.0
    correct_f = total_f = 0
    t0 = time.time()
    for batch in batches:
        logits = model(batch.x)["logits"]
        pred = logits.argmax(dim=-1)
        correct_t += int(((pred == batch.y) & batch.mask).sum())
        total_t += int(batch.mask.sum())
        flat = logits.reshape(-1, logits.shape[-1])
        target = batch.y.reshape(-1)
        mask = batch.mask.reshape(-1)
        loss_sum += float(F.cross_entropy(flat[mask], target[mask]))
        prefix = batch.x[:, :prompt_len]
        generated = free_generate(model, prefix, n_new=half)
        expected = batch.y[:, prompt_len - 1 : prompt_len - 1 + half]
        correct_f += int((generated == expected).sum())
        total_f += int(expected.numel())
    return {
        "teacher_acc": correct_t / max(1, total_t),
        "free_acc": correct_f / max(1, total_f),
        "gap": correct_t / max(1, total_t) - correct_f / max(1, total_f),
        "loss_masked": loss_sum / max(1, len(batches)),
        "batches": n_eval, "batch_size": batch_size, "length": length,
        "symbols": symbols, "seed_base": seed_base,
        "seconds": time.time() - t0,
    }


def load_e10_rows() -> list[dict]:
    import csv
    path = AGENT_DIR / "assets" / "e10_test_phrases.csv"
    return list(csv.DictReader(path.open(encoding="utf-8")))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=("ctrl", "anti"), required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--label", default=None)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--work-root", default=None)
    ap.add_argument("--out-dir", default=str(AGENT_DIR / "mesures"))
    ap.add_argument("--no-val-full", action="store_true")
    ap.add_argument("--e10-only", action="store_true")
    args = ap.parse_args()

    torch.set_num_threads(1)
    label = args.label or args.arm
    tag = f"{label}_s{args.seed}"
    guard = MemoryGuard(f"extra_{tag}").start()
    t0 = time.monotonic()
    work_root = resolve_work_root(args.work_root)
    if args.ckpt:
        ckpt = Path(args.ckpt)
    elif args.arm == "ctrl":
        ckpt = find_ctrl_ckpt(args.seed)
    else:
        ckpt = AGENT_DIR / "work" / "ckpt" / f"v7full_{label}_s{args.seed}_final.pt"
    model = build_model(work_root, args.seed, args.arm, ckpt)
    tok, data = load_inputs(work_root)
    rows = {m: load_bench_rows(f"{m}.csv") for m in ("wiki_ext", "wiki_large")}

    out = {
        "arm": args.arm, "label": label, "seed": args.seed,
        "checkpoint": str(ckpt),
        "params": model.param_counts(),
        "macs_per_token": model.macs_per_token(),
    }
    with torch.no_grad():
        if args.e10_only:
            e10 = evaluate_phrases_batched(model, tok, load_e10_rows(), batch_size=16)
            out["e10_test_phrases"] = {
                "test_bpc": e10["test_bpc"], "tokens": e10["test_tokens"],
                "chars": e10["test_chars"], "phrases": e10["test_phrases"],
            }
            out["wall_seconds"] = time.monotonic() - t0
            out["peak_rss_gib"] = max(guard.stop(), peak_rss_gib())
            path = Path(args.out_dir) / f"eval_e10_{tag}.json"
            save_json(path, out)
            print(f"[e10_{tag}] bpc {e10['test_bpc']:.6f} tokens {e10['test_tokens']} "
                  f"chars {e10['test_chars']} {out['wall_seconds']:.1f}s rss {out['peak_rss_gib']:.3f}", flush=True)
            return 0
        if not args.no_val_full:
            out["gutenberg_val"] = eval_val(model, data, 128, 32)
        out["calibration"] = {m: eval_calibrated(model, tok, rows[m], 16)
                              for m in ("wiki_ext", "wiki_large")}
        out["e1_copy"] = eval_e1_copy(model)
        e10 = evaluate_phrases_batched(model, tok, load_e10_rows(), batch_size=16)
        out["e10_test_phrases"] = {
            "test_bpc": e10["test_bpc"], "tokens": e10["test_tokens"],
            "chars": e10["test_chars"], "phrases": e10["test_phrases"],
        }
    out["wall_seconds"] = time.monotonic() - t0
    out["peak_rss_gib"] = max(guard.stop(), peak_rss_gib())
    path = Path(args.out_dir) / f"eval_extra_{tag}.json"
    save_json(path, out)
    gv = out.get("gutenberg_val", {})
    cal = out["calibration"]
    print(f"[extra_{tag}] val_bpc {gv.get('val_bpc', float('nan')):.6f} "
          f"ext ent {cal['wiki_ext']['entropy_nats']:.4f} ece {cal['wiki_ext']['ece_15']:.4f} "
          f"large ent {cal['wiki_large']['entropy_nats']:.4f} ece {cal['wiki_large']['ece_15']:.4f} "
          f"E1 teacher {out['e1_copy']['teacher_acc']:.4f} free {out['e1_copy']['free_acc']:.4f} "
          f"e10 "
          f"{out['e10_test_phrases']['test_bpc']:.6f} "
          f"{out['wall_seconds']:.1f}s rss {out['peak_rss_gib']:.3f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
