"""One training run = one arm + one seed. Returns rows for the CSV families."""

import json
import math
import os
import resource
import time
from dataclasses import dataclass, asdict

import numpy as np
import torch

from . import metrics, probe
from .data import fixed_eval_batches, read_prepared, sample_batch
from .jepa import JepaModule, jepa_loss
from .model import TinyLM, lm_loss, n_params, param_groups

torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))


@dataclass
class Config:
    arm: str = "base"
    seed: int = 0
    steps: int = 4000
    batch: int = 16
    ctx: int = 128
    split: int = 64
    seg: int = 8
    horizons: tuple = (1, 4, 8)
    d_model: int = 88
    n_layer: int = 2
    n_head: int = 4
    d_wide: int = 112
    lr: float = 3e-3
    wd: float = 0.01
    warmup: int = 100
    lam: float = 0.1
    ema: float = 0.996
    var_coef: float = 10.0
    cov_coef: float = 0.4
    reg_pool: bool = True
    grad_balance: bool = True
    aux_grad_ratio: float = 0.5
    d_latent: int = 48
    whiten_every: int = 250
    eval_every: int = 500
    eval_batches: int = 24
    probe_max_words: int = 6000
    probe_steps: int = 300
    max_seconds: float = 1200.0
    tag: str = "repair"


def _lr_at(step, cfg):
    if step < cfg.warmup:
        return cfg.lr * (step + 1) / cfg.warmup
    t = (step - cfg.warmup) / max(1, cfg.steps - cfg.warmup)
    t = min(1.0, max(0.0, t))
    return cfg.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * t)))


def run(cfg: Config, prepared_dir: str, out_dir: str, log=print):
    t_start = time.time()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    rng = np.random.default_rng(10_000 + cfg.seed)
    os.makedirs(out_dir, exist_ok=True)

    tok, meta, arrays = read_prepared(prepared_dir)
    vocab = tok.vocab_size
    cpt = meta["chars_per_token"]
    val_batches = fixed_eval_batches(arrays["val"], cfg.batch, cfg.ctx, cfg.eval_batches)
    test_batches = fixed_eval_batches(arrays["test"], cfg.batch, cfg.ctx, cfg.eval_batches, seed=999)
    whiten_idx = sample_batch(arrays["train"], 256, cfg.ctx, np.random.default_rng(777))

    d_model = cfg.d_wide if cfg.arm == "base_wide" else cfg.d_model
    lm = TinyLM(vocab, d_model=d_model, n_layer=cfg.n_layer, n_head=cfg.n_head, ctx=cfg.ctx)

    jepa = None
    proj = None
    opt_ps = param_groups(lm, cfg.wd)
    if cfg.arm in ("aux", "inject", "aux_sh"):
        jepa = JepaModule(
            vocab,
            d_latent=cfg.d_latent,
            ctx=cfg.ctx,
            split=cfg.split,
            seg=cfg.seg,
            horizons=cfg.horizons,
            d_in=(d_model if cfg.arm == "aux_sh" else None),
        )
        opt_ps += param_groups(jepa.ctx_encoder, cfg.wd) + param_groups(jepa.predictor, cfg.wd)
        if cfg.arm == "inject":
            proj = torch.nn.Linear(cfg.d_latent, d_model)
            torch.nn.init.normal_(proj.weight, std=0.02)
            torch.nn.init.zeros_(proj.bias)
            opt_ps += param_groups(proj, cfg.wd)
    opt = torch.optim.AdamW(opt_ps, lr=cfg.lr, betas=(0.9, 0.95))

    n_lm = n_params(lm)
    n_jepa = jepa.n_params()["total"] if jepa else 0
    n_proj = n_params(proj) if proj else 0
    log(
        f"[{cfg.arm} seed{cfg.seed}] params lm={n_lm} jepa={n_jepa} proj={n_proj} "
        f"total={n_lm + n_jepa + n_proj} d_model={d_model} split={cfg.split} "
        f"horizons={cfg.horizons} lam={cfg.lam} var={cfg.var_coef} cov={cfg.cov_coef}"
    )

    def whiten_now():
        wb = torch.as_tensor(whiten_idx[:, :-1], dtype=torch.long)
        if jepa.d_in is not None:
            with torch.no_grad():
                hw = lm(wb, return_hidden=True)[1]
            return jepa.update_whitening(h=hw)
        return jepa.update_whitening(idx=wb)

    def rank_row(step_label):
        row = {"arm": cfg.arm, "seed": cfg.seed, "tag": cfg.tag, "step": step_label}
        row.update(metrics.latent_rank_row(jepa, val_batches, model=lm))
        return row

    rank_rows = []
    collapse_rows = []
    planned_snaps = {cfg.steps // 4, cfg.steps // 2, cfg.steps}
    if jepa is not None:
        whiten_now()
        rank_rows.append(rank_row(0))
        collapse_rows.append(dict(rank_rows[-1]))

    prev_time = time.time()
    train_time = 0.0
    val_bpc_hist = []
    best_val, best_step = float("inf"), 0
    step_done = 0

    for step in range(cfg.steps):
        for g in opt.param_groups:
            g["lr"] = _lr_at(step, cfg)
        idx = sample_batch(arrays["train"], cfg.batch, cfg.ctx, rng)
        x = torch.as_tensor(idx[:, :-1], dtype=torch.long)
        y = torch.as_tensor(idx[:, 1:], dtype=torch.long)

        if jepa is not None:
            if cfg.arm == "aux_sh":
                logits, h = lm(x, return_hidden=True)
                z_hats, z_targets, z_pool = jepa(h=h)
            else:
                z_hats, z_targets, z_pool = jepa(x)
                logits = lm(x, inject=proj(z_hats[0]), inject_from=cfg.split) if proj is not None else lm(x)
            loss_aux, _ = jepa_loss(
                z_hats, z_targets, z_pool, cfg.var_coef, cfg.cov_coef,
                whiten=jepa.whiten, reg_pool=cfg.reg_pool,
            )
            loss_lm = lm_loss(logits, y)
            loss = loss_lm + cfg.lam * loss_aux
        else:
            loss_lm = lm_loss(lm(x), y)
            loss = loss_lm

        if jepa is not None and cfg.arm == "aux_sh" and cfg.grad_balance:
            # Two backward passes: the latent loss may not drown the language gradient.
            opt.zero_grad(set_to_none=True)
            loss_lm.backward(retain_graph=True)
            lm_grads = {
                n: p.grad.detach().clone()
                for n, p in lm.named_parameters() if p.grad is not None
            }
            opt.zero_grad(set_to_none=True)
            (cfg.lam * loss_aux).backward()
            aux_grads = {
                n: p.grad.detach().clone()
                for n, p in lm.named_parameters() if p.grad is not None
            }
            gnorm_lm = math.sqrt(sum(float(g.pow(2).sum()) for g in lm_grads.values()))
            gnorm_aux = math.sqrt(sum(float(g.pow(2).sum()) for g in aux_grads.values()))
            scale = min(1.0, cfg.aux_grad_ratio * gnorm_lm / max(gnorm_aux, 1e-12))
            for n, p in lm.named_parameters():
                g = lm_grads.get(n)
                a = aux_grads.get(n)
                if g is None and a is None:
                    continue
                p.grad = (g if g is not None else torch.zeros_like(p)) + scale * (
                    a if a is not None else torch.zeros_like(p)
                )
        else:
            opt.zero_grad(set_to_none=True)
            loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in lm.parameters() if p.requires_grad], 1.0)
        opt.step()
        if jepa is not None:
            jepa.ema_update(cfg.ema)
            if (step + 1) % cfg.whiten_every == 0:
                whiten_now()

        train_time += time.time() - prev_time
        prev_time = time.time()
        step_done = step + 1

        if (step + 1) in planned_snaps and jepa is not None:
            collapse_rows.append(rank_row(step + 1))

        if (step + 1) % cfg.eval_every == 0 or step + 1 == cfg.steps:
            vb = metrics.eval_loss(
                lm, val_batches, inject_proj=proj, jepa=jepa, inject=(cfg.arm == "inject")
            )
            val_bpc = metrics.bpc_from_nats(vb, cpt["val"])
            val_bpc_hist.append((step + 1, val_bpc))
            if val_bpc < best_val:
                best_val, best_step = val_bpc, step + 1
            if jepa is not None:
                rank_rows.append(rank_row(step + 1))
                r = rank_rows[-1]
                log(
                    f"  step {step+1:5d} loss_lm {loss_lm.item():.4f} val_bpc {val_bpc:.4f} "
                    f"rank {r['eff_rank_target']:.2f} ({r['eff_rank_ratio_target']:.2f}) "
                    f"cos_h4 {r.get('cos_pred_h4', float('nan')):.3f} vs copy "
                    f"{r.get('cos_copy_h4', float('nan')):.3f}"
                )
            else:
                log(f"  step {step+1:5d} loss_lm {loss_lm.item():.4f} val_bpc {val_bpc:.4f}")
            if time.time() - t_start > cfg.max_seconds:
                log(f"  stop: time cap {cfg.max_seconds:.0f}s reached at step {step+1}")
                break

    total_time = time.time() - t_start
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    val_loss = metrics.eval_loss(
        lm, val_batches, inject_proj=proj, jepa=jepa, inject=(cfg.arm == "inject")
    )
    test_loss = metrics.eval_loss(
        lm, test_batches, inject_proj=proj, jepa=jepa, inject=(cfg.arm == "inject")
    )
    val_bpc = metrics.bpc_from_nats(val_loss, cpt["val"])
    test_bpc = metrics.bpc_from_nats(test_loss, cpt["test"])

    with open(meta["val_text_path"], encoding="utf-8") as f:
        val_text = f.read()
    lm.eval()
    X, y = probe.extract_features(
        val_text[:400_000], tok, lm, ctx=cfg.ctx, max_words=cfg.probe_max_words
    )
    pr = probe.run_probe(X, y, steps=cfg.probe_steps, seed=cfg.seed)

    lang_row = {
        "arm": cfg.arm, "seed": cfg.seed, "tag": cfg.tag, "steps_planned": cfg.steps,
        "steps_done": step_done, "params_lm": n_lm, "params_jepa": n_jepa,
        "params_total": n_lm + n_jepa + n_proj, "d_model": d_model,
        "val_bpc": val_bpc, "test_bpc": test_bpc,
        "best_val_bpc": best_val, "best_val_step": best_step,
        "lam": cfg.lam if cfg.arm in ("aux", "inject", "aux_sh") else 0.0,
        "loss_lm_last": float(loss_lm.item()),
    }
    rep_row = {
        "arm": cfg.arm, "seed": cfg.seed, "tag": cfg.tag,
        "params_lm": n_lm, "params_total": n_lm + n_jepa + n_proj,
        **pr,
    }
    horizon_rows = []
    if jepa is not None:
        tm = metrics.targeting_multi(jepa, val_batches, model=lm)
        rep_row.update(tm)
        z_hat, z_t, z_p = metrics.collect_latents(jepa, val_batches, model=lm)
        st_t = metrics.latent_stats(z_t)
        st_hat = metrics.latent_stats(z_hat)
        rep_row["eff_rank_target_final"] = st_t["eff_rank"]
        rep_row["eff_rank_ratio_target_final"] = st_t["eff_rank_ratio"]
        rep_row["dead_frac_target_final"] = st_t["dead_frac"]
        rep_row["eff_rank_pred_final"] = st_hat["eff_rank"]
        rep_row["var_target_final"] = st_t["var_mean"]
        for hz in jepa.horizons:
            horizon_rows.append(
                {
                    "arm": cfg.arm, "seed": cfg.seed, "tag": cfg.tag, "horizon": hz,
                    "cos_pred": tm[f"cos_pred_h{hz}"], "cos_copy": tm[f"cos_copy_h{hz}"],
                    "delta": tm[f"cos_pred_h{hz}"] - tm[f"cos_copy_h{hz}"],
                }
            )
    else:
        rep_row.update(
            {"eff_rank_target_final": "", "eff_rank_ratio_target_final": "",
             "dead_frac_target_final": "", "eff_rank_pred_final": "", "var_target_final": ""}
        )

    cost_row = {
        "arm": cfg.arm, "seed": cfg.seed, "tag": cfg.tag, "steps_done": step_done,
        "params_lm": n_lm, "params_jepa": n_jepa, "params_proj": n_proj,
        "params_total": n_lm + n_jepa + n_proj,
        "train_sec": round(train_time, 2),
        "sec_per_step": round(train_time / max(1, step_done), 4),
        "total_sec": round(total_time, 2),
        "max_rss_mb": round(rss_mb, 1),
    }

    run_id = f"{cfg.tag}_{cfg.arm}_s{cfg.seed}" + (
        f"_lam{cfg.lam}" if cfg.tag == "lambda" else ""
    )
    with open(os.path.join(out_dir, f"{run_id}.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "config": asdict(cfg), "language": lang_row, "representation": rep_row,
                "cost": cost_row, "collapse": collapse_rows, "rank_curve": rank_rows,
                "horizon": horizon_rows, "val_curve": val_bpc_hist,
            },
            f, indent=1,
        )
    log(
        f"[{cfg.arm} seed{cfg.seed}] val_bpc {val_bpc:.4f} test_bpc {test_bpc:.4f} "
        f"probe {pr.get('probe_acc', float('nan')):.4f} "
        f"rank_ratio {rep_row.get('eff_rank_ratio_target_final', float('nan'))} "
        f"{cost_row['sec_per_step']:.3f}s/step rss {rss_mb:.0f}MB"
    )
    return {
        "language": lang_row, "representation": rep_row, "cost": cost_row,
        "collapse": collapse_rows, "rank_curve": rank_rows, "horizon": horizon_rows,
        "run_id": run_id,
    }
