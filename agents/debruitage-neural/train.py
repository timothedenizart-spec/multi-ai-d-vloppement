"""Entrainement du DnCNN 1-D par etapes, journalisation pas-a-pas et sauvegarde locale des poids."""
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

import signals
from config import (BATCH_SIZE, CHANNELS, HIDDEN, KERNEL, LR, RUNS_DIR, STEPS_PER_STAGE, TORCH_THREADS)
from eval_core import evaluate_all, snr_db, test_data
from model import DnCNN1D, conv_macs_per_segment, count_parameters

torch.set_num_threads(TORCH_THREADS)

_TRAIN_CACHE = {}
_VAL_CACHE = {}


def train_data(cond):
    if cond not in _TRAIN_CACHE:
        _TRAIN_CACHE[cond] = signals.make_dataset("train", cond)
    return _TRAIN_CACHE[cond]


def val_data(cond):
    if cond not in _VAL_CACHE:
        _VAL_CACHE[cond] = signals.make_dataset("val", cond)
    return _VAL_CACHE[cond]


def build_model():
    return DnCNN1D(channels=CHANNELS, hidden=HIDDEN, kernel=KERNEL)


def train_steps(model, target_conds, steps, seed, lr=LR, batch_size=BATCH_SIZE, log_every=50):
    """Entraine `model` pendant `steps` pas sur un melange uniforme de `target_conds`.
    Journalise periode par periode : perte train (MSE sur le bruit predit), perte val, gain SNR val."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=lr * 0.05)
    loss_fn = nn.MSELoss()
    history = []
    t0 = time.perf_counter()
    run_losses = []

    for step in range(1, steps + 1):
        conds = [target_conds[int(rng.integers(0, len(target_conds)))] for _ in range(batch_size)]
        ys = np.empty((batch_size, signals.N), dtype=np.float32)
        ns = np.empty((batch_size, signals.N), dtype=np.float32)
        by_cond = {}
        for b, c in enumerate(conds):
            by_cond.setdefault(c, []).append(b)
        for c, idxs in by_cond.items():
            clean, noisy = train_data(c)
            pick = rng.integers(0, clean.shape[0], size=len(idxs))
            ys[idxs] = noisy[pick]
            ns[idxs] = noisy[pick] - clean[pick]
        y_t = torch.from_numpy(ys).unsqueeze(1)
        n_t = torch.from_numpy(ns).unsqueeze(1)
        pred = model(y_t)
        loss = loss_fn(pred, n_t)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        run_losses.append(float(loss.item()))

        if step % log_every == 0 or step == steps:
            model.eval()
            val_loss, val_gain = validate(model, target_conds)
            rec = {
                "pas": step,
                "perte_train": float(np.mean(run_losses)),
                "perte_val": val_loss,
                "gain_snr_val_db": val_gain,
                "lr": float(opt.param_groups[0]["lr"]),
                "temps_s": round(time.perf_counter() - t0, 2),
            }
            history.append(rec)
            print(f"  pas {step:4d} | train {rec['perte_train']:.5f} | val {val_loss:.5f} | "
                  f"gain val {val_gain:+.3f} dB | {rec['temps_s']:.1f}s", flush=True)
            run_losses = []
            model.train()
    return history, time.perf_counter() - t0


@torch.no_grad()
def validate(model, target_conds):
    model.eval()
    losses, gains = [], []
    for c in target_conds:
        clean, noisy = val_data(c)
        x = torch.from_numpy(noisy).unsqueeze(1)
        pred_noise = model(x)
        loss = float(torch.mean((pred_noise - torch.from_numpy(noisy - clean).unsqueeze(1)) ** 2).item())
        est = (x - pred_noise).squeeze(1).numpy()
        gain = float(np.mean(snr_db(clean, est) - snr_db(clean, noisy)))
        losses.append(loss)
        gains.append(gain)
    return float(np.mean(losses)), float(np.mean(gains))


def save_checkpoint(name, state, meta):
    os.makedirs(RUNS_DIR, exist_ok=True)
    path = os.path.join(RUNS_DIR, f"{name}.pt")
    torch.save(state, path)
    with open(os.path.join(RUNS_DIR, f"{name}.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    return path


def load_checkpoint(name):
    path = os.path.join(RUNS_DIR, f"{name}.pt")
    if not os.path.exists(path):
        raise FileNotFoundError(f"poids absent : {path} (lancer l'entrainement d'abord)")
    model = build_model()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval()
    return model


def snapshot_metrics(model, conds=signals.CONDITIONS):
    """Evaluation complete sur le jeu de test (3 graines) pour un instantane entraine."""
    return evaluate_all(model, conds=conds)


def model_info(model):
    return {
        "parametres": int(count_parameters(model)),
        "macs_par_segment": int(conv_macs_per_segment(model, signals.N)),
        "architecture": f"DnCNN1D conv1d canaux={CHANNELS}, couches cachees={HIDDEN}, noyau={KERNEL}, ReLU, sortie residuelle",
    }
