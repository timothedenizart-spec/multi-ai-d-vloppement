"""Fonctions d'etape de la brique JEPA pour pulse_essaim.engine.

Chaque etape est executee dans un processus separe, lit ses entrees depuis les
checkpoints disque, ecrit ses sorties de facon atomique, puis meurt. Les gros calculs
de l'etape passent par le moteur de paquets (file SQLite, gouverneur, parties,
reduction ordonnee, garde-fou disque).
"""

import os

import numpy as np
import torch

import brick
from pulse_essaim import ckpt
from pulse_essaim.measure import rss_bytes

EST_ALLOC_BYTES = 64 * 1024 * 1024


def _out(ctx, name):
    return os.path.join(ctx["out_dir"], name)


def _meta(ctx):
    return ckpt.load_json(ctx["inputs"]["meta"])


def _cfg(ctx):
    return _meta(ctx)["config"]


# --------------------------------------------------------------------------- #
# Preparation des lots fixes (memes generateurs que l'execution normale)
# --------------------------------------------------------------------------- #
def prepare_data(ctx):
    args = ctx["args"]
    cfg = dict(brick.CONFIG)
    cfg.update(args.get("config_overrides", {}))
    data = brick.build_data(args["prepared"], cfg)
    ckpt.save_npy(_out(ctx, "eval_batches.npy"), data["eval_batches"])
    ckpt.save_npy(_out(ctx, "train_batches.npy"), data["train_batches"])
    ckpt.save_npy(_out(ctx, "whiten_idx.npy"), data["whiten_idx"])
    ckpt.save_json(_out(ctx, "meta.json"), {
        "config": cfg,
        "chars_per_token_val": data["chars_per_token_val"],
        "eval_batches_shape": list(data["eval_batches"].shape),
        "train_batches_shape": list(data["train_batches"].shape),
        "whiten_idx_shape": list(data["whiten_idx"].shape),
        "prepared_dir": args["prepared"],
    })
    return {
        "metrics": {
            "eval_batches": int(data["eval_batches"].shape[0]),
            "eval_batch": int(cfg["eval_batch"]),
            "train_batches": int(data["train_batches"].shape[0]),
            "whiten_windows": int(data["whiten_idx"].shape[0]),
            "chars_per_token_val": data["chars_per_token_val"],
            "rss_after": rss_bytes(),
        },
        "alloc_bytes": int(EST_ALLOC_BYTES),
        "outputs": ["eval_batches.npy", "train_batches.npy", "whiten_idx.npy", "meta.json"],
        "note": "lots fixes identiques a run_direct.py et a pulse.train (memes graines)",
    }


# --------------------------------------------------------------------------- #
# Initialisation du reseau principal + module JEPA (graine identique)
# --------------------------------------------------------------------------- #
def init(ctx):
    cfg = _cfg(ctx)
    brick.setup_threads(ctx["args"].get("threads", 4))
    lm, jepa, opt = brick.build_models(cfg)
    brick.save_state(_out(ctx, "state.pt"), lm, jepa, opt, 0)
    from pulse.model import n_params

    return {
        "metrics": {
            "params_lm": int(n_params(lm)),
            "params_jepa": int(jepa.n_params()["total"]),
            "params_total": int(n_params(lm) + jepa.n_params()["total"]),
            "arm": cfg["arm"],
            "seed": cfg["seed"],
            "d_model": cfg["d_model"],
            "d_latent": cfg["d_latent"],
            "horizons": cfg["horizons"],
            "rss_after": rss_bytes(),
        },
        "alloc_bytes": int((n_params(lm) + jepa.n_params()["total"]) * 4 * 6),
        "outputs": ["state.pt"],
        "note": "poids initiaux + optimiseur AdamW + pas 0 sur disque",
    }


# --------------------------------------------------------------------------- #
# Blanchiment periodique (paquets sur les 256 fenetres fixes)
# --------------------------------------------------------------------------- #
def _whiten_stage(ctx, label):
    cfg = _cfg(ctx)
    brick.setup_threads(ctx["args"].get("threads", 4))
    lm, jepa, opt, step = brick.load_state(ctx["inputs"]["state"], cfg)
    whiten_idx = ckpt.load_npy(ctx["inputs"]["whiten_idx"])
    wb = int(cfg["whiten_batch"])
    batches = [whiten_idx[i : i + wb] for i in range(0, len(whiten_idx), wb)]
    wd = os.path.join(ctx["run_dir"], "packets", ctx["spec"]["id"])
    dest = os.path.join(ctx["run_dir"], "packets", ctx["spec"]["id"] + "_targets.bin")
    summary, _ = brick.run_packets(
        label, wd, range(len(batches)), brick.whiten_compute(lm, jepa, batches),
        brick.EST_BYTES_TARGET_UNIT, brick.DISK_BYTES_TARGET, destination=dest,
    )
    raw = brick.read_file_bytes(dest)
    Znp = brick.Z_from_whiten_bytes(raw, len(batches), wb, cfg["d_latent"])
    lam_min, lam_max = brick.update_whitening_from_Z(jepa, torch.from_numpy(Znp))
    brick.save_state(_out(ctx, "state.pt"), lm, jepa, opt, step)
    ckpt.save_npy(_out(ctx, "whitening.npy"), np.concatenate([
        jepa.lat_mu.detach().numpy().reshape(-1),
        jepa.W.detach().numpy().reshape(-1),
    ]))
    return {
        "metrics": {
            "step": step, "packets": summary, "lam_min": lam_min, "lam_max": lam_max,
            "whiten_windows": int(len(whiten_idx)), "rss_after": rss_bytes(),
        },
        "alloc_bytes": int(EST_ALLOC_BYTES),
        "outputs": ["state.pt", "whitening.npy"],
        "note": "latents cibles par paquets, puis mu et W (blanchiment) dans l'ordre exact",
    }


def whiten_init(ctx):
    return _whiten_stage(ctx, "whiten_init")


def coop_whiten(ctx):
    return _whiten_stage(ctx, "coop_whiten")


# --------------------------------------------------------------------------- #
# 1. Encodage cible sur les lots d'evaluation (paquets + parties)
# --------------------------------------------------------------------------- #
def encode_targets(ctx):
    cfg = _cfg(ctx)
    brick.setup_threads(ctx["args"].get("threads", 4))
    lm, jepa, opt, step = brick.load_state(ctx["inputs"]["state"], cfg)
    eval_batches = ckpt.load_npy(ctx["inputs"]["eval_batches"])
    n_units = int(eval_batches.shape[0])
    wd = os.path.join(ctx["run_dir"], "packets", ctx["spec"]["id"])
    dest = os.path.join(ctx["run_dir"], "packets", ctx["spec"]["id"] + "_targets.bin")
    summary, _ = brick.run_packets(
        "encode_targets", wd, range(n_units), brick.encode_compute(lm, jepa, eval_batches),
        brick.EST_BYTES_PER_UNIT, brick.DISK_BYTES_TARGET, destination=dest,
    )
    raw = brick.read_file_bytes(dest)
    arr = np.frombuffer(raw, dtype="<f4").reshape(
        n_units, len(cfg["horizons"]), int(cfg["eval_batch"]), int(cfg["d_latent"])
    ).copy()
    ckpt.save_npy(_out(ctx, "targets.npy"), arr)
    return {
        "metrics": {
            "step": step, "shape": list(arr.shape), "packets": summary,
            "targets_sha256": summary["output_sha256"], "rss_after": rss_bytes(),
        },
        "alloc_bytes": int(EST_ALLOC_BYTES),
        "outputs": ["targets.npy"],
        "note": "encodeur cible sur les etats caches du LM, par paquets, parties fusionnees dans l'ordre",
    }


# --------------------------------------------------------------------------- #
# 2. Prediction latente + perte latente (paquets + parties + tenseurs ordonnes)
# --------------------------------------------------------------------------- #
def predict_latents(ctx):
    cfg = _cfg(ctx)
    brick.setup_threads(ctx["args"].get("threads", 4))
    lm, jepa, opt, step = brick.load_state(ctx["inputs"]["state"], cfg)
    eval_batches = ckpt.load_npy(ctx["inputs"]["eval_batches"])
    targets = ckpt.load_npy(ctx["inputs"]["targets"])
    n_units = int(eval_batches.shape[0])
    nh = len(cfg["horizons"])
    ub = int(cfg["eval_batch"])
    d = int(cfg["d_latent"])
    wd = os.path.join(ctx["run_dir"], "packets", ctx["spec"]["id"])
    dest = os.path.join(ctx["run_dir"], "packets", ctx["spec"]["id"] + "_predict.bin")
    summary, _ = brick.run_packets(
        "predict_latents", wd, range(n_units), brick.predict_compute(lm, jepa, eval_batches),
        brick.EST_BYTES_PER_UNIT, brick.DISK_BYTES_PREDICT, destination=dest,
    )
    raw = brick.read_file_bytes(dest)
    z_hats_np, z_pool_np = brick.parse_predict_bytes(raw, n_units, nh, ub, d)
    ckpt.save_npy(_out(ctx, "z_hats.npy"), z_hats_np)
    ckpt.save_npy(_out(ctx, "z_pool.npy"), z_pool_np)

    # Perte latente calculee sur les tenseurs reconstruits dans l'ordre exact des unites.
    zh = torch.from_numpy(z_hats_np.copy()).float()
    zt = torch.from_numpy(np.ascontiguousarray(targets)).float()
    zp = torch.from_numpy(z_pool_np.copy()).float()
    loss = brick.latent_loss_from_tensors(zh, zt, zp, jepa, cfg)
    ckpt.save_json(_out(ctx, "latent_loss.json"), loss)
    return {
        "metrics": {
            "step": step, "loss": loss, "packets": summary,
            "predict_sha256": summary["output_sha256"], "rss_after": rss_bytes(),
        },
        "alloc_bytes": int(EST_ALLOC_BYTES),
        "outputs": ["z_hats.npy", "z_pool.npy", "latent_loss.json"],
        "note": "predicteur + encodeur de contexte par paquets ; perte latente sur l'ordre exact",
    }


# --------------------------------------------------------------------------- #
# 3. Cooperation avec le reseau principal
# --------------------------------------------------------------------------- #
def coop_step(ctx):
    """Un pas d'entrainement `aux_sh` : LM + JEPA, gradients equilibres, AdamW, EMA.

    Les latents cibles du pas sont calcules par paquets (unites de 4 rangees) puis
    reassembles dans l'ordre exact avant la perte latente.
    """
    cfg = _cfg(ctx)
    brick.setup_threads(ctx["args"].get("threads", 4))
    lm, jepa, opt, step = brick.load_state(ctx["inputs"]["state"], cfg)
    step_idx = int(ctx["args"]["step"])
    train_batches = ckpt.load_npy(ctx["inputs"]["train_batches"])
    row = train_batches[step_idx]
    ub = int(ctx["args"].get("unit_batch", 4))
    pkt = {}

    def target_fn(h):
        fut = h[:, jepa.split :].detach()
        n = int(fut.shape[0])
        units = range(n // ub)

        def compute(uiter):
            out = bytearray()
            with torch.no_grad():
                for u in uiter:
                    i = int(u) * ub
                    zs = jepa._targets(fut[i : i + ub])
                    out += torch.stack(zs, dim=0).numpy().astype("<f4", copy=False).tobytes()
            return bytes(out)

        wd = os.path.join(ctx["run_dir"], "packets", ctx["spec"]["id"] + f"_s{step_idx}")
        dest = os.path.join(ctx["run_dir"], "packets", f"{ctx['spec']['id']}_s{step_idx}_targets.bin")
        summary, _ = brick.run_packets(
            "targets_step", wd, units, compute, brick.EST_BYTES_TARGET_UNIT,
            brick.DISK_BYTES_STEP_TARGET, destination=dest,
        )
        pkt.update(summary)
        raw = brick.read_file_bytes(dest)
        arr = np.frombuffer(raw, dtype="<f4").reshape(n // ub, 3, ub, cfg["d_latent"]).copy()
        return [torch.from_numpy(arr[:, k].reshape(n, cfg["d_latent"])).float() for k in range(3)]

    res = brick.train_step(lm, jepa, opt, row, step_idx, cfg, target_fn=target_fn)
    brick.save_state(_out(ctx, "state.pt"), lm, jepa, opt, step_idx + 1)
    # latents cibles du pas (petits) conserves pour comparaison d'invariance
    metrics = dict(res)
    metrics.update({
        "step_idx": step_idx,
        "step_after": step_idx + 1,
        "packets": pkt,
        "state_bytes": os.path.getsize(_out(ctx, "state.pt")),
        "rss_after": rss_bytes(),
    })
    return {
        "metrics": metrics,
        "alloc_bytes": int(EST_ALLOC_BYTES),
        "outputs": ["state.pt"],
        "note": "pas aux_sh : 2 backward + equilibrage des gradients, AdamW, EMA",
    }


def coop_eval(ctx):
    """Evaluation conjointe (LM) par paquets sur les lots fixes ; somme en float64 ordonnee."""
    cfg = _cfg(ctx)
    brick.setup_threads(ctx["args"].get("threads", 4))
    lm, jepa, opt, step = brick.load_state(ctx["inputs"]["state"], cfg)
    lm.eval()
    eval_batches = ckpt.load_npy(ctx["inputs"]["eval_batches"])
    n_units = int(eval_batches.shape[0])
    wd = os.path.join(ctx["run_dir"], "packets", ctx["spec"]["id"])
    dest = os.path.join(ctx["run_dir"], "packets", ctx["spec"]["id"] + "_loss.bin")
    summary, acc = brick.run_packets(
        "coop_eval", wd, range(n_units), brick.eval_compute(lm, eval_batches),
        brick.EST_BYTES_EVAL_UNIT, brick.DISK_BYTES_EVAL, destination=dest,
        ordered_reduce_step=brick.eval_reduce_step, reduce_initial={"nats": 0.0, "n": 0},
    )
    from pulse.metrics import bpc_from_nats

    cpt = float(_meta(ctx)["chars_per_token_val"])
    mean_nats = acc["nats"] / acc["n"]
    bpc = bpc_from_nats(mean_nats, cpt)
    res = {
        "loss_nats_per_token": float(mean_nats),
        "nats_sum": float(acc["nats"]),
        "n_tokens": int(acc["n"]),
        "bpc": float(bpc),
        "step": step,
    }
    ckpt.save_json(_out(ctx, "eval.json"), res)
    return {
        "metrics": {"eval": res, "n_batches": n_units, "packets": summary, "rss_after": rss_bytes()},
        "alloc_bytes": int(EST_ALLOC_BYTES),
        "outputs": ["eval.json"],
        "note": "evaluation par paquets, somme float64 ajoutee lot par lot dans l'ordre exact",
    }
