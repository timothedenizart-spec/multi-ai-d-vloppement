"""Brique JEPA (module latent + cooperation avec le reseau principal).

Le meme calcul par unite est partage par :
  - l'execution normale directe (run_direct.py) : un seul processus, boucle sur les lots ;
  - l'execution par etapes (pulse_essaim.engine) : un processus par etape, etat sur disque ;
  - l'execution par paquets (paquets.engine) : file SQLite, gouverneur RAM/CPU,
    parties regroupees, reduction ordonnee, garde-fou disque.

Trois calculs de la brique :
  1. encodage cible   : LM -> etats caches -> encodeur cible -> latents cibles (3 horizons) ;
  2. prediction latente : LM -> etats caches -> encodeur de contexte + predicteur -> latents
     predits + perte latente (cos, variance, decorrelation) ;
  3. cooperation avec le reseau : etapes d'entrainement `aux_sh` (deux passes backward,
     equilibrage des gradients, AdamW, EMA, blanchiment periodique) et evaluation
     conjointe (LM + JEPA) sur les lots fixes.

Invariance : les unites sont les memes lots fixes que l'execution normale
(16 fenetres de 129 jetons pour l'evaluation, 4 rangees pour l'encodage cible d'un pas).
Les flottants ne sont jamais sommes dans un autre ordre : chaque partie est relue dans
l'ordre exact et chaque scalaire est ajoute a l'accumulateur dans cet ordre.
"""

import json
import math
import os
import shutil
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

CAP_BYTES = 5_800_000_000       # garde des etapes : arret avant l'OOM (observe a ~6,04 Go)
SAFETY_FRACTION = 0.80           # plafond des paquets : 4,64 Go, marge sous 5,80 Go
DISK_RESERVE_BYTES = 512 * 1024 * 1024

# Estimation haute de la RAM par unite (une unite = un lot de 16 fenetres 128) :
# le gouverneur choisit le plus gros paquet qui tient sous 4,64 Go.
EST_BYTES_PER_UNIT = 16 * 1024 * 1024
EST_BYTES_TARGET_UNIT = 8 * 1024 * 1024
EST_BYTES_EVAL_UNIT = 8 * 1024 * 1024

# Octets de sortie declares par unite (pour le garde-fou disque).
DISK_BYTES_TARGET = 3 * 16 * 48 * 4          # (3,16,48) float32 = 9 216 o
DISK_BYTES_PREDICT = 3 * 16 * 48 * 4 + 16 * 48 * 4   # + latent de contexte = 12 288 o
DISK_BYTES_STEP_TARGET = 3 * 4 * 48 * 4      # (3,4,48) float32 = 2 304 o
DISK_BYTES_EVAL = 16                         # (somme nats float64, nb jetons int64)

CONFIG = {
    "arm": "aux_sh",
    "seed": 0,
    "batch": 16,
    "ctx": 128,
    "split": 64,
    "seg": 8,
    "horizons": [1, 4, 8],
    "d_model": 88,
    "n_layer": 2,
    "n_head": 4,
    "d_latent": 48,
    "lr": 3e-3,
    "wd": 0.01,
    "warmup": 100,
    "steps": 6,
    "whiten_every": 3,
    "lam": 0.1,
    "ema": 0.996,
    "var_coef": 10.0,
    "cov_coef": 0.4,
    "reg_pool": True,
    "grad_balance": True,
    "aux_grad_ratio": 0.5,
    "eval_batches": 256,
    "eval_batch": 16,
    "eval_seed": 12345,
    "whiten_batch": 16,
}


# --------------------------------------------------------------------------- #
# Chemins (code pulse et donnees preparees)
# --------------------------------------------------------------------------- #
def _pulse_src():
    cands = []
    if os.environ.get("PULSE_SRC"):
        cands.append(os.environ["PULSE_SRC"])
    cands += [
        os.path.abspath(os.path.join(HERE, "..", "code", "src")),          # depot
        os.path.abspath(os.path.join(HERE, "..", "..", "..", "src")),     # espace de travail
    ]
    for c in cands:
        if os.path.isdir(os.path.join(c, "pulse")):
            return c
    raise RuntimeError("code pulse introuvable (PULSE_SRC) : " + ", ".join(cands))


_SRC = _pulse_src()
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

PAQUETS_DIR = os.path.join(HERE, "paquets")


def default_prepared():
    if os.environ.get("PULSE_PREPARED"):
        return os.environ["PULSE_PREPARED"]
    here3 = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
    return os.path.join(here3, "data", "prepared")


def ensure_paquet_paths():
    if PAQUETS_DIR not in sys.path:
        sys.path.insert(0, PAQUETS_DIR)


# --------------------------------------------------------------------------- #
# Modeles, etat, donnees
# --------------------------------------------------------------------------- #
def setup_threads(n=4):
    import torch
    torch.set_num_threads(max(1, int(n)))


def build_data(prepared_dir, cfg):
    """Lots fixes identiques a l'execution normale (memes generateurs que train.py)."""
    from pulse.data import fixed_eval_batches, read_prepared, sample_batch

    _tok, meta, arrays = read_prepared(prepared_dir)
    cpt = float(meta["chars_per_token"]["val"])
    ev = fixed_eval_batches(
        arrays["val"], cfg["eval_batch"], cfg["ctx"], cfg["eval_batches"], seed=cfg["eval_seed"]
    )
    eval_batches = np.stack([np.asarray(b, dtype=np.int64) for b in ev], axis=0)
    rng = np.random.default_rng(10_000 + cfg["seed"])
    train_batches = np.stack(
        [sample_batch(arrays["train"], cfg["batch"], cfg["ctx"], rng) for _ in range(cfg["steps"])],
        axis=0,
    )
    whiten_idx = sample_batch(arrays["train"], 256, cfg["ctx"], np.random.default_rng(777))
    return {
        "eval_batches": eval_batches,
        "train_batches": train_batches.astype(np.int64),
        "whiten_idx": whiten_idx.astype(np.int64),
        "chars_per_token_val": cpt,
    }


def build_models(cfg):
    """Initialisation identique a pulse.train.run pour le bras `aux_sh`."""
    import torch
    from pulse.jepa import JepaModule
    from pulse.model import TinyLM, param_groups

    torch.manual_seed(cfg["seed"])
    lm = TinyLM(cfg["vocab"] if "vocab" in cfg else 512, d_model=cfg["d_model"],
                n_layer=cfg["n_layer"], n_head=cfg["n_head"], ctx=cfg["ctx"])
    jepa = JepaModule(
        cfg["vocab"] if "vocab" in cfg else 512,
        d_latent=cfg["d_latent"], ctx=cfg["ctx"], split=cfg["split"], seg=cfg["seg"],
        horizons=tuple(cfg["horizons"]), d_in=cfg["d_model"],
    )
    opt_ps = (
        param_groups(lm, cfg["wd"])
        + param_groups(jepa.ctx_encoder, cfg["wd"])
        + param_groups(jepa.predictor, cfg["wd"])
    )
    opt = torch.optim.AdamW(opt_ps, lr=cfg["lr"], betas=(0.9, 0.95))
    return lm, jepa, opt


def save_state(path, lm, jepa, opt, step):
    from pulse_essaim import ckpt

    ckpt.save_torch(path, {
        "lm": lm.state_dict(),
        "jepa": jepa.state_dict(),
        "opt": opt.state_dict(),
        "step": int(step),
    })


def load_state(path, cfg):
    from pulse_essaim import ckpt

    lm, jepa, opt = build_models(cfg)
    st = ckpt.load_torch(path)
    lm.load_state_dict(st["lm"])
    jepa.load_state_dict(st["jepa"])
    opt.load_state_dict(st["opt"])
    return lm, jepa, opt, int(st["step"])


# --------------------------------------------------------------------------- #
# 1. Encodage cible : LM -> h -> encodeur cible -> latents cibles (3, B, 48)
# --------------------------------------------------------------------------- #
def encode_unit(lm, jepa, row):
    """Unite d'encodage cible : un lot fixe (B, ctx+1). Sortie (3, B, d) float32."""
    import torch

    with torch.no_grad():
        x = torch.as_tensor(row[:, :-1], dtype=torch.long)
        h = lm(x, return_hidden=True)[1]
        zs = jepa._targets(h[:, jepa.split :])
        return torch.stack(zs, dim=0).numpy().astype("<f4", copy=False)


def direct_encode_targets(lm, jepa, eval_batches):
    """Execution normale : boucle sur les lots fixes dans l'ordre."""
    arrs = [encode_unit(lm, jepa, b) for b in eval_batches]
    return np.stack(arrs, axis=0)  # (U, 3, B, 48)


def encode_compute(lm, jepa, eval_batches):
    def compute(units):
        out = bytearray()
        for u in units:
            out += encode_unit(lm, jepa, eval_batches[int(u)]).tobytes()
        return bytes(out)
    return compute


# --------------------------------------------------------------------------- #
# 2. Prediction latente : LM -> h -> encodeur de contexte + predicteur
# --------------------------------------------------------------------------- #
def predict_unit(lm, jepa, row):
    """Unite de prediction : sortie bytes = z_hats (3,B,d) float32 + z_pool (B,d) float32."""
    import torch

    with torch.no_grad():
        x = torch.as_tensor(row[:, :-1], dtype=torch.long)
        h = lm(x, return_hidden=True)[1]
        z_ctx = jepa.ctx_encoder(h[:, : jepa.split])
        z_pool = z_ctx.mean(dim=1)
        z_hats = torch.stack([jepa.predictor(z_pool, i) for i in range(len(jepa.horizons))], dim=0)
        return z_hats.numpy().astype("<f4", copy=False).tobytes() + z_pool.numpy().astype(
            "<f4", copy=False
        ).tobytes()


def direct_predict_tensors(lm, jepa, eval_batches):
    """Execution normale : boucle sur les lots, tenseurs empiles dans l'ordre."""
    import torch

    zhs, zps = [], []
    with torch.no_grad():
        for b in eval_batches:
            x = torch.as_tensor(b[:, :-1], dtype=torch.long)
            h = lm(x, return_hidden=True)[1]
            z_ctx = jepa.ctx_encoder(h[:, : jepa.split])
            z_pool = z_ctx.mean(dim=1)
            z_hats = torch.stack(
                [jepa.predictor(z_pool, i) for i in range(len(jepa.horizons))], dim=0
            )
            zhs.append(z_hats)
            zps.append(z_pool)
    return torch.stack(zhs, dim=0), torch.stack(zps, dim=0)


def predict_compute(lm, jepa, eval_batches):
    def compute(units):
        out = bytearray()
        for u in units:
            out += predict_unit(lm, jepa, eval_batches[int(u)])
        return bytes(out)
    return compute


def parse_predict_bytes(raw, n_units, n_h, batch, d):
    raw = bytes(raw) if not isinstance(raw, (bytes, bytearray)) else raw
    arr = np.frombuffer(raw, dtype="<f4").reshape(n_units, n_h * batch * d + batch * d)
    z_hats = arr[:, : n_h * batch * d].reshape(n_units, n_h, batch, d).copy()
    z_pool = arr[:, n_h * batch * d :].reshape(n_units, batch, d).copy()
    return z_hats, z_pool


def latent_loss_from_tensors(z_hats, z_targets, z_pool, jepa, cfg):
    """Perte latente identique a train.py (jepa_loss avec blanchiment)."""
    from pulse.jepa import jepa_loss

    u, nh, b, d = z_hats.shape
    zh = [z_hats[:, k].reshape(u * b, d) for k in range(nh)]
    zt = [z_targets[:, k].reshape(u * b, d) for k in range(nh)]
    zp = z_pool.reshape(u * b, d)
    total, parts = jepa_loss(
        zh, zt, zp, cfg["var_coef"], cfg["cov_coef"], whiten=jepa.whiten, reg_pool=cfg["reg_pool"]
    )
    return {
        "total": float(total.item()),
        "cos": float(parts["cos"].item()),
        "var": float(parts["var"].item()),
        "cov": float(parts["cov"].item()),
    }


# --------------------------------------------------------------------------- #
# Blanchiment periodique (meme calcul que JepaModule.update_whitening)
# --------------------------------------------------------------------------- #
def update_whitening_from_Z(jepa, Z):
    import torch

    with torch.no_grad():
        mu = Z.mean(dim=0)
        Zc = Z - mu
        C = (Zc.T @ Zc) / max(1, Z.shape[0] - 1)
        lam, V = torch.linalg.eigh(C)
        lam = lam.clamp(min=jepa.whiten_eps)
        W = V @ torch.diag(lam.rsqrt()) @ V.T
        jepa.lat_mu.copy_(mu)
        jepa.W.copy_(W)
        return float(lam.min()), float(lam.max())


def whiten_hiddens_direct(lm, jepa, whiten_idx):
    """Execution normale : JepaModule.update_whitening(h=hw)."""
    import torch

    wb = torch.as_tensor(whiten_idx[:, :-1], dtype=torch.long)
    with torch.no_grad():
        hw = lm(wb, return_hidden=True)[1]
    return jepa.update_whitening(h=hw)


def whiten_unit_bytes(lm, jepa, row):
    """Unite de blanchiment : LM -> h -> latents cibles (3, B, 48) float32."""
    import torch

    with torch.no_grad():
        x = torch.as_tensor(row[:, :-1], dtype=torch.long)
        h = lm(x, return_hidden=True)[1]
        zs = jepa._targets(h[:, jepa.split :])
        return torch.stack(zs, dim=0).numpy().astype("<f4", copy=False).tobytes()


def whiten_compute(lm, jepa, whiten_batches):
    def compute(units):
        out = bytearray()
        for u in units:
            out += whiten_unit_bytes(lm, jepa, whiten_batches[int(u)])
        return bytes(out)
    return compute


def Z_from_whiten_bytes(raw, n_units, batch, d):
    arr = np.frombuffer(raw, dtype="<f4").reshape(n_units, 3, batch, d).copy()
    # ordre exact de torch.cat(_targets(...), dim=0) : horizon 0 sur toutes les fenetres,
    # puis horizon 1, puis horizon 2.
    return np.concatenate([arr[:, k].reshape(-1, d) for k in range(3)], axis=0)


# --------------------------------------------------------------------------- #
# 3. Cooperation avec le reseau : pas d'entrainement `aux_sh` et evaluation
# --------------------------------------------------------------------------- #
def _lr_at(step, cfg):
    if step < cfg["warmup"]:
        return cfg["lr"] * (step + 1) / cfg["warmup"]
    t = (step - cfg["warmup"]) / max(1, cfg["steps"] - cfg["warmup"])
    t = min(1.0, max(0.0, t))
    return cfg["lr"] * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * t)))


def train_step(lm, jepa, opt, row, step, cfg, target_fn=None):
    """Un pas d'entrainement `aux_sh` (copie de pulse.train pour ce bras).

    target_fn(h) -> liste de 3 tenseurs (3, B, d) ; None = chemin normal jepa(h=h).
    """
    import torch
    from pulse.jepa import jepa_loss
    from pulse.model import lm_loss

    for g in opt.param_groups:
        g["lr"] = _lr_at(step, cfg)
    x = torch.as_tensor(row[:, :-1], dtype=torch.long)
    y = torch.as_tensor(row[:, 1:], dtype=torch.long)
    lm.train()
    jepa.train()
    logits, h = lm(x, return_hidden=True)
    if target_fn is None:
        z_hats, z_targets, z_pool = jepa(h=h)
    else:
        z_targets = target_fn(h)
        z_ctx = jepa.ctx_encoder(h[:, : jepa.split])
        z_pool = z_ctx.mean(dim=1)
        z_hats = [jepa.predictor(z_pool, i) for i in range(len(jepa.horizons))]
    loss_aux, _ = jepa_loss(
        z_hats, z_targets, z_pool, cfg["var_coef"], cfg["cov_coef"],
        whiten=jepa.whiten, reg_pool=cfg["reg_pool"],
    )
    loss_lm = lm_loss(logits, y)
    if cfg["grad_balance"]:
        opt.zero_grad(set_to_none=True)
        loss_lm.backward(retain_graph=True)
        lm_grads = {
            n: p.grad.detach().clone() for n, p in lm.named_parameters() if p.grad is not None
        }
        opt.zero_grad(set_to_none=True)
        (cfg["lam"] * loss_aux).backward()
        aux_grads = {
            n: p.grad.detach().clone() for n, p in lm.named_parameters() if p.grad is not None
        }
        gnorm_lm = math.sqrt(sum(float(g.pow(2).sum()) for g in lm_grads.values()))
        gnorm_aux = math.sqrt(sum(float(g.pow(2).sum()) for g in aux_grads.values()))
        scale = min(1.0, cfg["aux_grad_ratio"] * gnorm_lm / max(gnorm_aux, 1e-12))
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
        loss = loss_lm + cfg["lam"] * loss_aux
        loss.backward()
        gnorm_lm = float("nan")
        gnorm_aux = float("nan")
        scale = 1.0
    torch.nn.utils.clip_grad_norm_([p for p in lm.parameters() if p.requires_grad], 1.0)
    opt.step()
    jepa.ema_update(cfg["ema"])
    return {
        "step": step + 1,
        "loss_lm": float(loss_lm.item()),
        "loss_aux": float(loss_aux.item()),
        "grad_scale": float(scale),
        "gnorm_lm": float(gnorm_lm),
        "gnorm_aux": float(gnorm_aux),
    }


def eval_unit_bytes(lm, row):
    """Unite d'evaluation de la cooperation : perte CE moyenne du lot + nb jetons.

    Meme calcul que metrics.eval_loss : loss.item() * y.numel() ajoute en float64.
    """
    import struct

    import torch
    import torch.nn.functional as F

    with torch.no_grad():
        x = torch.as_tensor(row[:, :-1], dtype=torch.long)
        y = torch.as_tensor(row[:, 1:], dtype=torch.long)
        logits = lm(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        return struct.pack("<dq", float(loss.item()), int(y.numel()))


def eval_compute(lm, eval_batches):
    def compute(units):
        out = bytearray()
        for u in units:
            out += eval_unit_bytes(lm, eval_batches[int(u)])
        return bytes(out)
    return compute


def eval_reduce_step(acc, chunk):
    """Reduction ordonnee : ajoute chaque lot dans l'ordre exact d'ecriture."""
    import struct

    nats = acc["nats"]
    n = acc["n"]
    for off in range(0, len(chunk), 16):
        loss_val, n_tok = struct.unpack("<dq", chunk[off : off + 16])
        nats += loss_val * n_tok
        n += n_tok
    acc["nats"] = nats
    acc["n"] = n
    return acc


# --------------------------------------------------------------------------- #
# Moteur de paquets : execution et reduction ordonnee
# --------------------------------------------------------------------------- #
def make_packet_config(**overrides):
    ensure_paquet_paths()
    import engine as peng

    kw = dict(
        measured_cap_bytes=CAP_BYTES,
        safety_fraction=SAFETY_FRACTION,
        disk_reserve_bytes=DISK_RESERVE_BYTES,
    )
    kw.update(overrides)
    return peng.EngineConfig(**kw)


def run_packets(name, workdir, units, compute, bytes_per_unit, disk_bytes_per_unit,
                destination=None, max_packet_units=None, config_overrides=None,
                ordered_reduce_step=None, reduce_initial=None, fresh=True):
    """Execute un calcul par paquets et renvoie (resume, reduction)."""
    ensure_paquet_paths()
    import engine as peng

    if fresh and os.path.isdir(workdir):
        shutil.rmtree(workdir)
    os.makedirs(workdir, exist_ok=True)
    cfg = make_packet_config(**(config_overrides or {}))
    if max_packet_units is not None:
        cfg.max_packet_units = int(max_packet_units)
    eng = peng.PacketEngine(workdir, cfg)
    try:
        res = eng.run(
            name, units, compute, bytes_per_unit,
            destination=destination, keep_parts=True, log_events=False,
            disk_bytes_per_unit=disk_bytes_per_unit,
        )
        reduced = None
        if ordered_reduce_step is not None:
            reduced = eng.ordered_reduce(dict(reduce_initial or {}), ordered_reduce_step)
        summary = {
            "name": name,
            "units_total": int(res.units_total),
            "packets": int(res.packets),
            "max_packet_units": int(res.max_packet_units),
            "min_packet_units": int(res.min_packet_units),
            "part_files": len(set(res.part_files_written)),
            "disk_output_bytes": int(res.disk_output_bytes),
            "disk_peak_bytes": int(res.disk_peak_bytes),
            "spool_s": float(res.spool_s),
            "compute_s": float(res.compute_s),
            "total_s": float(res.total_s),
            "rss_start": int(res.rss_start),
            "rss_peak_sampled": int(res.rss_peak_sampled),
            "vmhwm": int(res.vmhwm),
            "oom_retries": int(res.oom_retries),
            "cpu_throttles": int(res.cpu_throttles),
            "mem_throttles": int(res.mem_throttles),
            "pending_final": int(res.pending_final),
            "bytes_per_unit_declared": int(res.bytes_per_unit_declared),
            "bytes_per_unit_effective": int(res.bytes_per_unit_effective),
            "disk_bytes_per_unit": int(res.disk_bytes_per_unit),
            "disk_guard_enabled": bool(res.disk_guard_enabled),
            "disk_checked_available_start": int(res.disk_checked_available_start),
            "output_sha256": res.output_sha256,
        }
        return summary, reduced
    finally:
        eng.close()


def read_file_bytes(path):
    with open(path, "rb") as f:
        return f.read()


def write_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
