"""Socle commun : chemins, etat du modele, ckpt et appels au moteur de paquets."""
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ETAPES_DIR = Path(__file__).resolve().parents[1]
CODE_DIR = ETAPES_DIR.parent / "code"
for _p in (str(ETAPES_DIR), str(CODE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from pulse.harness import ArmCfg, MAIN  # noqa: E402
from pulse.model import PulseNet  # noqa: E402
from pulse.router import Router, descriptor  # noqa: E402
from pulse.tasks import N_OUT, D_IN, build_tasks  # noqa: E402

from pulse_essaim import ckpt  # noqa: E402
from moteur_paquets.engine import EngineConfig, PacketEngine  # noqa: E402

FULL_CFG = ArmCfg("full")
HALO = 0.25
GUARD_BYTES = 5_800_000_000
PACKET_CAP_BYTES = 6_210_000_000
PACKET_SAFETY = 0.80
PACKET_EST_BPU_DEFAULT = 4


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def tensor_sha(t):
    a = np.ascontiguousarray(t.detach().cpu().numpy())
    return sha256_bytes(a.tobytes())


def new_packet_engine(workdir, max_packet_units=None, disk_quota_bytes=None,
                      disk_reserve_bytes=512 * 1024 * 1024, sampler_interval_s=0.005):
    workdir = str(workdir)
    if os.path.exists(workdir):
        shutil.rmtree(workdir)
    cfg = EngineConfig(
        measured_cap_bytes=PACKET_CAP_BYTES,
        safety_fraction=PACKET_SAFETY,
        max_packet_units=max_packet_units,
        disk_quota_bytes=disk_quota_bytes,
        disk_reserve_bytes=disk_reserve_bytes,
        sampler_interval_s=sampler_interval_s,
    )
    return PacketEngine(workdir, cfg)


def packet_summary(res):
    d = res.to_dict()
    keep = ("units_total", "packets", "max_packet_units", "min_packet_units",
            "avg_packet_units", "bytes_per_unit_declared", "bytes_per_unit_effective",
            "spool_s", "compute_s", "total_s", "disk_output_bytes", "rss_peak_sampled",
            "vmhwm", "oom_retries", "pending_final", "cpu_throttles", "mem_throttles",
            "output_sha256", "part_files_written")
    out = {k: d.get(k) for k in keep}
    out["packet_units"] = [int(e["units"]) for e in d.get("events", [])]
    return out


# --------------------------------------------------------------------------- #
# Etat du modele v1 (bras full) : poids, tags, RNG.
# --------------------------------------------------------------------------- #
def build_initial_state(seed, n_out=N_OUT, h=MAIN["h_init"]):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed * 1000 + 7)
    model = PulseNet(n_out=n_out, h=h, seed=seed)
    return {
        "seed": int(seed),
        "h": int(model.n_neurons()),
        "n_out": int(n_out),
        "W_in": model.W_in.detach().clone(),
        "b_in": model.b_in.detach().clone(),
        "W_out": model.W_out.detach().clone(),
        "b_out": model.b_out.detach().clone(),
        "pos": model.pos.detach().clone(),
        "Cw": model.Cw.detach().clone(),
        "tags": {int(k): list(v) for k, v in model.tags.items()},
        "core": {int(k): list(v) for k, v in model.core.items()},
        "mask": model.mask.detach().clone(),
        "frozen_cols": model.frozen_cols.detach().clone(),
        "gen_state": gen.get_state().clone(),
        "rng_state": torch.get_rng_state().clone(),
        "task_results": [],
        "geo": [],
        "acc_after": {},
    }


def load_model_from_state(state, n_out=N_OUT):
    model = PulseNet(n_out=n_out, h=int(state["h"]), seed=0)
    with torch.no_grad():
        model.W_in.copy_(state["W_in"])
        model.b_in.copy_(state["b_in"])
        model.W_out.copy_(state["W_out"])
        model.b_out.copy_(state["b_out"])
        model.pos.copy_(state["pos"])
        model.Cw.copy_(state["Cw"])
        model.mask = state["mask"].clone()
        model.frozen_cols = state["frozen_cols"].clone()
    model.tags = {int(k): list(v) for k, v in state["tags"].items()}
    model.core = {int(k): list(v) for k, v in state["core"].items()}
    return model


def capture_model_state(model, state):
    out = dict(state)
    out["h"] = int(model.n_neurons())
    out["W_in"] = model.W_in.detach().clone()
    out["b_in"] = model.b_in.detach().clone()
    out["W_out"] = model.W_out.detach().clone()
    out["b_out"] = model.b_out.detach().clone()
    out["pos"] = model.pos.detach().clone()
    out["Cw"] = model.Cw.detach().clone()
    out["tags"] = {int(k): list(v) for k, v in model.tags.items()}
    out["core"] = {int(k): list(v) for k, v in model.core.items()}
    out["mask"] = model.mask.detach().clone()
    out["frozen_cols"] = model.frozen_cols.detach().clone()
    return out


def save_state(path, state):
    return ckpt.save_torch(path, state)


def load_state(path):
    return ckpt.load_torch(path)


# --------------------------------------------------------------------------- #
# Calculs par paquets.
# --------------------------------------------------------------------------- #
def packet_tag_mean(model, task, mask, workdir, max_packet_units=None):
    """Moyenne d'activation par neurone, en paquets de neurones.

    Le decoupage par neurone est exact : chaque neurone ne depend que de sa ligne
    W_in et de son biais (hidden = relu(x @ W_in.T + b) * mask).
    """
    h = model.n_neurons()
    mask = mask.bool().detach()
    x = task.train_x
    eng = new_packet_engine(workdir, max_packet_units=max_packet_units)
    try:
        def compute(ids):
            s = slice(ids.start, ids.stop)
            with torch.no_grad():
                z = x @ model.W_in[s].T + model.b_in[s]
                hb = F.relu(z) * mask[s]
                mean = hb.mean(0).detach().cpu().numpy().astype("<f4")
            return mean.tobytes()

        res = eng.run("tag_mean", range(h), compute, bytes_per_unit=4,
                      destination=os.path.join(workdir, "tag_mean.bin"),
                      disk_bytes_per_unit=4, keep_parts=False)
        mean_np = np.fromfile(os.path.join(workdir, "tag_mean.bin"), dtype="<f4")
        mean_act = torch.from_numpy(mean_np.copy())
        return mean_act, packet_summary(res)
    finally:
        eng.close()


def packet_predict(model, task, mask, split, comm, workdir, max_packet_units=None):
    """Predictions d'une tache sur un split, en paquets d'exemples."""
    x, y = (task.train_x, task.train_y) if split == "train" else (task.test_x, task.test_y)
    n = int(x.shape[0])
    mask = mask.bool().detach()
    eng = new_packet_engine(workdir, max_packet_units=max_packet_units)
    try:
        def compute(rows):
            s = slice(rows.start, rows.stop)
            with torch.no_grad():
                out = model(x[s], mask=mask, comm=comm, sample=False)
                pred = out[:, task.slice].argmax(1).to(torch.int32)
            return pred.numpy().astype("<i4").tobytes()

        res = eng.run("predict", range(n), compute, bytes_per_unit=4,
                      destination=os.path.join(workdir, "pred.bin"),
                      disk_bytes_per_unit=4, keep_parts=False)
        pred_np = np.fromfile(os.path.join(workdir, "pred.bin"), dtype="<i4")
        pred_t = torch.from_numpy(pred_np.astype(np.int64))
        acc = float((pred_np == y.numpy()).mean())
        return pred_t, acc, packet_summary(res)
    finally:
        eng.close()


def packet_train_steps(model, task, mask, frozen_cols, gen, steps, workdir,
                       comm=True, max_packet_units=None):
    """Boucle d'entrainement v1 (Adam, 150 pas) executee par paquets de pas.

    Un paquet de pas s'execute dans l'ordre, avec le meme generateur et le meme
    etat d'optimiseur : l'ordre des tirages et des mises a jour est identique.
    """
    mask = mask.bool().detach()
    model.set_freeze(mask, frozen_cols)
    opt = torch.optim.Adam(model.parameters(), lr=MAIN["lr"])
    eng = new_packet_engine(workdir, max_packet_units=max_packet_units)
    try:
        def compute(step_ids):
            losses = []
            for _ in step_ids:
                xb, yb = _batch(task, "train", MAIN["batch"], gen)
                out = model(xb, mask=mask, comm=comm, sample=True)
                loss = F.cross_entropy(out[:, task.slice], yb)
                opt.zero_grad()
                loss.backward()
                model.post_backward()
                opt.step()
                model.post_step()
                losses.append(float(loss.item()))
            return np.asarray(losses, dtype="<f4").tobytes()

        res = eng.run("train_steps", range(steps), compute, bytes_per_unit=4,
                      destination=os.path.join(workdir, "losses.bin"),
                      disk_bytes_per_unit=4, keep_parts=False)
        return packet_summary(res)
    finally:
        eng.close()


def _batch(task, split, bs, g):
    x, y = (task.train_x, task.train_y) if split == "train" else (task.test_x, task.test_y)
    idx = torch.randint(0, x.shape[0], (bs,), generator=g)
    return x[idx], y[idx]


def make_descriptor_indices(tasks, split, subsets, batch, seed):
    """Memes tirages que pulse.router.make_descriptors, sans calculer les descriptions."""
    g = torch.Generator().manual_seed(seed)
    idx_list, task_ids = [], []
    for t in tasks:
        data = t.train_x if split == "train" else t.test_x
        for _ in range(subsets):
            idx = torch.randint(0, data.shape[0], (batch,), generator=g)
            idx_list.append(idx)
            task_ids.append(int(t.idx))
    return idx_list, task_ids


def packet_descriptors(tasks, split, subsets, batch, seed, workdir,
                       max_packet_units=None):
    """Descriptions de taches (52 valeurs) calculees en paquets d'exemples."""
    idx_list, task_ids = make_descriptor_indices(tasks, split, subsets, batch, seed)
    data_by_idx = {int(t.idx): (t.train_x if split == "train" else t.test_x) for t in tasks}
    n = len(idx_list)
    eng = new_packet_engine(workdir, max_packet_units=max_packet_units)
    try:
        def compute(units):
            out = []
            for u in units:
                xb = data_by_idx[task_ids[u]][idx_list[u]]
                out.append(descriptor(xb).detach().cpu().numpy().astype("<f4"))
            return np.stack(out, 0).tobytes()

        res = eng.run("descriptors", range(n), compute, bytes_per_unit=52 * 4,
                      destination=os.path.join(workdir, "desc.bin"),
                      disk_bytes_per_unit=52 * 4, keep_parts=False)
        arr = np.fromfile(os.path.join(workdir, "desc.bin"), dtype="<f4").reshape(n, 52)
        d = torch.from_numpy(arr.copy())
        y = torch.tensor(task_ids, dtype=torch.long)
        return d, y, packet_summary(res)
    finally:
        eng.close()


def save_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def cpu_only():
    torch.set_num_threads(1)
