"""Opérations de la brique « Mémoire Titans + Test-Time Training » réutilisées
par les trois modes d'exécution : normal (un processus), par étapes, par paquets.

Trois axes :
  M : écriture et lecture de la mémoire à long terme Titans sur des contextes
      de 128 jetons ;
  R : rejeu (tâche A langue -> tâche B rappel associatif -> tâche C comptage)
      avec 10 % de rejeu, configuration finale `titans_rejeu10` ;
  T : adaptation en test (TTT) sur un flux de blocs de 128 jetons, état V
      transporté d'un bloc au suivant.

Toutes les opérations par unité sont strictement séquentielles et identiques
dans les trois modes. Seul le découpage change.
"""
from __future__ import annotations

import copy
import json
import math
import os
import struct
import time

import numpy as np
import torch
import torch.nn.functional as F

import bootstrap  # noqa: F401  (chemins)

from pulse.assoc_data import make_batch  # noqa: E402
from pulse.model import build, count_params  # noqa: E402
from pulse.remedies import AssocBuffer, ReplayBuffer  # noqa: E402
from pulse.task_c import make_count_batch  # noqa: E402
from pulse.train import batch_from, set_seed  # noqa: E402

T_CTX = 128
# 1 thread : les processus des autres chantiers chargent le VM partagé et 4 threads
# font tourner OpenMP à vide (14 s/pas mesuré contre 0,21 s/pas à 1 thread).
THREADS = int(os.environ.get("PULSE_THREADS", "1"))
SEED = 1337
VOCAB = 378
STEPS_R = 250
W_REPLAY = 0.10
N_MEM = 512
N_TTT = 32
REC_MEM = 32 * 32 * 4 + 128 * 4 + 8      # 4 616 octets
REC_TTT = 8 + VOCAB * 4                   # 1 520 octets
DECL_MEM_BPU = 128 * 128 * 4 + 128 * 4 + 128 * 4   # 66 560 o / contexte
DECL_TTT_BPU = 128 * 128 * 4 + 16 * 128 * 4 + 128 * 4 + VOCAB * 4  # 76 704 o
DECL_R_BPU = 2_000_000                    # 2 Mo par pas (estimation large)
GUARD_BYTES = 5_800_000_000


def init_runtime():
    torch.set_num_threads(THREADS)


# --------------------------------------------------------------------------- #
# Données
# --------------------------------------------------------------------------- #
def load_data():
    proc = os.path.join(bootstrap.DATA_ROOT, "proc")
    tr = np.load(os.path.join(proc, "train.npy"))
    va = np.load(os.path.join(proc, "val.npy"))
    te = np.load(os.path.join(proc, "test.npy"))
    nch = np.load(os.path.join(proc, "n_chars.npy"))
    vocab = int(max(tr.max(), va.max(), te.max())) + 1
    return tr, va, te, nch, vocab


def ctx_tokens(tokens, i):
    n = len(tokens) - T_CTX - 1
    s = (i * T_CTX) % n
    return np.asarray(tokens[s:s + T_CTX], dtype=np.int64)


def ttt_block(va, i):
    n = len(va) - T_CTX - 1
    s = (i * T_CTX) % n
    x = np.asarray(va[s:s + T_CTX], dtype=np.int64)
    y = np.asarray(va[s + 1:s + T_CTX + 1], dtype=np.int64)
    return torch.from_numpy(x)[None], torch.from_numpy(y)[None]


# --------------------------------------------------------------------------- #
# Axe M : mémoire Titans à long terme
# --------------------------------------------------------------------------- #
def build_titans_model(vocab=VOCAB, seed=SEED):
    set_seed(seed)
    m = build("titans", vocab)
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def init_mem_state():
    z = torch.zeros(1, 32, 32, dtype=torch.float32)
    return {"M": z.clone(), "S": z.clone()}


@torch.no_grad()
def mem_hidden(model, tol):
    x = torch.from_numpy(np.asarray(tol, dtype=np.int64))[None]
    h, _ = model.gru(model.emb(x))
    return h


@torch.no_grad()
def mem_write_read(model, state, h):
    y, new_state = model.titans(h, state)
    y_last = y[0, -1].detach().reshape(-1).numpy().astype(np.float32)
    energy = float(np.sum(y_last.astype(np.float64) ** 2))
    mbytes = new_state["M"].detach().contiguous().reshape(-1).numpy().astype(np.float32).tobytes()
    rec = mbytes + y_last.tobytes() + struct.pack("<d", energy)
    return new_state, rec


def n_mem():
    return int(os.environ.get("PULSE_N_MEM", N_MEM))


def run_normal_M(out_dir, n_ctx=None, seed=SEED):
    init_runtime()
    tr, _va, _te, _nch, vocab = load_data()
    n_ctx = n_mem() if n_ctx is None else n_ctx
    model = build_titans_model(vocab, seed)
    state = init_mem_state()
    t0 = time.time()
    hs = [mem_hidden(model, ctx_tokens(tr, i)) for i in range(n_ctx)]
    recs = bytearray()
    with torch.no_grad():
        for i in range(n_ctx):
            state, rec = mem_write_read(model, state, hs[i])
            recs += rec
    wall = time.time() - t0
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "records.bin"), "wb") as f:
        f.write(recs)
    np.save(os.path.join(out_dir, "state_M.npy"),
            state["M"].detach().reshape(1, 32, 32).numpy().astype(np.float32))
    np.save(os.path.join(out_dir, "state_S.npy"),
            state["S"].detach().reshape(1, 32, 32).numpy().astype(np.float32))
    energies = [struct.unpack("<d", recs[k * REC_MEM + REC_MEM - 8:(k + 1) * REC_MEM])[0]
                for k in range(n_ctx)]
    direct_sum = 0.0
    for e in energies:
        direct_sum += e
    metrics = {
        "axe": "M", "mode": "normal", "n_ctx": n_ctx, "records_bytes": len(recs),
        "wall_s": wall, "energy_sum_bits": struct.pack("<d", direct_sum).hex(),
        "records_sha256": __import__("hashlib").sha256(bytes(recs)).hexdigest(),
    }
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=1)
    return metrics


# --------------------------------------------------------------------------- #
# Axe R : rejeu (A -> B -> C, bras titans_rejeu10, mêmes réglages que la pièce 3)
# --------------------------------------------------------------------------- #
def make_opt_A(model):
    return torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01, betas=(0.9, 0.95))


def make_opt_B(model):
    return torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=0.01)


def _cos_lr(step, total, base_lr):
    return base_lr * (0.5 * (1 + math.cos(math.pi * min(step, total) / total)))


def step_A(model, opt, tr, gen, step, total=STEPS_R):
    lr = _cos_lr(step, total, 3e-3)
    for g in opt.param_groups:
        g["lr"] = lr
    x, y = batch_from(tr, 16, T_CTX, gen)
    logits, _ = model(x)
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    return float(loss.item())


def step_B(model, opt, bufA, gen, step, total=STEPS_R, w=W_REPLAY):
    lr = _cos_lr(step, total, 5e-3)
    for g in opt.param_groups:
        g["lr"] = lr
    x, y, m, _ = make_batch(gen, 32, 8, 40)
    xb, yb, mb = torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(m)
    logits, _ = model(xb)
    loss = F.cross_entropy(logits[mb], yb[mb])
    if w > 0:
        xa, ya = bufA.sample(max(1, int(round(w * 32))), gen)
        la, _ = model(xa)
        loss_a = F.cross_entropy(la.reshape(-1, la.shape[-1]), ya.reshape(-1))
        loss = (1 - w) * loss + w * loss_a
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    return float(loss.item())


def step_C(model, opt, bufA, bufB, gen, step, total=STEPS_R, w=W_REPLAY):
    lr = _cos_lr(step, total, 5e-3)
    for g in opt.param_groups:
        g["lr"] = lr
    x, y, m = make_count_batch(gen, 32)
    xb, yb, mb = torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(m)
    logits, _ = model(xb)
    loss = F.cross_entropy(logits[mb], yb[mb])
    if w > 0:
        k = max(1, int(round(w * 32 / 2)))
        xa, ya = bufA.sample(k, gen)
        la, _ = model(xa)
        loss_a = F.cross_entropy(la.reshape(-1, la.shape[-1]), ya.reshape(-1))
        xb2, yb2, mb2 = bufB.sample(k, gen)
        lb, _ = model(torch.from_numpy(xb2))
        loss_b = F.cross_entropy(lb[torch.from_numpy(mb2)],
                                 torch.from_numpy(yb2)[torch.from_numpy(mb2)])
        loss = (1 - w) * loss + 0.5 * w * loss_a + 0.5 * w * loss_b
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    return float(loss.item())


def make_bufA(tr, seed=SEED):
    return ReplayBuffer(48, T_CTX).fill(tr, np.random.default_rng(seed + 1))


def save_bufA(path, bufA):
    arr = np.stack(bufA.data).astype(np.int32)
    np.save(path, arr)
    return arr.nbytes


def load_bufA(path):
    arr = np.load(path)
    b = ReplayBuffer(48, T_CTX)
    b.data = [arr[i].copy() for i in range(arr.shape[0])]
    return b


def make_bufB(seed=SEED):
    return AssocBuffer(8).fill(np.random.default_rng(seed + 2))


def save_bufB(path, bufB):
    arrays = {}
    for i, item in enumerate(bufB.items):
        for j, arr in enumerate(item):
            arrays[f"a{j}_{i}"] = arr
    np.savez(path, **arrays)
    return os.path.getsize(path) if os.path.exists(path) else sum(a.nbytes for a in arrays.values())


def load_bufB(path):
    z = np.load(path)
    n = len([k for k in z.files if k.startswith("a0_")])
    nfields = len({k.split("_")[0] for k in z.files})
    b = AssocBuffer(n)
    b.items = [tuple(z[f"a{j}_{i}"] for j in range(nfields)) for i in range(n)]
    return b


def eval_metrics(model, va, nch, stage):
    from bench.common import eval_bpc
    from bench.retention3 import eval_B, eval_C
    out = {}
    if stage in ("A", "B", "C"):
        bpc, _ = eval_bpc(model, va, nch)
        out["bpc_A"] = float(bpc)
    if stage == "B":
        acc, bits = eval_B(model)
        out["b1"] = float(acc)
        out["bit1"] = float(bits)
    if stage == "C":
        acc, bits = eval_B(model)
        out["b2"] = float(acc)
        out["bit2"] = float(bits)
        accc, bitsc = eval_C(model)
        out["c"] = float(accc)
        out["bitc"] = float(bitsc)
    return out


def run_normal_R(out_dir, steps=STEPS_R, seed=SEED):
    """Exécution normale : les fonctions d'origine de la brique, en un processus."""
    init_runtime()
    tr, va, te, nch, vocab = load_data()
    from bench.common import eval_bpc
    from bench.retention3 import eval_B, eval_C, phase_B, phase_C, train_A
    from pulse.remedies import QuotaReplay

    t0 = time.time()
    set_seed(seed)
    model = build("titans", vocab)
    train_A(model, tr, steps, seed=seed)
    a0, _ = eval_bpc(model, va, nch)
    bufA = ReplayBuffer(48, T_CTX).fill(tr, np.random.default_rng(seed + 1))
    phase_B(model, steps, W_REPLAY, bufA)
    a1, _ = eval_bpc(model, va, nch)
    b1, bit1 = eval_B(model)
    bufB = QuotaReplay(48, T_CTX).add_episodes("B", np.random.default_rng(seed + 2)).ep["B"]
    phase_C(model, steps, W_REPLAY, bufA, bufB)
    a2, _ = eval_bpc(model, va, nch)
    b2, bit2 = eval_B(model)
    c, bitc = eval_C(model)
    wall = time.time() - t0
    os.makedirs(out_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(out_dir, "model_state.pt"))
    metrics = {
        "axe": "R", "mode": "normal", "steps": steps, "seed": seed,
        "params": count_params(model), "a0": float(a0), "a1": float(a1), "a2": float(a2),
        "b1": float(b1), "bit1": float(bit1), "b2": float(b2), "bit2": float(bit2),
        "c": float(c), "bitc": float(bitc), "wall_s": wall,
    }
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=1)
    return metrics


# --------------------------------------------------------------------------- #
# Axe T : adaptation en test (TTT)
# --------------------------------------------------------------------------- #
def build_ttt_model(vocab=VOCAB, seed=SEED):
    set_seed(seed)
    m = build("ttt", vocab)
    m.eval()
    return m


def init_ttt_state():
    return {"h": None, "M": None, "V": None}


@torch.no_grad()
def ttt_step(model, state, va, i):
    x, tgt = ttt_block(va, i)
    logits, new_state = model(x, state)
    loss = float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                 tgt.reshape(-1)).item())
    last = logits[0, -1].detach().numpy().astype(np.float32)
    rec = struct.pack("<d", loss) + last.tobytes()
    return new_state, rec, loss


def n_ttt():
    return int(os.environ.get("PULSE_N_TTT", N_TTT))


def run_normal_T(out_dir, n_blocks=None, seed=SEED):
    init_runtime()
    _tr, va, _te, _nch, vocab = load_data()
    n_blocks = n_ttt() if n_blocks is None else n_blocks
    model = build_ttt_model(vocab, seed)
    state = init_ttt_state()
    recs = bytearray()
    losses = []
    t0 = time.time()
    for i in range(n_blocks):
        state, rec, loss = ttt_step(model, state, va, i)
        recs += rec
        losses.append(loss)
    wall = time.time() - t0
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "records.bin"), "wb") as f:
        f.write(recs)
    torch.save(state, os.path.join(out_dir, "state_ttt.pt"))
    direct = 0.0
    for x in losses:
        direct += x
    metrics = {
        "axe": "T", "mode": "normal", "n_blocks": n_blocks, "records_bytes": len(recs),
        "wall_s": wall, "loss_sum_bits": struct.pack("<d", direct).hex(),
        "loss_first": losses[0], "loss_last": losses[-1],
        "records_sha256": __import__("hashlib").sha256(bytes(recs)).hexdigest(),
    }
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=1)
    return metrics


# --------------------------------------------------------------------------- #
# Comparaison de deux sorties (normal vs étapes / paquets)
# --------------------------------------------------------------------------- #
def sha256_file(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def compare_M(dir_a, dir_b):
    ra = open(os.path.join(dir_a, "records.bin"), "rb").read()
    rb = open(os.path.join(dir_b, "records.bin"), "rb").read()
    n = len(ra) // REC_MEM
    # les enregistrements contiennent 4608 o de float32 (M + lecture) puis 8 o de float64
    if ra == rb:
        max_diff = 0.0
    elif len(ra) != len(rb) or len(ra) % REC_MEM:
        max_diff = float("nan")
    else:
        max_diff = 0.0
        for k in range(n):
            a32 = np.frombuffer(ra[k * REC_MEM:k * REC_MEM + 4608], dtype=np.float32)
            b32 = np.frombuffer(rb[k * REC_MEM:k * REC_MEM + 4608], dtype=np.float32)
            max_diff = max(max_diff, float(np.max(np.abs(a32 - b32))))
            ea = struct.unpack_from("<d", ra, k * REC_MEM + 4608)[0]
            eb = struct.unpack_from("<d", rb, k * REC_MEM + 4608)[0]
            max_diff = max(max_diff, abs(ea - eb))
    ma = np.load(os.path.join(dir_a, "state_M.npy"))
    mb = np.load(os.path.join(dir_b, "state_M.npy"))
    sa = np.load(os.path.join(dir_a, "state_S.npy"))
    sb = np.load(os.path.join(dir_b, "state_S.npy"))
    return {
        "records_identiques": ra == rb, "records_len_a": len(ra), "records_len_b": len(rb),
        "records_max_abs_diff": max_diff,
        "records_sha256_a": __import__("hashlib").sha256(ra).hexdigest(),
        "records_sha256_b": __import__("hashlib").sha256(rb).hexdigest(),
        "state_M_identique": bool(np.array_equal(ma, mb)),
        "state_M_max_abs_diff": float(np.max(np.abs(ma - mb))) if ma.shape == mb.shape else float("nan"),
        "state_S_identique": bool(np.array_equal(sa, sb)),
    }


def compare_T(dir_a, dir_b):
    ra = open(os.path.join(dir_a, "records.bin"), "rb").read()
    rb = open(os.path.join(dir_b, "records.bin"), "rb").read()
    n = len(ra) // REC_TTT
    # partie flottante : tout sauf les 8 octets de perte en tête de chaque record
    def floats(buf):
        return np.concatenate([
            np.frombuffer(buf[k * REC_TTT + 8:(k + 1) * REC_TTT], dtype=np.float32)
            for k in range(n)])
    fa, fb = floats(ra), floats(rb)
    max_diff = float(np.max(np.abs(fa - fb))) if len(fa) == len(fb) and len(fa) else float("nan")
    sa = torch.load(os.path.join(dir_a, "state_ttt.pt"), map_location="cpu", weights_only=False)
    sb = torch.load(os.path.join(dir_b, "state_ttt.pt"), map_location="cpu", weights_only=False)
    v_diff = float((sa["V"] - sb["V"]).abs().max().item())
    return {
        "records_identiques": ra == rb, "records_len_a": len(ra), "records_len_b": len(rb),
        "records_max_abs_diff": max_diff,
        "records_sha256_a": __import__("hashlib").sha256(ra).hexdigest(),
        "records_sha256_b": __import__("hashlib").sha256(rb).hexdigest(),
        "state_V_identique": bool(torch.equal(sa["V"], sb["V"])),
        "state_V_max_abs_diff": v_diff,
    }


def compare_R(dir_a, dir_b):
    ma = torch.load(os.path.join(dir_a, "model_state.pt"), map_location="cpu", weights_only=False)
    mb = torch.load(os.path.join(dir_b, "model_state.pt"), map_location="cpu", weights_only=False)
    keys = sorted(ma.keys())
    same = set(keys) == set(mb.keys())
    max_diff = 0.0
    if same:
        for k in keys:
            d = float((ma[k].float() - mb[k].float()).abs().max().item())
            max_diff = max(max_diff, d)
            if not torch.equal(ma[k], mb[k]):
                same = False
    ja = json.load(open(os.path.join(dir_a, "metrics.json")))
    jb = json.load(open(os.path.join(dir_b, "metrics.json")))
    diff_metrics = {}
    for k in ("a0", "a1", "a2", "b1", "bit1", "b2", "bit2", "c", "bitc"):
        if k in ja and k in jb:
            diff_metrics[k] = abs(float(ja[k]) - float(jb[k]))
    return {
        "state_dict_identique": bool(same),
        "state_max_abs_diff": max_diff,
        "metrics_max_abs_diff": max(diff_metrics.values()) if diff_metrics else float("nan"),
        "metrics_diff": diff_metrics,
        "metrics_a": {k: ja.get(k) for k in ("a0", "a1", "a2", "b1", "b2", "c")},
        "metrics_b": {k: jb.get(k) for k in ("a0", "a1", "a2", "b1", "b2", "c")},
    }
