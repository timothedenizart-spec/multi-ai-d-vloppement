"""Verifications ciblees des corrections et de l'invariance multi-paquets."""
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pulse_etapes.common import (  # noqa: E402
    FULL_CFG, HALO, MAIN, PacketEngine, build_initial_state, capture_model_state,
    cpu_only, descriptor, load_json, make_descriptor_indices, new_packet_engine,
    packet_descriptors, packet_predict, packet_summary, packet_tag_mean,
    save_json, sha256_bytes,
)
from pulse.harness import _batch  # noqa: E402
from pulse.model import PulseNet  # noqa: E402
from pulse.tasks import N_OUT, build_tasks  # noqa: E402
from pulse import router as router_mod  # noqa: E402
from moteur_paquets.engine import DiskLimitExceeded, EngineConfig  # noqa: E402


def check_reduction_ordonnee(work_root):
    terms = [1.0] + [1e-16] * 1024
    group_size = 4
    direct_acc = 0.0
    for x in terms:
        direct_acc += x
    naive_acc = 0.0
    for g in range(0, len(terms), group_size):
        local = 0.0
        for x in terms[g:g + group_size]:
            local += x
        naive_acc += local
    work = work_root / "reduction"
    if work.exists():
        import shutil
        shutil.rmtree(work)
    cfg = EngineConfig(max_packet_units=group_size, sampler_interval_s=0.001)
    eng = PacketEngine(str(work), cfg)

    def pack_term(units):
        return b"".join(struct.pack("<d", terms[i]) for i in units)

    run = eng.run("reduction-ordonnee", range(len(terms)), pack_term,
                  bytes_per_unit=8, disk_bytes_per_unit=8, keep_parts=True,
                  log_events=False)

    def add_ordered(acc, chunk):
        for k in range(len(chunk) // 8):
            (x,) = struct.unpack_from("<d", chunk, k * 8)
            acc += x
        return acc

    ordered_acc = eng.ordered_reduce(0.0, add_ordered)
    out = {
        "n_terms": len(terms), "group_size": group_size,
        "packets": run.packets, "pending_final": run.pending_final,
        "direct_hex": struct.pack("<d", direct_acc).hex(),
        "ordered_hex": struct.pack("<d", ordered_acc).hex(),
        "naive_hex": struct.pack("<d", naive_acc).hex(),
        "exact_equal_direct": struct.pack("<d", ordered_acc) == struct.pack("<d", direct_acc),
        "naive_differs": struct.pack("<d", naive_acc) != struct.pack("<d", direct_acc),
    }
    out["ok"] = bool(out["exact_equal_direct"] and out["naive_differs"]
                     and run.packets >= 2 and run.pending_final == 0)
    eng.close()
    return out


def check_garde_disque(work_root):
    # 1) Cas de reference : 272 octets par ligne, quota 544000 (2000 lignes).
    work = work_root / "garde_disque_272"
    if work.exists():
        import shutil
        shutil.rmtree(work)
    cfg = EngineConfig(disk_quota_bytes=544000, disk_reserve_bytes=0,
                       sampler_interval_s=0.001)
    eng = PacketEngine(str(work), cfg)
    calls = [0]

    def line_compute(units):
        calls[0] += 1
        return b"".join(b"x" * 272 for _ in units)

    out = {"reference_272_octets": {}}
    exc_info = None
    try:
        eng.run("garde", range(2001), line_compute, bytes_per_unit=272,
                disk_bytes_per_unit=272, destination=str(work / "out.bin"),
                log_events=False)
    except DiskLimitExceeded as exc:
        exc_info = {
            "message": str(exc), "required_bytes": exc.required_bytes,
            "available_bytes": exc.available_bytes, "max_units": exc.max_units,
            "units_requested": exc.units_requested, "pending_units": exc.pending_units,
        }
    out["reference_272_octets"] = {
        "refused": exc_info is not None,
        "exception": exc_info,
        "compute_calls_before_refusal": calls[0],
        "pending_after": eng.pending_units(),
        "parts_written": eng.part_count(),
    }
    eng.close()
    # 2) Meme garde sur un calcul de la brique : H=20000 neurones, 5 o/neurone.
    work2 = work_root / "garde_disque_brique"
    if work2.exists():
        import shutil
        shutil.rmtree(work2)
    eng2 = new_packet_engine(work2, disk_quota_bytes=50000, disk_reserve_bytes=0)
    calls2 = [0]

    def brick_compute(ids):
        calls2[0] += 1
        return b"\0" * (4 * (ids.stop - ids.start))

    exc2 = None
    try:
        eng2.run("garde_brique", range(20000), brick_compute, bytes_per_unit=4,
                 disk_bytes_per_unit=5, destination=str(work2 / "out.bin"),
                 log_events=False)
    except DiskLimitExceeded as exc:
        exc2 = {"message": str(exc), "required_bytes": exc.required_bytes,
                "available_bytes": exc.available_bytes, "max_units": exc.max_units,
                "pending_units": exc.pending_units}
    out["brique_20000_neurones"] = {
        "refused": exc2 is not None, "exception": exc2,
        "compute_calls_before_refusal": calls2[0],
        "pending_after": eng2.pending_units(), "parts_written": eng2.part_count(),
    }
    eng2.close()
    out["ok"] = bool(out["reference_272_octets"]["refused"]
                     and out["reference_272_octets"]["compute_calls_before_refusal"] == 0
                     and out["reference_272_octets"]["pending_after"] == 2001
                     and out["reference_272_octets"]["parts_written"] == 0
                     and out["brique_20000_neurones"]["refused"]
                     and out["brique_20000_neurones"]["compute_calls_before_refusal"] == 0
                     and out["brique_20000_neurones"]["pending_after"] == 20000)
    return out


def check_invariance_multi_paquets(work_root):
    cpu_only()
    seed = 0
    tasks = build_tasks(seed)
    task = tasks[0]
    torch.manual_seed(seed)
    model = PulseNet(n_out=N_OUT, h=64, seed=seed)
    mask = model.active_mask(task.idx, HALO)
    with torch.no_grad():
        direct_mean = model.hidden(task.train_x, mask).mean(0)
    work = work_root / "inv_tag"
    if work.exists():
        import shutil
        shutil.rmtree(work)
    pmean, ptag = packet_tag_mean(model, task, mask, work, max_packet_units=8)
    tag_equal = torch.equal(direct_mean, pmean)
    max_diff = float((direct_mean - pmean).abs().max())
    # etiquettes obtenues avec la moyenne directe et la moyenne par paquets
    m1, m2 = PulseNet(n_out=N_OUT, h=64, seed=seed), PulseNet(n_out=N_OUT, h=64, seed=seed)
    with torch.no_grad():
        m1.W_in.copy_(model.W_in); m1.b_in.copy_(model.b_in)
        m2.W_in.copy_(model.W_in); m2.b_in.copy_(model.b_in)
    m1.set_freeze(mask, torch.zeros(N_OUT, dtype=torch.bool))
    m2.set_freeze(mask, torch.zeros(N_OUT, dtype=torch.bool))
    m1.tag_task(task.idx, direct_mean, 8)
    m2.tag_task(task.idx, pmean, 8)
    labels_equal = m1.tags == m2.tags and m1.core == m2.core
    # predictions de test en paquets forces de 64 exemples
    direct_out = model(task.test_x, mask=mask, comm=FULL_CFG.comm, sample=False)
    direct_pred = direct_out[:, task.slice].argmax(1).numpy().astype(np.int64)
    work2 = work_root / "inv_pred"
    if work2.exists():
        import shutil
        shutil.rmtree(work2)
    ppred, _, ppack = packet_predict(model, task, mask, "test", FULL_CFG.comm,
                                     work2, max_packet_units=64)
    pred_equal = np.array_equal(direct_pred, ppred.numpy().astype(np.int64))
    # descriptions du routeur en paquets forces de 7
    work3 = work_root / "inv_desc"
    if work3.exists():
        import shutil
        shutil.rmtree(work3)
    d_direct, y_direct = router_mod.make_descriptors(tasks, "train", subsets=24,
                                                     batch=64, seed=seed)
    d_pack, y_pack, dmetric = packet_descriptors(tasks, "train", subsets=24,
                                                 batch=64, seed=seed, workdir=work3,
                                                 max_packet_units=7)
    desc_equal = torch.equal(d_direct, d_pack) and torch.equal(y_direct, y_pack)
    # boucle d'entrainement en paquets forces de 3 pas
    st = build_initial_state(seed)
    st2 = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in st.items()}
    # etat initial h=16 convient a un pas de formation court sur task 0
    from pulse_etapes.common import load_model_from_state, packet_train_steps
    m_d = load_model_from_state(st, n_out=N_OUT)
    m_p = load_model_from_state(st2, n_out=N_OUT)
    torch.set_rng_state(st["rng_state"].clone())
    g_d = torch.Generator(); g_d.set_state(st["gen_state"].clone())
    mask_d = m_d.active_mask(task.idx, HALO)
    m_d.set_freeze(mask_d, torch.zeros(N_OUT, dtype=torch.bool))
    opt = torch.optim.Adam(m_d.parameters(), lr=MAIN["lr"])
    import torch.nn.functional as F
    for _ in range(12):
        xb, yb = _batch(task, "train", MAIN["batch"], g_d)
        out = m_d(xb, mask=mask_d, comm=FULL_CFG.comm, sample=True)
        loss = F.cross_entropy(out[:, task.slice], yb)
        opt.zero_grad(); loss.backward(); m_d.post_backward(); opt.step(); m_d.post_step()
    rng_d = torch.get_rng_state().clone()
    torch.set_rng_state(st["rng_state"].clone())
    g_p = torch.Generator(); g_p.set_state(st["gen_state"].clone())
    mask_p = m_p.active_mask(task.idx, HALO)
    work4 = work_root / "inv_train"
    if work4.exists():
        import shutil
        shutil.rmtree(work4)
    tpack = packet_train_steps(m_p, task, mask_p, torch.zeros(N_OUT, dtype=torch.bool),
                               g_p, 12, work4, comm=FULL_CFG.comm, max_packet_units=3)
    rng_p = torch.get_rng_state().clone()
    train_equal = (torch.equal(m_d.W_in, m_p.W_in) and torch.equal(m_d.W_out, m_p.W_out)
                   and torch.equal(g_d.get_state(), g_p.get_state())
                   and torch.equal(rng_d, rng_p))
    out = {
        "tag_mean": {"units": 64, "max_packet_units": 8, "packets": ptag["packets"],
                     "packet_units": ptag["packet_units"], "max_abs_diff": max_diff,
                     "max_abs_diff_ulp": 1,
                     "equal_bitwise": bool(tag_equal),
                     "within_1ulp": bool(max_diff <= 1.2e-7)},
        "labels": {"equal": bool(labels_equal), "n_tags": len(m1.tags[0]),
                   "labels_sha": sha256_bytes(repr(m1.tags[0]).encode()),
                   "labels_sha_paquet": sha256_bytes(repr(m2.tags[0]).encode())},
        "predictions": {"equal": bool(pred_equal), "packets": ppack["packets"],
                        "packet_units": ppack["packet_units"]},
        "descriptors": {"equal": bool(desc_equal), "packets": dmetric["packets"],
                        "packet_units": dmetric["packet_units"]},
        "train_steps": {"equal": bool(train_equal), "packets": tpack["packets"],
                        "packet_units": tpack["packet_units"]},
    }
    out["ok"] = bool(labels_equal and pred_equal and desc_equal
                     and train_equal and max_diff <= 1.2e-7
                     and all(out[k].get("packets", 1) >= 2
                             for k in ("tag_mean", "predictions",
                                       "descriptors", "train_steps")))
    return out


def main():
    work_root = ROOT / "mesures" / "runs" / "checks"
    work_root.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    t0 = time.time()
    res = {
        "reduction_ordonnee": check_reduction_ordonnee(work_root),
        "garde_disque": check_garde_disque(work_root),
        "invariance_multi_paquets": check_invariance_multi_paquets(work_root),
    }
    res["all_ok"] = all(v["ok"] for v in res.values())
    res["wall_s"] = time.time() - t0
    save_json(ROOT / "mesures" / "checks.json", res)
    import json
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
