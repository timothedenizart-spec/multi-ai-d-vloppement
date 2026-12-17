"""Mesure sur le VRAI entraînement du socle P.U.L.S.E. (palier 10.1).

Réutilise en lecture seule les poids ``base_s0.pt`` et le corpus tokenisé
``e10_tok.pt`` du dossier de travail du chat 10.1. Aucune formule, aucun poids
n'est modifié : on rejoue de vrais pas d'entraînement (pas 2801..2804, lot 8,
seq 128, lr 3e-3, AdamW) avec le même code ``one_step`` que
``palier101.train_socle``.

Mesures :
  - mode ``direct`` : pas d'entraînement directs, décomposition par phase
    (chargement du lot, avant, perte, arrière, clip, AdamW), journalisation,
    checkpoint ``_atomic_save``, garde mémoire personnelle, pic RSS, disque ;
  - mode ``packet`` : mêmes pas passés par le moteur de paquets (référence
    ``PacketEngine`` ou accélérateur), tailles de paquet 1 et 2 pas, vérification
    bit à bit des poids finaux et des instantanés de poids.

Chaque mode tourne dans un processus neuf à 1 thread.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import statistics
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from accel import AcceleratedPacketEngine, AccelConfig, resources_nt  # noqa: E402
from accel.baseline_loader import load_baseline_engine  # noqa: E402
from accel.ckpt_async import AsyncCheckpointWriter  # noqa: E402
import torch  # noqa: E402

STEPS = [2801, 2802, 2803, 2804]


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class SimpleGuard:
    """Même rôle que MemoryGuard de palier101.py (surveillance RSS, 50 ms)."""

    def __init__(self, limit_gib: float = 5.80, interval: float = 0.05) -> None:
        self.limit = limit_gib * (1024 ** 3)
        self.interval = interval
        self.peak = 0
        self.samples = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.samples += 1
            rss = resources_nt.current_rss_bytes()
            if rss > self.peak:
                self.peak = rss
            if rss > self.limit:
                os._exit(42)
            self._stop.wait(self.interval)

    def start(self) -> "SimpleGuard":
        self._thread.start()
        return self

    def stop(self) -> int:
        self._stop.set()
        self._thread.join(timeout=1.0)
        rss = resources_nt.current_rss_bytes()
        if rss > self.peak:
            self.peak = rss
        return self.peak


def atomic_save_baseline(obj, path: str) -> dict:
    """Copie de ``palier101._atomic_save`` (torch.save tmp + os.replace)."""
    w0 = time.perf_counter()
    c0 = time.process_time()
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)
    return {
        "wall_s": time.perf_counter() - w0,
        "cpu_s": time.process_time() - c0,
        "bytes": os.path.getsize(path),
    }


def checkpoint_payload(model, opt, step: int) -> dict:
    return {"model": model.state_dict(), "opt": opt.state_dict(), "step": step}


def run_direct() -> dict:
    import accel.socle_common as sc

    torch.set_num_threads(1)
    tok, data = sc.load_inputs()
    model, _payload = sc.load_saved_base(0)
    opt = sc.make_optimizer(model)
    tmp = tempfile.mkdtemp(prefix="socle_direct_")
    try:
        log_path = os.path.join(tmp, "socle_s0.jsonl")
        guard = SimpleGuard().start()
        per_step = []
        losses_hex = []
        snaps = []
        log_bytes = 0
        checkpoint_stats = None
        t_total_wall = time.perf_counter()
        t_total_cpu = time.process_time()
        with open(log_path, "a", encoding="utf-8") as fh:
            for idx, st in enumerate(STEPS):
                w_step = time.perf_counter()
                c_step = time.process_time()
                loss, gnorm, tm = sc.one_step(model, opt, data, st, seed=0)
                # journalisation identique à train_socle (flush par ligne)
                tl_w = time.perf_counter()
                tl_c = time.process_time()
                row = {
                    "part": "socle", "seed": 0, "step": st,
                    "train_loss": float(loss), "grad_norm": float(gnorm),
                    "elapsed_s": time.perf_counter() - t_total_wall, "rss_gib": guard.peak / (1024 ** 3),
                }
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                log_t = {"wall_s": time.perf_counter() - tl_w, "cpu_s": time.process_time() - tl_c}
                log_bytes += os.path.getsize(log_path)
                # checkpoint forcé au pas 2 pour mesurer _atomic_save réel
                ckpt_t = None
                if idx == 1:
                    ckpt_t = atomic_save_baseline(checkpoint_payload(model, opt, st),
                                                  os.path.join(tmp, f"resume_socle_s0.pt"))
                    checkpoint_stats = ckpt_t
                snap = sc.canonical_state_bytes(model)
                snaps.append(snap)
                losses_hex.append(float(loss).hex())
                per_step.append({
                    "step": st,
                    "wall_s": time.perf_counter() - w_step,
                    "cpu_s": time.process_time() - c_step,
                    "data_s": tm["data_s"], "forward_s": tm["forward_s"],
                    "loss_s": tm["loss_s"], "backward_s": tm["backward_s"],
                    "clip_s": tm["clip_s"], "opt_s": tm["opt_s"],
                    "log_wall_s": log_t["wall_s"], "log_cpu_s": log_t["cpu_s"],
                    "checkpoint_wall_s": ckpt_t["wall_s"] if ckpt_t else 0.0,
                    "checkpoint_cpu_s": ckpt_t["cpu_s"] if ckpt_t else 0.0,
                })
        total_wall = time.perf_counter() - t_total_wall
        total_cpu = time.process_time() - t_total_cpu
        peak_guard = guard.stop()
        peak_wset = resources_nt.peak_rss_bytes()
        state_sha, state_bytes = sc.canonical_state_hash(model)
        merged = b"".join(snaps)
        disk_dir = resources_nt.directory_size(tmp)
        # vérification: le checkpoint rechargé donne les mêmes tenseurs
        ckpt_obj = torch.load(os.path.join(tmp, "resume_socle_s0.pt"), map_location="cpu", weights_only=False)
        ckpt_sha = hashlib.sha256()
        for k, t in ckpt_obj["model"].items():
            ckpt_sha.update(k.encode())
            ckpt_sha.update(t.detach().cpu().contiguous().numpy().tobytes())
        # pas de comparaison avec état final (checkpoint au pas 2) ; on hache le checkpoint
        return {
            "mode": "direct",
            "steps": STEPS,
            "loss_hex": losses_hex,
            "state_sha256": state_sha,
            "state_bytes": state_bytes,
            "snapshots_sha256": sha_bytes(merged),
            "snapshots_bytes": len(merged),
            "per_step": per_step,
            "total_wall_s": total_wall,
            "total_proc_cpu_s": total_cpu,
            "peak_rss_bytes_guard": peak_guard,
            "peak_rss_bytes_wset": peak_wset,
            "guard_samples": guard.samples,
            "disk_log_bytes": log_bytes,
            "disk_checkpoint_bytes": checkpoint_stats["bytes"] if checkpoint_stats else 0,
            "disk_dir_bytes": disk_dir,
            "checkpoint": checkpoint_stats,
            "checkpoint_model_hash": ckpt_sha.hexdigest(),
        }
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def checkpoint_async_probe(model, opt, step: int, tmp: str) -> dict:
    """Compare sauvegarde atomique classique et écriture asynchrone."""
    payload = checkpoint_payload(model, opt, step)
    base = atomic_save_baseline(payload, os.path.join(tmp, "ckpt_base.pt"))
    # sérialisation sur le thread principal, écriture disque en arrière-plan
    w0 = time.perf_counter()
    c0 = time.process_time()
    buf = io.BytesIO()
    torch.save(payload, buf)
    data = buf.getvalue()
    ser = {"wall_s": time.perf_counter() - w0, "cpu_s": time.process_time() - c0}
    writer = AsyncCheckpointWriter()
    tw = time.perf_counter()
    tc = time.process_time()
    path = os.path.join(tmp, "ckpt_async.pt")
    ticket = writer.submit(data, path)
    writer.wait(ticket)
    main_wait = {"wall_s": time.perf_counter() - tw, "cpu_s": time.process_time() - tc}
    writer.close()
    loaded_a = torch.load(os.path.join(tmp, "ckpt_base.pt"), map_location="cpu", weights_only=False)
    loaded_b = torch.load(path, map_location="cpu", weights_only=False)
    same = all(
        torch.equal(loaded_a["model"][k], loaded_b["model"][k])
        and torch.equal(loaded_a["opt"]["state"][i]["exp_avg"], loaded_b["opt"]["state"][i]["exp_avg"])
        for i, k in enumerate(loaded_a["model"])
        if i in loaded_a["opt"]["state"]
    ) and all(torch.equal(loaded_a["model"][k], loaded_b["model"][k]) for k in loaded_a["model"])
    return {
        "baseline_atomic_save": base,
        "async_serialize_main_thread": ser,
        "async_submit_and_wait": main_wait,
        "async_total_wall": ser["wall_s"] + main_wait["wall_s"],
        "async_file_bytes": os.path.getsize(path),
        "loaded_tensors_identical": bool(same),
    }


def run_packet(engine_tag: str, psize: int) -> dict:
    import accel.socle_common as sc

    torch.set_num_threads(1)
    tok, data = sc.load_inputs()
    model0, _payload = sc.load_saved_base(0)
    base_state = {k: v.detach().clone() for k, v in model0.state_dict().items()}
    del model0
    model = sc.build_model(0)
    model.load_state_dict(base_state, strict=True)
    opt = sc.make_optimizer(model)
    tmp = tempfile.mkdtemp(prefix=f"socle_{engine_tag}_ps{psize}_")
    try:
        losses_hex: list[str] = []
        step_times: list[dict] = []
        workdir = os.path.join(tmp, "work")

        def compute(units):
            parts = []
            for u in list(units):
                w0 = time.perf_counter()
                c0 = time.process_time()
                loss, gnorm, tm = sc.one_step(model, opt, data, int(u), seed=0)
                step_wall = time.perf_counter() - w0
                step_cpu = time.process_time() - c0
                sw0 = time.perf_counter()
                sc0 = time.process_time()
                snap = sc.canonical_state_bytes(model)
                snap_wall = time.perf_counter() - sw0
                snap_cpu = time.process_time() - sc0
                step_times.append({
                    "step": int(u), "wall_s": step_wall, "cpu_s": step_cpu,
                    "snapshot_wall_s": snap_wall, "snapshot_cpu_s": snap_cpu, **tm,
                })
                losses_hex.append(float(loss).hex())
                parts.append(snap)
            return b"".join(parts)

        dest = os.path.join(tmp, "snapshots.bin")
        if engine_tag == "baseline":
            bl = load_baseline_engine()
            cfg = bl.EngineConfig(max_packet_units=psize)
            eng = bl.PacketEngine(workdir, cfg)
        else:
            cfg = AccelConfig(max_packet_units=psize)
            eng = AcceleratedPacketEngine(workdir, cfg)
        w0 = time.perf_counter()
        c0 = time.process_time()
        state_bytes_decl = 605538 * 4 + 60000
        res = eng.run("socle", range(STEPS[0], STEPS[-1] + 1), compute, state_bytes_decl,
                      destination=dest, keep_parts=True, log_events=False)
        total_wall = time.perf_counter() - w0
        total_cpu = time.process_time() - c0
        part_count = eng.part_count()
        part_files = eng.part_file_count()
        disk_workdir = resources_nt.directory_size(workdir)
        peak_wset = resources_nt.peak_rss_bytes()
        eng.close()
        state_sha, state_nbytes = sc.canonical_state_hash(model)
        merged_sha = sha_file(dest)
        checkpoint_probe = checkpoint_async_probe(model, opt, STEPS[-1], tmp) if psize == 2 and engine_tag == "accel" else None
        return {
            "mode": "packet",
            "engine": engine_tag,
            "packet_size": psize,
            "steps": STEPS,
            "loss_hex": losses_hex,
            "state_sha256": state_sha,
            "state_bytes": state_nbytes,
            "snapshots_sha256": merged_sha,
            "snapshots_bytes": os.path.getsize(dest),
            "step_compute": step_times,
            "total_wall_s": total_wall,
            "total_proc_cpu_s": total_cpu,
            "engine_compute_s": float(res.compute_s),
            "engine_spool_s": float(res.spool_s),
            "management_wall_s": max(0.0, total_wall - sum(s["wall_s"] + s.get("snapshot_wall_s", 0.0) for s in step_times)),
            "management_cpu_s": max(0.0, total_cpu - sum(s["cpu_s"] + s.get("snapshot_cpu_s", 0.0) for s in step_times)),
            "snapshot_wall_per_step_s": statistics.mean(s.get("snapshot_wall_s", 0.0) for s in step_times),
            "snapshot_cpu_per_step_s": statistics.mean(s.get("snapshot_cpu_s", 0.0) for s in step_times),
            "packets": int(res.packets),
            "part_count": part_count,
            "part_files": part_files,
            "disk_output_bytes": int(res.disk_output_bytes),
            "disk_workdir_bytes": disk_workdir,
            "disk_queue_bytes": int(res.queue_db_bytes),
            "peak_rss_bytes_wset": peak_wset,
            "result_rss_peak_sampled": int(res.rss_peak_sampled),
            "result_vmhwm": int(res.vmhwm),
            "checkpoint_probe": checkpoint_probe,
        }
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["direct", "packet"], required=True)
    ap.add_argument("--engine", choices=["baseline", "accel"], default="accel")
    ap.add_argument("--packet-size", type=int, default=1)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    resources_nt.lower_priority()
    if args.mode == "direct":
        row = run_direct()
    else:
        row = run_packet(args.engine, args.packet_size)
    if args.out:
        Path(args.out).write_text(json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        print(json.dumps(row, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
