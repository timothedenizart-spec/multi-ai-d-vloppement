"""Exécution par paquets (moteur paquets-calcul) des trois axes de la brique.

Usage : python run_packets.py --axe M|R|T --out DIR [--workdir DIR] [--n N]
        [--max-packet-units K] [--resume] [--fresh] [--commit-every P]
"""
import argparse
import csv
import json
import os
import shutil
import struct
import sys
import time

import numpy as np
import torch

import bootstrap
from brique_etapes import (DECL_MEM_BPU, DECL_R_BPU, DECL_TTT_BPU, GUARD_BYTES,
                           REC_MEM, REC_TTT, SEED, STEPS_R, VOCAB, W_REPLAY,
                           build_titans_model, build_ttt_model, ctx_tokens, eval_metrics,
                           init_mem_state, init_runtime, init_ttt_state, load_bufA,
                           load_bufB, load_data, make_bufA, make_bufB, make_opt_A,
                           make_opt_B, mem_hidden, mem_write_read, n_mem, n_ttt,
                           sha256_file, step_A, step_B, step_C, ttt_step)
from engine_paquets import DiskLimitExceeded, EngineConfig, PacketEngine  # noqa: F401
from pulse_essaim import ckpt
from pulse.model import build


def make_engine(workdir, max_packet_units=None, commit_every_packets=256):
    cfg = EngineConfig(measured_cap_bytes=GUARD_BYTES, safety_fraction=0.80,
                       max_packet_units=max_packet_units,
                       commit_every_packets=commit_every_packets)
    return PacketEngine(workdir, cfg)


def committed_units(eng):
    return int(eng.conn.execute("SELECT COALESCE(SUM(n_units),0) FROM parts").fetchone()[0])


def ordered_value_sum(engine, record_bytes, value_offset):
    """Somme flottante exacte : chaque valeur est ajoutée à l'accumulateur dans
    l'ordre exact des parties (aucun regroupement)."""
    pending = bytearray()
    count = 0

    def step(acc, chunk):
        nonlocal count
        pending.extend(chunk)
        full = (len(pending) // record_bytes) * record_bytes
        if full:
            block = bytes(pending[:full])
            del pending[:full]
            for off in range(0, full, record_bytes):
                acc = acc + struct.unpack_from("<d", block, off + value_offset)[0]
                count += 1
        return acc

    total = engine.ordered_reduce(0.0, step)
    return float(total), count, len(pending)


def grouped_value_sum(engine, record_bytes, value_offset):
    """Somme naïve groupée par paquet (pour montrer qu'elle diffère)."""
    fhs = {}
    total = 0.0
    rows = engine.conn.execute("SELECT path, offset, nbytes FROM parts ORDER BY id").fetchall()
    for path, offset, nbytes in rows:
        fh = fhs.get(path)
        if fh is None:
            fh = open(path, "rb")
            fhs[path] = fh
        fh.seek(int(offset))
        data = fh.read(int(nbytes))
        sub = 0.0
        for off in range(0, len(data), record_bytes):
            sub = sub + struct.unpack_from("<d", data, off + value_offset)[0]
        total = total + sub
    for fh in fhs.values():
        fh.close()
    return float(total)


def direct_value_sum(records_path, record_bytes, value_offset):
    buf = open(records_path, "rb").read()
    n = len(buf) // record_bytes
    acc = 0.0
    for k in range(n):
        acc = acc + struct.unpack_from("<d", buf, k * record_bytes + value_offset)[0]
    return float(acc)


def bits(x):
    return struct.pack("<d", float(x)).hex()


# --------------------------------------------------------------------------- #
# Fermetures de calcul par axe
# --------------------------------------------------------------------------- #
def make_M_compute(workdir, seed, vocab, committed, tr):
    model = build_titans_model(vocab, seed)
    cdir = os.path.join(workdir, "etat")
    os.makedirs(cdir, exist_ok=True)
    if committed > 0:
        st = ckpt.load_torch(os.path.join(cdir, f"state_{committed}.pt"))
        holder = {"stream": st["stream"], "processed": int(st["processed"])}
    else:
        holder = {"stream": init_mem_state(), "processed": 0}

    def compute(packet):
        units = list(packet)
        hs = [mem_hidden(model, ctx_tokens(tr, i)) for i in units]
        out = bytearray()
        for h in hs:
            holder["stream"], rec = mem_write_read(model, holder["stream"], h)
            out += rec
        holder["processed"] += len(units)
        ckpt.save_torch(os.path.join(cdir, f"state_{holder['processed']}.pt"),
                        {"stream": holder["stream"], "processed": holder["processed"]})
        return bytes(out)

    return compute, holder


def make_T_compute(workdir, seed, vocab, committed, va):
    model = build_ttt_model(vocab, seed)
    cdir = os.path.join(workdir, "etat")
    os.makedirs(cdir, exist_ok=True)
    if committed > 0:
        st = ckpt.load_torch(os.path.join(cdir, f"state_{committed}.pt"))
        holder = {"stream": st["stream"], "processed": int(st["processed"])}
    else:
        holder = {"stream": init_ttt_state(), "processed": 0}

    def compute(packet):
        units = list(packet)
        out = bytearray()
        for i in units:
            holder["stream"], rec, _loss = ttt_step(model, holder["stream"], va, i)
            out += rec
        holder["processed"] += len(units)
        ckpt.save_torch(os.path.join(cdir, f"state_{holder['processed']}.pt"),
                        {"stream": holder["stream"], "processed": holder["processed"]})
        return bytes(out)

    return compute, holder


class RRunner:
    """Rejeu A -> B -> C exécuté pas à pas (mêmes fonctions que l'exécution normale)."""

    def __init__(self, tr, seed=SEED, vocab=VOCAB, total=STEPS_R):
        init_runtime()
        from pulse.train import set_seed
        set_seed(seed)
        self.tr = tr
        self.seed = seed
        self.vocab = vocab
        self.total = total
        self.model = build("titans", vocab)
        self.phase = None
        self.step = 0
        self.opt = None
        self.gen = None
        self.processed = 0
        self.snapshots = {}
        self.bufA = make_bufA(tr, seed)
        self.bufB = make_bufB(seed)

    def _enter(self, ph):
        if self.phase != ph:
            self.phase = ph
            self.step = 0
            self.opt = make_opt_A(self.model) if ph == "A" else make_opt_B(self.model)
            rng_seed = self.seed if ph == "A" else (4242 if ph == "B" else 5151)
            self.gen = np.random.default_rng(rng_seed)

    def unit_phase(self, u):
        if u < self.total:
            return "A", u
        if u < 2 * self.total:
            return "B", u - self.total
        return "C", u - 2 * self.total

    def do_unit(self, u):
        ph, stp = self.unit_phase(u)
        self._enter(ph)
        if ph == "A":
            loss = step_A(self.model, self.opt, self.tr, self.gen, stp, self.total)
        elif ph == "B":
            loss = step_B(self.model, self.opt, self.bufA, self.gen, stp, self.total, W_REPLAY)
        else:
            loss = step_C(self.model, self.opt, self.bufA, self.bufB, self.gen, stp, self.total, W_REPLAY)
        self.step = stp + 1
        self.processed += 1
        if u == self.total - 1:
            self.snapshots["A"] = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
        if u == 2 * self.total - 1:
            self.snapshots["B"] = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
        return loss

    def to_ckpt(self):
        return {
            "model": self.model.state_dict(), "phase": self.phase, "step": self.step,
            "opt": self.opt.state_dict() if self.opt is not None else None,
            "rng": self.gen.bit_generator.state if self.gen is not None else None,
            "processed": self.processed, "snapshots": self.snapshots,
        }

    def load_ckpt(self, st):
        self.model.load_state_dict(st["model"])
        self.phase = st["phase"]
        self.step = int(st["step"])
        self.processed = int(st["processed"])
        self.snapshots = st.get("snapshots", {})
        if st.get("opt") is not None:
            self.opt = make_opt_A(self.model) if self.phase == "A" else make_opt_B(self.model)
            self.opt.load_state_dict(st["opt"])
        if st.get("rng") is not None:
            self.gen = np.random.default_rng()
            self.gen.bit_generator.state = st["rng"]


def make_R_compute(workdir, committed, tr):
    runner = RRunner(tr)
    cdir = os.path.join(workdir, "etat")
    os.makedirs(cdir, exist_ok=True)
    if committed > 0:
        runner.load_ckpt(ckpt.load_torch(os.path.join(cdir, f"state_{committed}.pt")))

    def compute(packet):
        out = bytearray()
        for u in list(packet):
            out += struct.pack("<d", runner.do_unit(u))
        ckpt.save_torch(os.path.join(cdir, f"state_{runner.processed}.pt"), runner.to_ckpt())
        return bytes(out)

    return compute, runner


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--axe", choices=["M", "R", "T"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workdir", default=None)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--max-packet-units", type=int, default=None)
    ap.add_argument("--commit-every", type=int, default=256)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--fresh", action="store_true")
    a = ap.parse_args()
    init_runtime()
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    workdir = a.workdir or os.path.join(out, "travail")
    if a.fresh and os.path.exists(workdir):
        shutil.rmtree(workdir)

    tr, va, te, nch, vocab = load_data()
    if a.axe == "M":
        N = n_mem() if a.n is None else a.n
    elif a.axe == "T":
        N = n_ttt() if a.n is None else a.n
    else:
        N = 3 * STEPS_R

    eng = make_engine(workdir, a.max_packet_units, a.commit_every)
    committed = committed_units(eng)
    if not a.resume and committed > 0:
        raise SystemExit("workdir contient déjà des parties ; utiliser --fresh ou --resume")
    if a.resume and committed > 0:
        units = range(0)
        start_committed = committed
    else:
        units = range(0, N)
        start_committed = 0

    if a.axe == "M":
        compute, holder = make_M_compute(workdir, SEED, VOCAB, start_committed, tr)
        bpu, disk_bpu, rec_bytes, value_off = DECL_MEM_BPU, REC_MEM, REC_MEM, REC_MEM - 8
    elif a.axe == "T":
        compute, holder = make_T_compute(workdir, SEED, VOCAB, start_committed, va)
        bpu, disk_bpu, rec_bytes, value_off = DECL_TTT_BPU, REC_TTT, REC_TTT, 0
    else:
        compute, holder = make_R_compute(workdir, start_committed, tr)
        bpu, disk_bpu, rec_bytes, value_off = DECL_R_BPU, 8, 8, 0

    name = f"paquets_{a.axe}" + (f"_pkt{a.max_packet_units}" if a.max_packet_units else "")
    res = eng.run(name, units, compute, bpu, destination=os.path.join(out, "records.bin"),
                  keep_parts=True, log_events=True, disk_bytes_per_unit=disk_bpu)

    # statistiques consolidées depuis la base (valables aussi après reprise)
    nb_pk, tot_u, max_u, min_u = eng.conn.execute(
        "SELECT COUNT(*), COALESCE(SUM(n_units),0), COALESCE(MAX(n_units),0), "
        "COALESCE(MIN(n_units),0) FROM parts").fetchone()
    disk_total = int(eng.conn.execute("SELECT COALESCE(SUM(nbytes),0) FROM parts").fetchone()[0])
    parts_rows = eng.conn.execute(
        "SELECT id, seq, n_units, path, offset, nbytes, sha256 FROM parts ORDER BY id").fetchall()
    with open(os.path.join(out, "parts.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["part_id", "seq", "n_units", "fichier", "offset", "nbytes", "sha256"])
        for row in parts_rows:
            w.writerow([row["id"], row["seq"], row["n_units"], os.path.basename(row["path"]),
                        row["offset"], row["nbytes"], row["sha256"]])
    if res.events:
        with open(os.path.join(out, "events.csv"), "w", encoding="utf-8", newline="") as f:
            keys = list(res.events[0].keys())
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for e in res.events:
                w.writerow(e)
    rd = res.to_dict()
    rd.pop("events", None)
    with open(os.path.join(out, "paquets.json"), "w", encoding="utf-8") as f:
        json.dump(rd, f, indent=1)

    ordered, o_count, leftover = ordered_value_sum(eng, rec_bytes, value_off)
    grouped = grouped_value_sum(eng, rec_bytes, value_off)
    direct = direct_value_sum(os.path.join(out, "records.bin"), rec_bytes, value_off)

    metrics = {
        "axe": a.axe, "mode": "paquets",
        "motif": ("paquet_force_" + str(a.max_packet_units)) if a.max_packet_units else "gouverneur",
        "n_demande": N, "units_total": int(tot_u), "packets": int(nb_pk),
        "max_packet_units": int(max_u), "min_packet_units": int(min_u),
        "avg_packet_units": (float(tot_u) / nb_pk) if nb_pk else 0.0,
        "max_packet_Mo": float(max_u), "declared_bpu_octets": bpu,
        "bytes_per_unit_effective": res.bytes_per_unit_effective,
        "rss_start_Mo": res.rss_start / 1e6,
        "rss_peak_sampled_Mo": res.rss_peak_sampled / 1e6,
        "vmhwm_Mo": res.vmhwm / 1e6,
        "wall_s": res.total_s, "compute_s": res.compute_s, "spool_s": res.spool_s,
        "disk_output_bytes": disk_total,
        "disk_guard_enabled": res.disk_guard_enabled,
        "disk_bytes_per_unit": res.disk_bytes_per_unit,
        "disk_checked_available_start": res.disk_checked_available_start,
        "oom_retries": res.oom_retries,
        "cpu_throttles": res.cpu_throttles, "mem_throttles": res.mem_throttles,
        "pending_final": res.pending_final,
        "guard_bytes": GUARD_BYTES,
        "budget_gouverneur_octets": int(0.80 * GUARD_BYTES),
        "guard_margin_Mo": (GUARD_BYTES - res.rss_peak_sampled) / 1e6,
        "records_sha256": sha256_file(os.path.join(out, "records.bin")),
        "sum_direct_bits": bits(direct),
        "sum_ordonne_bits": bits(ordered),
        "sum_groupe_bits": bits(grouped),
        "sum_ordonne_egal_direct": bits(ordered) == bits(direct),
        "sum_groupe_egal_direct": bits(grouped) == bits(direct),
        "sum_ordonne_count": o_count, "sum_ordonne_reste_octets": leftover,
    }

    if a.axe == "M":
        st = holder["stream"]
        np.save(os.path.join(out, "state_M.npy"),
                st["M"].detach().reshape(1, 32, 32).numpy().astype(np.float32))
        np.save(os.path.join(out, "state_S.npy"),
                st["S"].detach().reshape(1, 32, 32).numpy().astype(np.float32))
        metrics["n_ctx"] = int(tot_u)
        metrics["records_bytes"] = os.path.getsize(os.path.join(out, "records.bin"))
    elif a.axe == "T":
        torch.save(holder["stream"], os.path.join(out, "state_ttt.pt"))
        metrics["n_blocks"] = int(tot_u)
        metrics["records_bytes"] = os.path.getsize(os.path.join(out, "records.bin"))
        losses = []
        buf = open(os.path.join(out, "records.bin"), "rb").read()
        for k in range(len(buf) // REC_TTT):
            losses.append(struct.unpack_from("<d", buf, k * REC_TTT)[0])
        metrics["losses_count"] = len(losses)
        metrics["loss_first"] = losses[0]
        metrics["loss_last"] = losses[-1]
        metrics["loss_sum_bits"] = bits(direct)
    else:
        torch.save(holder.model.state_dict(), os.path.join(out, "model_state.pt"))
        buf = open(os.path.join(out, "records.bin"), "rb").read()
        losses = [struct.unpack_from("<d", buf, k * 8)[0] for k in range(len(buf) // 8)]
        with open(os.path.join(out, "losses.json"), "w", encoding="utf-8") as f:
            json.dump(losses, f)
        model = build("titans", VOCAB)
        model.load_state_dict(holder.model.state_dict())
        from pulse.model import count_params
        mC = eval_metrics(model, va, nch, "C")
        modelA = build("titans", VOCAB)
        modelA.load_state_dict(holder.snapshots["A"])
        mA = eval_metrics(modelA, va, nch, "A")
        modelB = build("titans", VOCAB)
        modelB.load_state_dict(holder.snapshots["B"])
        mB = eval_metrics(modelB, va, nch, "B")
        metrics.update({
            "steps": STEPS_R, "seed": SEED, "params": count_params(model),
            "a0": mA["bpc_A"], "a1": mB["bpc_A"], "a2": mC["bpc_A"],
            "b1": mB["b1"], "bit1": mB["bit1"], "b2": mC["b2"], "bit2": mC["bit2"],
            "c": mC["c"], "bitc": mC["bitc"], "losses_count": len(losses),
        })

    with open(os.path.join(out, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=1)
    eng.close()
    print(json.dumps(metrics, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
