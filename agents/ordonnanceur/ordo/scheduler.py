"""Ordonnanceur additif pulse-essaim : découpe, mesure, régulation, débordement disque.

Ne change aucun calcul : les tâches exécutent reseau.compute_task() sur des blocs de
neurones produits par reseau.make_block(). Le résultat final est reconstruit dans l'ordre
fixe des neurones par reseau.finalize_from_result_files().

Usage :
  python3 -m ordo.scheduler --layers 350 --workdir runs/scale_1x --fresh
  python3 -m ordo.scheduler --layers 350 --workdir runs/scale_1x --resume
"""
import argparse
import json
import multiprocessing
import os
import shutil
import sys
import time

from . import reseau
from .monitor import ResourceMonitor
from .queue import TaskQueue
from .regulator import Regulator
from .worker import worker_main


def _payload_path(workdir, tid):
    return os.path.join(workdir, "payloads", f"task_{tid:08d}.bin")


def _result_path(workdir, tid):
    return os.path.join(workdir, "results", f"task_{tid:08d}.bin")


class WorkerHandle:
    def __init__(self, pid, proc, conn):
        self.pid = pid
        self.proc = proc
        self.conn = conn
        self.busy = False
        self.jobs = []
        self.batch_id = None
        self.started = 0.0
        self.peak_rss = 0
        self.peak_hwm = 0
        self.retire = False


class Scheduler:
    def __init__(self, args):
        self.args = args
        self.workdir = os.path.abspath(args.workdir)
        self.blocks_per_layer = (args.width + args.block - 1) // args.block
        self.layers = args.layers
        self.total = self.layers * self.blocks_per_layer
        self.master = reseau.derive_master_seed(args.key)
        self.db_path = os.path.join(self.workdir, "queue.db")
        self.payload_dir = os.path.join(self.workdir, "payloads")
        self.result_dir = os.path.join(self.workdir, "results")
        self.metrics_path = os.path.join(self.workdir, "metrics.jsonl")
        self.batches_path = os.path.join(self.workdir, "batches.jsonl")
        self.layers_path = os.path.join(self.workdir, "layers.jsonl")
        self.adapt_path = os.path.join(self.workdir, "adaptations.jsonl")
        self.errors_path = os.path.join(self.workdir, "errors.log")

        self.queue = None
        self.monitor = None
        self.reg = None
        self.workers = []
        self.batches = {}
        self.batch_seq = 0
        self.peak_tree = 0
        self.peak_main_hwm = 0
        self.peak_worker_hwm = 0
        self.retired_hwm_sum = 0
        self.spill_written = 0
        self.spill_read = 0
        self.max_waiting_tasks = 0
        self.max_waiting_bytes = 0
        self.max_running = 0
        self.paused_seconds = 0.0
        self.throttled_seconds = 0.0
        self.paused_events = 0
        self._was_paused = False
        self._was_throttled = False
        self._prev_iter_mono = None
        self._tw_time = 0.0
        self._tw_conc = 0.0
        self._tw_batch = 0.0
        self._tw_active = 0.0
        self.layer_remaining = {}
        self.layer_first_dispatch = {}
        self.layer_peak_rss = {}
        self.adaptations_count = 0
        self._last_meta_save = 0.0
        self._last_log_mono = 0.0
        self._last_state_key = None
        self._loop_count = 0
        self.prev_active_seconds = 0.0
        self.prev_spill_written = 0
        self.prev_spill_read = 0
        self.resume_info = None

    # ------------------------------------------------------------------
    def setup(self):
        a = self.args
        if a.fresh and os.path.isdir(self.workdir):
            shutil.rmtree(self.workdir)
        os.makedirs(self.workdir, exist_ok=True)
        os.makedirs(self.payload_dir, exist_ok=True)
        os.makedirs(self.result_dir, exist_ok=True)

        self.queue = TaskQueue(self.db_path)
        q = self.queue
        cfg = {
            "layers": a.layers,
            "width": a.width,
            "dim": a.dim,
            "key": a.key,
            "block": a.block,
            "ceiling_gib": a.ceiling_gib,
            "safety": a.safety,
        }
        existing = q.total_tasks()
        if existing == 0:
            n = q.create_tasks(a.layers, a.width, a.block)
            q.set_meta("config", json.dumps(cfg, sort_keys=True))
            q.set_meta("created", str(time.time()))
            q.set_meta("active_seconds", "0")
            q.set_meta("spill_written", "0")
            q.set_meta("spill_read", "0")
            self.resume_info = {"resumed": False, "created_tasks": n}
            mode = "w"
        else:
            saved = json.loads(q.get_meta("config", "{}"))
            for k in ("layers", "width", "dim", "key", "block"):
                if saved.get(k) != cfg[k]:
                    raise SystemExit(f"config mismatch on resume: {k} {saved.get(k)} != {cfg[k]}")
            self.prev_active_seconds = float(q.get_meta("active_seconds", "0"))
            self.prev_spill_written = int(float(q.get_meta("spill_written", "0")))
            self.prev_spill_read = int(float(q.get_meta("spill_read", "0")))
            rec = q.recover()
            # supprime les payloads résiduels des tâches déjà finies
            for tid, state, ppath, _rp in q.all_tasks_rows():
                if state == "done" and ppath and os.path.exists(ppath):
                    try:
                        os.remove(ppath)
                    except OSError:
                        pass
            self.resume_info = {"resumed": True, **rec}
            mode = "a"
        self.mode = mode
        self.total = q.total_tasks()
        self.layer_remaining = {layer: 0 for layer in range(a.layers)}
        pending = q.pending_by_layer()
        for layer, n in pending.items():
            if 0 <= layer < a.layers:
                self.layer_remaining[layer] = n

        ceiling_bytes = int(a.ceiling_gib * 2**30)
        self.reg = Regulator(
            ceiling_bytes=ceiling_bytes,
            safety_fraction=a.safety,
            max_workers=a.max_workers,
            max_batch_tasks=a.max_batch_tasks,
            min_batch_tasks=a.min_batch_tasks,
            system_reserve_bytes=int(a.system_reserve_gib * 2**30),
            system_pause_bytes=int(a.system_pause_gib * 2**30),
            cpu_high_pct=a.cpu_high,
            cpu_low_pct=a.cpu_low,
        )
        self.monitor = ResourceMonitor(self.workdir)
        self._metrics_f = open(self.metrics_path, mode, buffering=1)
        self._batches_f = open(self.batches_path, mode, buffering=1)
        self._layers_f = open(self.layers_path, mode, buffering=1)
        self._adapt_f = open(self.adapt_path, mode, buffering=1)
        self._errors_f = open(self.errors_path, mode, buffering=1)
        bfile = os.path.join(self.workdir, "batch_counter.txt")
        if os.path.exists(bfile) and mode == "a":
            try:
                self.batch_seq = int(open(bfile).read().strip() or "0")
            except Exception:
                self.batch_seq = 0

    def _save_batch_seq(self):
        try:
            with open(os.path.join(self.workdir, "batch_counter.txt"), "w") as f:
                f.write(str(self.batch_seq))
        except OSError:
            pass

    # ------------------------------------------------------------------
    def spawn_worker(self, ctx):
        parent_conn, child_conn = ctx.Pipe()
        p = ctx.Process(
            target=worker_main,
            args=(child_conn, self.args.dim, self.args.key),
            daemon=False,
        )
        p.start()
        child_conn.close()
        if not parent_conn.poll(30.0):
            p.kill()
            parent_conn.close()
            raise RuntimeError("worker did not start in time")
        msg = parent_conn.recv()
        w = WorkerHandle(msg[1], p, parent_conn)
        return w

    def shutdown_worker(self, w, graceful=True):
        try:
            if graceful and w.conn:
                w.conn.send(None)
        except Exception:
            pass
        try:
            if graceful:
                w.proc.join(3.0)
        except Exception:
            pass
        if w.proc.is_alive():
            try:
                w.proc.terminate()
                w.proc.join(2.0)
            except Exception:
                pass
        if w.proc.is_alive():
            try:
                w.proc.kill()
            except Exception:
                pass
        try:
            w.conn.close()
        except Exception:
            pass
        self.retired_hwm_sum += w.peak_hwm
        if w.peak_hwm > self.peak_worker_hwm:
            self.peak_worker_hwm = w.peak_hwm

    # ------------------------------------------------------------------
    def _log_errors(self, text):
        try:
            self._errors_f.write(f"[{time.time():.3f}] {text}\n")
        except Exception:
            pass

    def _handle_worker_message(self, w, msg, sample, now_mono):
        kind = msg[0]
        if kind == "done":
            _, batch_id, elapsed, rss, hwm = msg
            info = self.batches.pop(batch_id, None)
            if info is None:
                return
            jobs = w.jobs
            done_rows = []
            layer_done_map = {}
            for j in jobs:
                rp = _result_path(self.workdir, j["id"])
                try:
                    rb = os.path.getsize(rp)
                except OSError:
                    rb = 0
                done_rows.append((j["id"], rp, rb))
            ts = time.time()
            self.queue.mark_done_batch(done_rows, ts)
            # suppression des payloads lus (résistants jusqu'à la fin de l'étape)
            for j in jobs:
                try:
                    os.remove(j["payload_path"])
                except OSError:
                    pass
                layer_done_map[j["layer"]] = layer_done_map.get(j["layer"], 0) + 1
            w.peak_rss = max(w.peak_rss, rss)
            w.peak_hwm = max(w.peak_hwm, hwm)
            w.busy = False
            w.jobs = []
            w.batch_id = None

            tree_peak_so_far = max(self.peak_tree, sample["tree_rss"])
            # journal d'étape : pic RSS à chaque lot exécuté
            rec = {
                "t": ts,
                "mono_elapsed": round(now_mono - self._run_t0, 3),
                "batch_id": batch_id,
                "tasks": len(jobs),
                "neurons": sum(j["count"] for j in jobs),
                "layer_min": info["layer_min"],
                "layer_max": info["layer_max"],
                "worker_pid": w.pid,
                "worker_elapsed_s": round(elapsed, 4),
                "worker_rss": rss,
                "worker_hwm": hwm,
                "tree_rss": sample["tree_rss"],
                "tree_peak_so_far": tree_peak_so_far,
                "main_rss": sample["main_rss"],
                "mem_available": sample["mem_available"],
                "cpu_busy_pct": round(sample["cpu_busy_pct"], 1),
                "reg_concurrency": info["concurrency"],
                "reg_batch_tasks": info["batch_tasks"],
                "pressure": info["pressure"],
                "done_total": self.queue.counts["done"],
                "waiting_tasks": self.queue.counts["waiting"],
                "waiting_bytes": self.queue.waiting_bytes,
                "spill_written": self.spill_written,
                "spill_read": self.spill_read,
            }
            self._batches_f.write(json.dumps(rec) + "\n")

            # pic RSS par couche et journal de fin d'étape (couche)
            for layer, k in layer_done_map.items():
                self.layer_peak_rss[layer] = max(
                    self.layer_peak_rss.get(layer, 0), sample["tree_rss"]
                )
                self.layer_remaining[layer] -= k
                if self.layer_remaining[layer] <= 0:
                    self._layers_f.write(
                        json.dumps(
                            {
                                "t": ts,
                                "mono_elapsed": round(now_mono - self._run_t0, 3),
                                "layer": layer,
                                "tree_rss_at_finish": sample["tree_rss"],
                                "layer_peak_tree_rss": self.layer_peak_rss.get(layer, 0),
                                "tree_peak_so_far": tree_peak_so_far,
                                "mem_available": sample["mem_available"],
                            }
                        )
                        + "\n"
                    )
        elif kind == "error":
            _, batch_id, tb, rss, hwm = msg
            info = self.batches.pop(batch_id, None)
            jobs = w.jobs
            ids = [j["id"] for j in jobs]
            self.queue.requeue_ids(ids)
            self._log_errors(f"worker {w.pid} batch {batch_id} error:\n{tb}")
            w.busy = False
            w.jobs = []
            w.batch_id = None
            w.peak_rss = max(w.peak_rss, rss)
            w.peak_hwm = max(w.peak_hwm, hwm)

    def _collect(self, sample, now_mono):
        for w in list(self.workers):
            try:
                while w.conn.poll():
                    msg = w.conn.recv()
                    self._handle_worker_message(w, msg, sample, now_mono)
            except (EOFError, OSError):
                pass
            if not w.proc.is_alive():
                if w.busy:
                    # worker mort en cours de lot : remettre les tâches en attente
                    jobs = w.jobs
                    ids = [j["id"] for j in jobs]
                    self.queue.requeue_ids(ids)
                    self._log_errors(f"worker {w.pid} died busy on batch {w.batch_id} (exit={w.proc.exitcode})")
                    self.batches.pop(w.batch_id, None)
                    w.busy = False
                    w.jobs = []
                    w.batch_id = None
                self._log_errors(f"worker {w.pid} exited code={w.proc.exitcode}")
                self.shutdown_worker(w, graceful=False)
                self.workers.remove(w)

    def _retire_surplus(self, desired_c):
        while True:
            busy = sum(1 for w in self.workers if w.busy)
            target = max(desired_c, busy)
            if len(self.workers) <= target:
                return
            cand = next((w for w in self.workers if not w.busy and not w.retire), None)
            if cand is None:
                return
            self._log_adapt_retire(cand)
            self.workers.remove(cand)
            self.shutdown_worker(cand, graceful=True)

    def _log_adapt_retire(self, w):
        self._adapt_f.write(
            json.dumps({"t": time.time(), "event": "retire_worker", "pid": w.pid, "hwm": w.peak_hwm}) + "\n"
        )

    def _dispatch(self, ctx, sample, snap):
        if snap["paused"]:
            return 0
        dispatched = 0
        while self.queue.counts["waiting"] > 0:
            busy = sum(1 for w in self.workers if w.busy)
            if busy >= snap["concurrency"]:
                break
            w = next((w for w in self.workers if not w.busy), None)
            if w is None:
                if len(self.workers) >= snap["concurrency"]:
                    break
                if not self.reg.can_add_worker(sample, len(self.workers) + 1, snap["batch_tasks"]):
                    break
                try:
                    w = self.spawn_worker(ctx)
                except Exception as e:
                    self._log_errors(f"spawn failed: {e!r}")
                    break
                self.workers.append(w)
                if w.pid == 0:
                    self._log_errors("worker pid 0")
            k = min(snap["batch_tasks"], self.queue.counts["waiting"])
            if k <= 0:
                break
            jobs = self.queue.pop_waiting(k, w.pid, time.time())
            if not jobs:
                break
            self.batch_seq += 1
            batch_id = self.batch_seq
            w.busy = True
            w.jobs = jobs
            w.batch_id = batch_id
            w.started = time.monotonic()
            layers = [j["layer"] for j in jobs]
            self.batches[batch_id] = {
                "t": time.time(),
                "mono": w.started,
                "tasks": len(jobs),
                "layer_min": min(layers),
                "layer_max": max(layers),
                "worker_pid": w.pid,
                "concurrency": snap["concurrency"],
                "batch_tasks": snap["batch_tasks"],
                "pressure": snap["pressure"],
            }
            for j in jobs:
                pb = j["payload_bytes"]
                self.spill_read += pb
                layer = j["layer"]
                if layer not in self.layer_first_dispatch:
                    self.layer_first_dispatch[layer] = time.time()
            payloads = [
                {
                    "id": j["id"],
                    "layer": j["layer"],
                    "block": j["block"],
                    "count": j["count"],
                    "payload": j["payload_path"],
                    "result": _result_path(self.workdir, j["id"]),
                }
                for j in jobs
            ]
            w.conn.send(("run", batch_id, payloads))
            dispatched += 1
        return dispatched

    def _produce(self, sample, snap):
        a = self.args
        q = self.queue
        if q.counts["ready"] <= 0:
            return 0
        if sample["disk_free"] < a.disk_reserve_bytes:
            return 0
        space_tasks = a.spill_cap_tasks - q.counts["waiting"]
        space_bytes = a.spill_cap_bytes - q.waiting_bytes
        if space_tasks <= 0 or space_bytes <= 0:
            return 0
        rows = q.next_ready(min(space_tasks, 32))
        items = []
        t0 = time.monotonic()
        for tid, layer, block_idx, count in rows:
            nbytes = (count * a.dim * 4) + (count * 4)
            if nbytes > space_bytes:
                break
            W, bias = reseau.make_block(self.master, layer, block_idx, count, a.dim)
            ppath = _payload_path(self.workdir, tid)
            with open(ppath, "wb") as f:
                W.tofile(f)
                bias.tofile(f)
            items.append((tid, ppath, nbytes, time.time()))
            space_bytes -= nbytes
            self.spill_written += nbytes
            if time.monotonic() - t0 > a.produce_burst_s:
                break
        q.mark_waiting_batch(items)
        return len(items)

    def _log_metric(self, sample, snap, now_mono):
        q = self.queue
        rec = {
            "t": time.time(),
            "elapsed": round(now_mono - self._run_t0, 3),
            "ready": q.counts["ready"],
            "waiting": q.counts["waiting"],
            "running": q.counts["running"],
            "done": q.counts["done"],
            "waiting_bytes": q.waiting_bytes,
            "tree_rss": sample["tree_rss"],
            "tree_peak": self.peak_tree,
            "main_rss": sample["main_rss"],
            "workers_rss": sample["workers_rss"],
            "mem_available": sample["mem_available"],
            "cpu_busy_pct": round(sample["cpu_busy_pct"], 1),
            "concurrency": snap["concurrency"],
            "batch_tasks": snap["batch_tasks"],
            "paused": snap["paused"],
            "throttle_ms": snap["throttle_ms"],
            "pressure": snap["pressure"],
            "reason": snap["reason"],
            "spill_written": self.spill_written,
            "spill_read": self.spill_read,
            "disk_free": sample["disk_free"],
            "n_workers": len(self.workers),
        }
        self._metrics_f.write(json.dumps(rec) + "\n")

    # ------------------------------------------------------------------
    def run(self):
        a = self.args
        self.setup()
        ctx = multiprocessing.get_context("spawn")
        self._run_t0 = time.monotonic()
        self._prev_iter_mono = self._run_t0
        last_meta_save = self._run_t0
        # pré-remplissage : les tâches qui ne peuvent pas encore s'exécuter sont écrites
        # sur le disque (état waiting) jusqu'au plafond de débordement.
        init_sample = self.monitor.sample([])
        while (
            self.queue.counts["waiting"] < a.spill_cap_tasks
            and self.queue.waiting_bytes < a.spill_cap_bytes
            and self.queue.counts["ready"] > 0
        ):
            if self._produce(init_sample, None) == 0:
                break
        # adaptation events are drained each loop into adaptations.jsonl
        ev_idx = 0

        try:
            while self.queue.counts["done"] < self.total:
                loop_t0 = time.monotonic()
                now_mono = loop_t0
                dt = now_mono - self._prev_iter_mono if self._prev_iter_mono else 0.0
                if self._was_paused:
                    self.paused_seconds += dt
                if self._was_throttled:
                    self.throttled_seconds += dt
                self._prev_iter_mono = now_mono

                worker_pids = [w.pid for w in self.workers if w.proc.is_alive()]
                sample = self.monitor.sample(worker_pids)
                if sample["tree_rss"] > self.peak_tree:
                    self.peak_tree = sample["tree_rss"]
                if sample["main_hwm"] > self.peak_main_hwm:
                    self.peak_main_hwm = sample["main_hwm"]

                self._collect(sample, now_mono)

                snap = self.reg.update(sample, now_mono)
                while ev_idx < len(self.reg.events):
                    ev = dict(self.reg.events[ev_idx])
                    ev["elapsed"] = round(now_mono - self._run_t0, 3)
                    self._adapt_f.write(json.dumps(ev) + "\n")
                    ev_idx += 1
                    self.adaptations_count += 1
                if snap["paused"] and not self._was_paused:
                    self.paused_events += 1
                self._was_paused = snap["paused"]
                self._was_throttled = snap["throttle_ms"] > 0

                self._retire_surplus(snap["concurrency"])

                self._produce(sample, snap)
                n_disp = self._dispatch(ctx, sample, snap)

                q = self.queue
                if q.counts["waiting"] > self.max_waiting_tasks:
                    self.max_waiting_tasks = q.counts["waiting"]
                if q.waiting_bytes > self.max_waiting_bytes:
                    self.max_waiting_bytes = q.waiting_bytes
                if q.counts["running"] > self.max_running:
                    self.max_running = q.counts["running"]

                self._tw_time += dt
                self._tw_conc += dt * snap["concurrency"]
                self._tw_batch += dt * snap["batch_tasks"]
                busy_now = sum(1 for w in self.workers if w.busy)
                self._tw_active += dt * busy_now

                state_key = (
                    snap["concurrency"],
                    snap["batch_tasks"],
                    snap["paused"],
                    snap["pressure"],
                    q.counts["done"],
                )
                now2 = time.monotonic()
                self._loop_count += 1
                if (
                    now2 - self._last_log_mono >= a.log_interval_s
                    or snap["paused"] != getattr(self, "_prev_logged_paused", None)
                    or (snap["concurrency"], snap["batch_tasks"]) != getattr(self, "_prev_logged_cb", None)
                ):
                    self._log_metric(sample, snap, now2)
                    self._last_log_mono = now2
                    self._prev_logged_paused = snap["paused"]
                    self._prev_logged_cb = (snap["concurrency"], snap["batch_tasks"])

                if now2 - last_meta_save >= 0.25:
                    active = self.prev_active_seconds + (now2 - self._run_t0)
                    self.queue.set_meta("active_seconds", f"{active:.3f}")
                    self.queue.set_meta("spill_written", str(self.prev_spill_written + self.spill_written))
                    self.queue.set_meta("spill_read", str(self.prev_spill_read + self.spill_read))
                    last_meta_save = now2

                # pause / throttle
                loop_elapsed = time.monotonic() - loop_t0
                sleep_s = max(0.0, a.tick_s - loop_elapsed)
                if snap["paused"]:
                    sleep_s = max(sleep_s, a.tick_s)
                elif snap["throttle_ms"] > 0 and n_disp > 0:
                    sleep_s += snap["throttle_ms"] / 1000.0
                if sleep_s > 0:
                    time.sleep(sleep_s)

            # tous les workers doivent être inactifs
            deadline = time.monotonic() + 5.0
            while any(w.busy for w in self.workers) and time.monotonic() < deadline:
                wp = [w.pid for w in self.workers if w.proc.is_alive()]
                s = self.monitor.sample(wp)
                self._collect(s, time.monotonic())
                time.sleep(0.02)

        finally:
            for w in list(self.workers):
                self.shutdown_worker(w, graceful=True)
            self.workers = []
            self._save_batch_seq()

        self.finalize()

    # ------------------------------------------------------------------
    def finalize(self):
        a = self.args
        t_end = time.monotonic()
        active_now = t_end - self._run_t0
        total_active = self.prev_active_seconds + active_now
        q = self.queue
        done_rows = q.done_rows_in_seq()
        if len(done_rows) != self.total:
            raise RuntimeError(f"finalize incomplete: {len(done_rows)}/{self.total}")
        res = reseau.finalize_from_result_files(done_rows, dim=a.dim, width=a.width)
        records = res.pop("records")
        with open(os.path.join(self.workdir, "layers_result.jsonl"), "w") as f:
            for rec in records:
                f.write(json.dumps(rec) + "\n")

        # borne haute du pic RSS de l'arbre : HWM parent + somme des HWM workers
        upper_bound = self.peak_main_hwm + self.retired_hwm_sum
        # octets réellement matérialisés sur disque (chaque tâche n'est écrite qu'une fois)
        spill_written_exact = q.conn.execute(
            "SELECT COALESCE(SUM(payload_bytes),0) FROM tasks"
        ).fetchone()[0]
        for w in self.workers:
            upper_bound += w.peak_hwm
        # (workers déjà fermés dans run() ; borne calculée avec les HWM cumulés)
        summary = {
            "result": res,
            "config": {
                "layers": a.layers,
                "width": a.width,
                "dim": a.dim,
                "key": a.key,
                "block": a.block,
                "ceiling_gib": a.ceiling_gib,
                "ceiling_bytes": self.reg.ceiling_bytes,
                "safety_fraction": a.safety,
                "budget_bytes": self.reg.budget_bytes,
                "max_workers": a.max_workers,
                "max_batch_tasks": a.max_batch_tasks,
                "spill_cap_tasks": a.spill_cap_tasks,
                "system_reserve_bytes": self.reg.system_reserve_bytes,
                "system_pause_bytes": self.reg.system_pause_bytes,
                "cpu_high_pct": a.cpu_high,
                "cpu_low_pct": a.cpu_low,
            },
            "resume": self.resume_info,
            "totals": {
                "tasks": self.total,
                "neurons": a.layers * a.width,
                "weights_bytes": self.total * ((a.block * a.dim * 4) + (a.block * 4)),
                "elapsed_active_s": round(active_now, 3),
                "total_active_s_across_resumes": round(total_active, 3),
                "peak_tree_rss_bytes_sampled": self.peak_tree,
                "peak_main_hwm_bytes": self.peak_main_hwm,
                "peak_worker_hwm_bytes": self.peak_worker_hwm,
                "peak_tree_rss_upper_bound_bytes": upper_bound,
                "max_waiting_tasks_on_disk": self.max_waiting_tasks,
                "max_waiting_bytes_on_disk": self.max_waiting_bytes,
                "max_running_tasks": self.max_running,
                "spill_written_bytes": spill_written_exact,
                "spill_written_counter_bytes": self.prev_spill_written + self.spill_written,
                "spill_read_bytes": self.prev_spill_read + self.spill_read,
                "spill_written_this_segment_bytes": self.spill_written,
                "spill_read_this_segment_bytes": self.spill_read,
                "paused_seconds": round(self.paused_seconds, 3),
                "throttled_seconds": round(self.throttled_seconds, 3),
                "paused_events": self.paused_events,
                "adaptations": self.adaptations_count,
                "avg_concurrency_timeweighted": round(self._tw_conc / self._tw_time, 3)
                if self._tw_time > 0
                else 0,
                "avg_batch_tasks_timeweighted": round(self._tw_batch / self._tw_time, 3)
                if self._tw_time > 0
                else 0,
                "avg_busy_workers_timeweighted": round(self._tw_active / self._tw_time, 3)
                if self._tw_time > 0
                else 0,
                "throughput_neurons_per_s": round((a.layers * a.width) / active_now, 1)
                if active_now > 0
                else 0,
                "loops": self._loop_count,
                "disk_free_end": 0,
            },
        }
        try:
            summary["totals"]["disk_free_end"] = shutil.disk_usage(self.workdir).free
        except OSError:
            pass
        with open(os.path.join(self.workdir, "final_result.json"), "w") as f:
            json.dump(summary, f, indent=2)
        q.set_meta("active_seconds", f"{total_active:.3f}")
        q.set_meta("spill_written", str(self.prev_spill_written + self.spill_written))
        q.set_meta("spill_read", str(self.prev_spill_read + self.spill_read))
        q.set_meta("finished", str(time.time()))
        q.set_meta("state", "done")
        q.conn.commit()
        for fh in (self._metrics_f, self._batches_f, self._layers_f, self._adapt_f, self._errors_f):
            try:
                fh.close()
            except Exception:
                pass
        print(json.dumps({"workdir": self.workdir, "result": res, "totals": summary["totals"]}))


def build_arg_parser():
    ap = argparse.ArgumentParser(description="Ordonnanceur additif pulse-essaim")
    ap.add_argument("--layers", type=int, default=350)
    ap.add_argument("--width", type=int, default=reseau.WIDTH)
    ap.add_argument("--dim", type=int, default=reseau.DIM)
    ap.add_argument("--block", type=int, default=reseau.BLOCK)
    ap.add_argument("--key", default=reseau.KEY)
    ap.add_argument("--workdir", required=True)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--fresh", action="store_true")
    g.add_argument("--resume", action="store_true")
    ap.add_argument("--ceiling-gib", type=float, default=6.21)
    ap.add_argument("--safety", type=float, default=0.80)
    ap.add_argument("--max-workers", type=int, default=4)
    ap.add_argument("--max-batch-tasks", type=int, default=16)
    ap.add_argument("--min-batch-tasks", type=int, default=1)
    ap.add_argument("--spill-cap-tasks", type=int, default=256)
    ap.add_argument("--spill-cap-bytes", type=int, default=256 * 2**20)
    ap.add_argument("--tick-s", type=float, default=0.05)
    ap.add_argument("--log-interval-s", type=float, default=0.2)
    ap.add_argument("--produce-burst-s", type=float, default=0.15)
    ap.add_argument("--disk-reserve-bytes", type=int, default=512 * 2**20)
    ap.add_argument("--system-reserve-gib", type=float, default=3.2)
    ap.add_argument("--system-pause-gib", type=float, default=2.6)
    ap.add_argument("--cpu-high", type=float, default=85.0)
    ap.add_argument("--cpu-low", type=float, default=60.0)
    return ap


def main(argv=None):
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    if not args.fresh and not args.resume:
        if os.path.exists(os.path.join(os.path.abspath(args.workdir), "queue.db")):
            args.resume = True
        else:
            args.fresh = True
    sched = Scheduler(args)
    try:
        sched.run()
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        raise


if __name__ == "__main__":
    main()
