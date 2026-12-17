"""Moteur de paquets accéléré — couche ajoutée, interface identique.

La fonction ``compute`` reçoit exactement les mêmes unités, dans le même ordre,
et retourne les mêmes octets. Seule la gestion change :

- file : journal binaire en ajout seul (``journal.py``), zéro SQLite, aucun
  reste de lot re-picklé ; validations groupées en un ``write`` ;
- parties : écriture asynchrone en double tampon borné (``io_async.py``),
  SHA-256 calculé par le thread d'E/S, rotation inchangée ;
- prélecture : le lot picklé suivant est lu/décodé pendant le calcul courant ;
- gouverneur : mesures réelles Win32 (RSS, pic WorkingSet, RAM disponible, CPU)
  avec la même formule de marge de sécurité que le moteur de référence ;
- réduction ordonnée : ``iter_parts`` et ``ordered_reduce`` gardent exactement
  l'ordre et les frontières de morceaux du moteur de référence ;
- reprise : relecture séquentielle du journal avec CRC32, queue tronquée
  ignorée (même sémantique que le rollback d'un lot non validé).
"""
from __future__ import annotations

import hashlib
import mmap
import os
import shutil
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Iterable

from . import resources_nt as res
from .io_async import AsyncPartWriter, InlinePartWriter, PayloadPrefetcher
from .journal import JournalStore

DEFAULT_MEASURED_CAP_BYTES = 6_210_000_000


class DiskLimitExceeded(RuntimeError):
    """Le garde-fou disque refuse un travail qui ne tiendrait pas sur le disque."""

    def __init__(
        self,
        message: str,
        *,
        required_bytes: int,
        available_bytes: int,
        max_units: int,
        units_requested: int,
        pending_units: int = 0,
    ) -> None:
        super().__init__(message)
        self.required_bytes = int(required_bytes)
        self.available_bytes = int(available_bytes)
        self.max_units = int(max_units)
        self.units_requested = int(units_requested)
        self.pending_units = int(pending_units)


@dataclass
class AccelConfig:
    # --- champs identiques à EngineConfig (mêmes défauts) ---
    measured_cap_bytes: int = DEFAULT_MEASURED_CAP_BYTES
    safety_fraction: float = 0.80
    cap_is_relative: bool = False
    fixed_overhead_bytes: int = 64 * 1024 * 1024
    safety_pad_bytes: int = 64 * 1024 * 1024
    spool_chunk_units: int = 200_000
    adaptive: bool = True
    cpu_high_percent: float = 90.0
    throttle_sleep_s: float = 0.05
    min_throttle_interval_s: float = 0.1
    min_throttle_sleep_s: float = 0.0005
    mem_low_fraction: float = 0.25
    deep_throttle_sleep_s: float = 0.25
    max_oom_retries: int = 4
    max_wait_cycles: int = 200
    max_packet_units: int | None = None
    min_one_packet: bool = False
    payload_chunk_bytes: int = 8 * 1024 * 1024
    sampler_interval_s: float = 0.005
    part_rotate_bytes: int = 64 * 1024 * 1024
    commit_every_packets: int = 256
    commit_every_bytes: int = 8 * 1024 * 1024
    disk_reserve_bytes: int = 512 * 1024 * 1024
    disk_quota_bytes: int | None = None
    # --- champs propres à l'accélérateur ---
    use_async_writer: bool = True
    max_inflight_parts: int = 2
    use_prefetch: bool = True
    hash_in_writer: bool = True
    fsync_journal: bool = False
    use_sampler: bool = True
    use_mmap_read: bool = False
    prefetch_batch: int = 2
    governor_refresh_s: float = 0.02  # mesures CPU/RAM système mutualisées (RSS lu à chaque paquet)
    coalesce_small: bool = True          # regroupe les petites sorties en un seul write
    coalesce_max_bytes: int = 64 * 1024   # seuil de sortie "petite"
    coalesce_chunk_bytes: int = 1024 * 1024  # taille max d'un bloc écrit groupé

    @classmethod
    def from_base(cls, base: Any) -> "AccelConfig":
        cfg = cls()
        for name in cls.__dataclass_fields__:  # type: ignore[attr-defined]
            if hasattr(base, name):
                setattr(cfg, name, getattr(base, name))
        return cfg


@dataclass
class PacketEvent:
    packet: int
    units: int
    cell_bytes: int
    est_bpu: int
    rss_before: int
    rss_peak: int
    mem_available_before: int
    mem_available_min: int
    cpu_percent: float
    pending_units_before: int
    pending_units_after: int
    compute_s: float
    part_bytes: int
    part_path: str
    part_offset: int
    throttled: bool
    oom_retry: bool
    est_peak_under_cap: bool


@dataclass
class RunResult:
    name: str
    units_total: int = 0
    packets: int = 0
    max_packet_units: int = 0
    min_packet_units: int = 0
    avg_packet_units: float = 0.0
    bytes_per_unit_declared: int = 0
    bytes_per_unit_effective: int = 0
    spool_s: float = 0.0
    compute_s: float = 0.0
    total_s: float = 0.0
    throughput_units_s: float = 0.0
    disk_output_bytes: int = 0
    disk_peak_bytes: int = 0
    queue_db_bytes: int = 0
    rss_start: int = 0
    rss_peak_sampled: int = 0
    vmhwm: int = 0
    mem_available_min: int = 0
    cpu_percent_avg: float = 0.0
    cpu_percent_max: float = 0.0
    cpu_throttles: int = 0
    mem_throttles: int = 0
    throttle_sleep_s: float = 0.0
    oom_retries: int = 0
    pending_final: int = 0
    below_budget_packets: int = 0
    disk_guard_enabled: bool = False
    disk_bytes_per_unit: int = 0
    disk_checked_available_start: int = 0
    output_sha256: str = ""
    part_files_written: list[str] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)
    config: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class AcceleratedPacketEngine:
    def __init__(self, workdir: str, config: AccelConfig | None = None) -> None:
        self.workdir = os.path.abspath(workdir)
        self.parts_dir = os.path.join(self.workdir, "parts")
        os.makedirs(self.parts_dir, exist_ok=True)
        self.cfg = config or AccelConfig()
        self.journal = JournalStore(self.workdir, fsync_journal=self.cfg.fsync_journal)
        self.prefetcher: PayloadPrefetcher | None = None
        if self.cfg.use_prefetch:
            self.prefetcher = PayloadPrefetcher(self.journal.payload_path)
            self.journal.prefetcher = self.prefetcher
        self.cpu_meter = res.CpuMeter()
        self._active_cap_ceiling = int(self.cfg.safety_fraction * self.cfg.measured_cap_bytes)
        self._gov_last_t = -1e18
        self._gov_cpu = 0.0
        self._gov_memavail = 0

    # ---------- file sur disque ----------
    def _pending_units(self) -> int:
        return self.journal.pending_units

    def _queue_disk_bytes(self) -> int:
        return self.journal.disk_bytes()

    def _current_disk_bytes(self) -> int:
        return self.journal.disk_bytes()

    def enqueue(self, units: Iterable[Any] | range, bytes_per_unit: int) -> tuple[int, float]:
        t0 = time.perf_counter()
        if bytes_per_unit <= 0:
            raise ValueError("bytes_per_unit doit être > 0")
        cfg = self.cfg
        if isinstance(units, range):
            if units.step <= 0:
                raise ValueError(
                    f"plage à pas négatif ou nul non supportée: step={units.step}")
            chunk = max(1, int(cfg.spool_chunk_units))
            if cfg.max_packet_units is not None:
                chunk = min(chunk, max(1, int(cfg.max_packet_units)))
            total = 0
            step = units.step
            for start in range(units.start, units.stop, step * chunk):
                stop = min(units.stop, start + step * chunk)
                n = len(range(start, stop, step))
                if n <= 0:
                    continue
                self.journal.add_range_row(start, stop, step, n, int(bytes_per_unit))
                total += n
            self.journal.commit()
            return total, time.perf_counter() - t0

        # Unités génériques : lots bornés, écrits dans payload.bin par paquets.
        max_units = max(32, min(5000, int(cfg.payload_chunk_bytes // max(1, bytes_per_unit))))
        total = 0
        chunk: list[Any] = []
        batch: list[list[Any]] = []
        for u in units:
            chunk.append(u)
            if len(chunk) >= max_units:
                batch.append(chunk)
                total += len(chunk)
                chunk = []
                if len(batch) >= max(1, int(cfg.prefetch_batch)):
                    self.journal.add_payload_chunks(batch, int(bytes_per_unit))
                    self.journal.commit()
                    batch = []
        if chunk:
            batch.append(chunk)
            total += len(chunk)
        if batch:
            self.journal.add_payload_chunks(batch, int(bytes_per_unit))
            self.journal.commit()
        return total, time.perf_counter() - t0

    # ---------- garde-fou disque ----------
    def result_disk_available(self) -> int:
        cfg = self.cfg
        if cfg.disk_quota_bytes is not None:
            return max(0, int(cfg.disk_quota_bytes) - self.journal.parts_bytes - int(cfg.disk_reserve_bytes))
        try:
            free = shutil.disk_usage(self.workdir).free
        except OSError:
            return 0
        return max(0, int(free) - int(cfg.disk_reserve_bytes))

    def _check_disk_for_units(self, units_requested: int, disk_bpu: int, pending_units: int) -> None:
        required = int(units_requested) * int(disk_bpu)
        available = self.result_disk_available()
        if required > available:
            raise DiskLimitExceeded(
                f"Garde-fou disque: {required} octets de résultats requis, {available} disponibles "
                f"({disk_bpu} octets/unité, max {available // disk_bpu} unités).",
                required_bytes=required,
                available_bytes=available,
                max_units=available // disk_bpu,
                units_requested=int(units_requested),
                pending_units=pending_units,
            )

    # ---------- gouverneur mémoire / CPU (mesures réelles) ----------
    def choose_packet_units(
        self, pending: int, est_bpu: int, rss_now: int, mem_avail: int, cpu_pct: float
    ) -> tuple[int, dict[str, Any]]:
        cfg = self.cfg
        cap_ceiling = self._active_cap_ceiling
        mem_limit = int(cfg.safety_fraction * mem_avail)
        limit_add = min(cap_ceiling - rss_now, mem_limit)
        usable = limit_add - cfg.fixed_overhead_bytes - cfg.safety_pad_bytes
        raw_fit = usable // max(1, est_bpu)
        info = {
            "cap_ceiling": cap_ceiling,
            "mem_limit": mem_limit,
            "limit_add": limit_add,
            "usable": usable,
            "fit": int(raw_fit),
        }
        if raw_fit >= 1:
            fit = int(raw_fit)
            if cfg.max_packet_units is not None:
                fit = min(fit, max(1, int(cfg.max_packet_units)))
            return min(pending, fit), info
        return 0, info

    # ---------- prélecture du lot suivant ----------
    def _next_head_after(self, consumed: list[dict[str, Any]]) -> dict[str, Any] | None:
        takes = {int(c["seq"]): int(c["take"]) for c in consumed}
        for row in self.journal.pending:
            take = takes.get(int(row["seq"]))
            if take is None:
                return row
            remaining = int(row["n_units"]) - take
            if remaining > 0:
                nxt = dict(row)
                nxt["n_units"] = remaining
                if row["kind"] == "range":
                    nxt["start"] = int(row["start"]) + take * int(row["step"])
                else:
                    nxt["consumed"] = int(row["consumed"]) + take
                return nxt
            # ligne entièrement consommée : on passe à la suivante
        return None

    def _maybe_prefetch(self, consumed: list[dict[str, Any]]) -> None:
        if self.prefetcher is None:
            return
        pending = self.journal.pending
        if not pending:
            return
        it = iter(pending)
        row = next(it, None)
        for item in consumed:
            if row is None:
                return
            if int(item["seq"]) != int(row["seq"]):
                break
            if int(item["take"]) < int(row["n_units"]):
                # La même ligne reste en tête ; déjà chargée par plan_packet.
                return
            row = next(it, None)
        if row is None or row["kind"] != "payload":
            return
        seq = int(row["seq"])
        if self.journal._payload_cache_seq == seq:
            return
        self.prefetcher.request(seq, int(row["offset"]), int(row["nbytes"]))

    # ---------- exécution ----------
    def run(
        self,
        name: str,
        units: Iterable[Any] | range,
        compute: Callable[[Any], bytes | bytearray | memoryview],
        bytes_per_unit: int,
        *,
        destination: str | None = None,
        keep_parts: bool = True,
        log_events: bool = True,
        disk_bytes_per_unit: int | None = None,
    ) -> RunResult:
        cfg = self.cfg
        t_start = time.perf_counter()
        rss_start = res.current_rss_bytes()
        self.cpu_meter.sample()
        units_total, spool_s = self.enqueue(units, bytes_per_unit)
        if cfg.cap_is_relative:
            base_rss = res.current_rss_bytes()
            self._active_cap_ceiling = int(cfg.safety_fraction * cfg.measured_cap_bytes) + base_rss
        else:
            self._active_cap_ceiling = int(cfg.safety_fraction * cfg.measured_cap_bytes)
        result = RunResult(
            name=name,
            units_total=units_total,
            bytes_per_unit_declared=bytes_per_unit,
            spool_s=spool_s,
            rss_start=rss_start,
        )
        disk_bpu = int(disk_bytes_per_unit) if disk_bytes_per_unit is not None else 0
        result.disk_bytes_per_unit = disk_bpu
        result.disk_guard_enabled = disk_bpu > 0
        avail_start = self.result_disk_available()
        result.disk_checked_available_start = avail_start
        if disk_bpu > 0 and units_total > 0:
            self._check_disk_for_units(units_total, disk_bpu, self._pending_units())

        est_bpu = int(bytes_per_unit)
        disk_peak = self._current_disk_bytes()
        rss_peak_sampled = rss_start
        mem_min = res.mem_available_bytes()
        cpu_samples: list[float] = []
        t_compute = 0.0
        packet_no = 0
        mutating = True
        last_packet_dt = 0.0
        last_throttle_t = 0.0

        writer = (
            AsyncPartWriter(
                self.parts_dir, cfg.part_rotate_bytes,
                max_inflight=cfg.max_inflight_parts, hash_data=cfg.hash_in_writer,
            )
            if cfg.use_async_writer
            else InlinePartWriter(
                self.parts_dir, cfg.part_rotate_bytes,
                max_inflight=cfg.max_inflight_parts, hash_data=cfg.hash_in_writer,
            )
        )
        sampler = res.ResourceSampler(interval_s=cfg.sampler_interval_s) if cfg.use_sampler else None
        if sampler is not None:
            sampler.start()

        batch_meta: list[dict[str, Any]] = []
        stage_meta: list[dict[str, Any]] = []
        stage_bytes = 0
        batch_packets = 0
        batch_bytes = 0

        def flush_small_stage() -> None:
            nonlocal stage_bytes
            if not stage_meta:
                return
            i = 0
            nstage = len(stage_meta)
            while i < nstage:
                m0 = stage_meta[i]
                path = m0["path"]
                start = int(m0["offset"])
                end = start
                parts: list[Any] = []
                j = i
                total = 0
                while j < nstage:
                    mj = stage_meta[j]
                    if (
                        mj["path"] != path
                        or int(mj["offset"]) != end
                        or (total > 0 and total + int(mj["nbytes"]) > cfg.coalesce_chunk_bytes)
                    ):
                        break
                    parts.append(mj["data"])
                    total += int(mj["nbytes"])
                    end += int(mj["nbytes"])
                    j += 1
                chunk = parts[0] if len(parts) == 1 else b"".join(parts)
                ticket = writer.submit_chunk(chunk, path, start)
                for k in range(i, j):
                    stage_meta[k]["ticket"] = ticket
                    stage_meta[k]["data"] = None
                i = j
            stage_meta.clear()
            stage_bytes = 0

        def flush_batch() -> None:
            nonlocal batch_packets, batch_bytes, mutating
            if not batch_meta:
                batch_packets = 0
                batch_bytes = 0
                return
            mutating = True
            flush_small_stage()
            tickets = [m["ticket"] for m in batch_meta]
            writer.wait_tickets(tickets)
            for m in batch_meta:
                ticket = m["ticket"]
                if m.get("small"):
                    path = m["path"]
                    offset = int(m["offset"])
                    nbytes = int(m["nbytes"])
                    sha_hex = m["sha"]
                else:
                    path = ticket.path
                    offset = int(ticket.offset)
                    nbytes = int(ticket.nbytes)
                    sha_hex = ticket.sha_hex
                self.journal.add_packet_record(
                    m["consumed"], m["n"], path, offset, nbytes, sha_hex,
                )
            self.journal.commit()
            batch_meta.clear()
            batch_packets = 0
            batch_bytes = 0
            mutating = False

        try:
            while True:
                pending_before = self.journal.pending_units
                if pending_before <= 0:
                    break
                now_t = time.monotonic()
                if (now_t - self._gov_last_t) >= cfg.governor_refresh_s:
                    self._gov_cpu = self.cpu_meter.sample()
                    self._gov_memavail = res.mem_available_bytes()
                    self._gov_last_t = now_t
                cpu_pct = self._gov_cpu
                cpu_samples.append(cpu_pct)
                rss_now = res.current_rss_bytes()
                memavail = self._gov_memavail
                throttled = False
                if cpu_pct > cfg.cpu_high_percent and (now_t - last_throttle_t) >= cfg.min_throttle_interval_s:
                    pause = min(cfg.throttle_sleep_s, max(cfg.min_throttle_sleep_s, last_packet_dt * 0.05))
                    time.sleep(pause)
                    last_throttle_t = time.monotonic()
                    result.cpu_throttles += 1
                    result.throttle_sleep_s += pause
                    throttled = True
                    self._gov_last_t = -1e18
                if memavail < int(cfg.mem_low_fraction * res.mem_total_bytes()):
                    time.sleep(cfg.deep_throttle_sleep_s)
                    result.mem_throttles += 1
                    result.throttle_sleep_s += cfg.deep_throttle_sleep_s
                    throttled = True
                    memavail = res.mem_available_bytes()
                    self._gov_memavail = memavail
                    rss_now = res.current_rss_bytes()

                wait_cycles = 0
                while True:
                    n, info = self.choose_packet_units(pending_before, est_bpu, rss_now, memavail, cpu_pct)
                    if n >= 1:
                        break
                    wait_cycles += 1
                    result.mem_throttles += 1
                    if wait_cycles >= cfg.max_wait_cycles:
                        if cfg.min_one_packet:
                            n = 1
                            result.below_budget_packets += 1
                            break
                        raise MemoryError(
                            f"RAM insuffisante pour un paquet de {name}: usable={info['usable']} est_bpu={est_bpu}; "
                            "la file reste intacte sur disque."
                        )
                    time.sleep(min(1.0, cfg.deep_throttle_sleep_s * wait_cycles))
                    memavail = res.mem_available_bytes()
                    self._gov_memavail = memavail
                    rss_now = res.current_rss_bytes()
                    cpu_pct = self.cpu_meter.sample()
                    self._gov_cpu = cpu_pct
                    self._gov_last_t = time.monotonic()

                if disk_bpu > 0:
                    self._check_disk_for_units(n, disk_bpu, pending_before)

                attempt = 0
                while True:
                    units_obj, consumed, got = self.journal.plan_packet(n)
                    if got != n or not consumed:
                        raise RuntimeError(f"file incohérente: attendu {n}, chargé {got}")
                    if sampler is not None:
                        # reset léger : seul le pic RSS repart (réutilise le relevé courant)
                        sampler.rss_peak = rss_now
                    self._maybe_prefetch(consumed)
                    t0 = time.perf_counter()
                    try:
                        out = compute(units_obj)
                    except MemoryError:
                        if attempt >= cfg.max_oom_retries:
                            raise
                        attempt += 1
                        result.oom_retries += 1
                        est_bpu = max(est_bpu * 2, est_bpu + 1)
                        n = max(1, n // 2)
                        time.sleep(cfg.deep_throttle_sleep_s)
                        continue
                    dt = time.perf_counter() - t0
                    break

                if not isinstance(out, (bytes, bytearray, memoryview)):
                    raise TypeError("compute doit retourner bytes/bytearray/memoryview")
                if not isinstance(out, bytes):
                    out = bytes(out)
                packet_no += 1
                mutating = True
                self.journal.apply_packet(consumed)
                nbytes = len(out)
                if cfg.coalesce_small and nbytes <= cfg.coalesce_max_bytes:
                    sha_hex = hashlib.sha256(out).hexdigest()
                    path_s, offset_s = writer.reserve(nbytes)
                    meta = {
                        "consumed": consumed, "n": n, "ticket": None, "small": True,
                        "data": out, "path": path_s, "offset": offset_s,
                        "nbytes": nbytes, "sha": sha_hex,
                    }
                    batch_meta.append(meta)
                    stage_meta.append(meta)
                    stage_bytes += nbytes
                    if stage_bytes >= max(1, int(cfg.coalesce_chunk_bytes)):
                        flush_small_stage()
                else:
                    flush_small_stage()
                    ticket = writer.submit(out)
                    if not cfg.hash_in_writer:
                        ticket.sha_hex = hashlib.sha256(out).hexdigest()
                    batch_meta.append({
                        "consumed": consumed, "n": n, "ticket": ticket, "small": False,
                    })
                pending_after = self.journal.pending_units
                result.disk_output_bytes += nbytes
                batch_packets += 1
                batch_bytes += nbytes
                if (
                    pending_after == 0
                    or batch_packets >= max(1, int(cfg.commit_every_packets))
                    or batch_bytes >= max(1, int(cfg.commit_every_bytes))
                ):
                    flush_batch()

                peak_rss = sampler.rss_peak if sampler is not None else max(rss_now, res.current_rss_bytes())
                packet_mem_min = sampler.mem_available_min if sampler is not None else memavail
                last_packet_dt = dt
                t_compute += dt
                result.packets += 1
                result.max_packet_units = max(result.max_packet_units, n)
                result.min_packet_units = n if result.min_packet_units == 0 else min(result.min_packet_units, n)
                rss_peak_sampled = max(rss_peak_sampled, peak_rss)
                mem_min = min(mem_min, packet_mem_min or memavail)
                disk_peak = max(disk_peak, self._current_disk_bytes())
                if log_events:
                    event = PacketEvent(
                        packet=packet_no, units=n, cell_bytes=nbytes, est_bpu=est_bpu,
                        rss_before=rss_now, rss_peak=peak_rss,
                        mem_available_before=memavail, mem_available_min=packet_mem_min,
                        cpu_percent=cpu_pct, pending_units_before=pending_before,
                        pending_units_after=pending_after, compute_s=dt,
                        part_bytes=nbytes, part_path=os.path.basename(ticket.path),
                        part_offset=ticket.offset, throttled=throttled,
                        oom_retry=attempt > 0,
                        est_peak_under_cap=(rss_now + info.get("limit_add", 0) <= self._active_cap_ceiling),
                    )
                    result.events.append(asdict(event))

                if cfg.adaptive and n > 0:
                    observed_delta = max(0, peak_rss - rss_now)
                    declared_total = n * est_bpu
                    threshold = max(32 * 1024 * 1024, int(declared_total * 1.15))
                    if observed_delta > threshold and observed_delta > 0:
                        proposed = int(observed_delta * 1.10 / n) + 1
                        est_bpu = max(est_bpu, min(proposed, max(est_bpu * 2, est_bpu + 1)))
                del units_obj, consumed, out
                mutating = False
        except BaseException:
            # Panne dans le calcul d'un paquet suivant : les paquets déjà prêts
            # dans le lot sont validés, la file garde le paquet en échec.
            try:
                if not mutating and batch_meta:
                    flush_batch()
            except Exception:
                self.journal.abort_buffer()
            if sampler is not None:
                sampler.stop()
            try:
                writer.close()
            except Exception:
                pass
            raise

        if batch_meta:
            flush_batch()
        if sampler is not None:
            sampler.stop()
        writer.close()
        if self.prefetcher is not None:
            self.prefetcher.join()

        result.bytes_per_unit_effective = est_bpu
        result.compute_s = t_compute
        result.total_s = time.perf_counter() - t_start
        result.avg_packet_units = (units_total / result.packets) if result.packets else 0.0
        result.throughput_units_s = (units_total / t_compute) if t_compute > 0 else 0.0
        result.disk_peak_bytes = max(disk_peak, self._current_disk_bytes())
        result.queue_db_bytes = self._queue_disk_bytes()
        result.rss_peak_sampled = max(rss_peak_sampled, res.current_rss_bytes())
        result.vmhwm = res.peak_rss_bytes()
        result.mem_available_min = min(mem_min, res.mem_available_bytes())
        result.pending_final = self.journal.pending_units
        result.cpu_percent_avg = sum(cpu_samples) / len(cpu_samples) if cpu_samples else 0.0
        result.cpu_percent_max = max(cpu_samples) if cpu_samples else 0.0
        result.config = asdict(cfg)
        result.part_files_written = list(writer.files_written)
        if destination:
            result.output_sha256 = self.merge_parts(destination)
        if not keep_parts:
            for p in set(result.part_files_written):
                try:
                    os.remove(os.path.join(self.parts_dir, p))
                except FileNotFoundError:
                    pass
        return result

    # ---------- résultats sur disque ----------
    def _exiger_journal_complet(self, action: str) -> None:
        """Refuse de livrer un résultat partiel si le journal est incomplet/corrompu."""
        pending = int(self.journal.pending_units)
        if self.journal.corrupted or pending > 0:
            etat = "corrompu" if self.journal.corrupted else "incomplet"
            detail = f" ({self.journal.corruption_detail})" if self.journal.corruption_detail else ""
            raise RuntimeError(
                f"{action} refusée: journal {etat}{detail}, {pending} unités en attente")

    def iter_parts(self, chunk_size: int = 1024 * 1024) -> Iterable[bytes]:
        """Relit les parties dans l'ordre exact des validations du journal.

        Les frontières de morceaux sont identiques au moteur de référence
        (une partie = des lectures de ``min(chunk_size, restant)``), ce qui garde
        exactement la même séquence d'octets pour ``ordered_reduce``.
        """
        self._exiger_journal_complet("lecture des parties")
        rows = self.journal.parts
        cur_path: str | None = None
        fh = None
        try:
            for p in rows:
                path = p["path"]
                if path != cur_path:
                    if fh is not None:
                        fh.close()
                    fh = open(path, "rb")
                    cur_path = path
                fh.seek(int(p["offset"]))
                remaining = int(p["nbytes"])
                while remaining > 0:
                    b = fh.read(min(chunk_size, remaining))
                    if not b:
                        raise IOError(f"partie tronquée: {path} offset={p['offset']}")
                    remaining -= len(b)
                    yield b
        finally:
            if fh is not None:
                fh.close()

    def ordered_reduce(self, initial: Any, step: Callable[[Any, bytes], Any]) -> Any:
        self._exiger_journal_complet("réduction ordonnée")
        acc = initial
        for chunk in self.iter_parts():
            acc = step(acc, chunk)
        return acc

    def merge_parts(self, destination: str, chunk_size: int = 1024 * 1024) -> str:
        self._exiger_journal_complet("fusion des parties")
        os.makedirs(os.path.dirname(os.path.abspath(destination)), exist_ok=True)
        h = hashlib.sha256()
        tmp = destination + ".tmp"
        parts = self.journal.parts
        with open(tmp, "wb") as out:
            if self.cfg.use_mmap_read and parts:
                idx = 0
                while idx < len(parts):
                    path = parts[idx]["path"]
                    group = [parts[idx]]
                    idx += 1
                    while idx < len(parts) and parts[idx]["path"] == path:
                        group.append(parts[idx])
                        idx += 1
                    with open(path, "rb") as f:
                        size = os.fstat(f.fileno()).st_size
                        if size == 0:
                            continue
                        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
                        try:
                            for p in group:
                                off = int(p["offset"])
                                remaining = int(p["nbytes"])
                                while remaining > 0:
                                    n = min(chunk_size, remaining)
                                    chunk = mm[off : off + n]
                                    h.update(chunk)
                                    out.write(chunk)
                                    off += n
                                    remaining -= n
                        finally:
                            mm.close()
            else:
                for chunk in self.iter_parts(chunk_size):
                    h.update(chunk)
                    out.write(chunk)
            out.flush()
        os.replace(tmp, destination)
        return h.hexdigest()

    def part_count(self) -> int:
        return len(self.journal.parts)

    def part_file_count(self) -> int:
        return len({p["path"] for p in self.journal.parts})

    def pending_units(self) -> int:
        return self.journal.pending_units

    def close(self) -> None:
        if self.prefetcher is not None:
            self.prefetcher.join()
        self.journal.close()


def cleanup_workdir(workdir: str) -> None:
    shutil.rmtree(workdir, ignore_errors=True)
