"""Moteur universel de PAQUETS DE CALCUL (pulse-essaim).

Principes:
  - toutes les unités de travail sont d'abord écrites dans une file SQLite sur disque;
  - avant chaque paquet, le gouverneur mesure RSS, RAM disponible et CPU;
  - il choisit le plus grand paquet qui tient sous 80 % du plafond mesuré;
  - plusieurs paquets sont regroupés dans un même fichier de parties (ajout séquentiel,
    rotation à 64 Mo) pour éviter des milliers de petits fichiers;
  - chaque paquet est validé dans la file après écriture de sa partie sur disque;
  - MemoryError: le paquet est réduit et réessayé sans perte;
  - garde-fou disque: les résultats ne peuvent pas dépasser le disque disponible;
  - réduction ordonnée: les parties sont relues dans l'ordre exact et réduites
    séquentiellement, sans jamais regrouper les sommes flottantes.
"""

from __future__ import annotations

import hashlib
import os
import pickle
import shutil
import sqlite3
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Iterable

import resources as res


DEFAULT_MEASURED_CAP_BYTES = 6_210_000_000  # ancien plafond figé (repli seulement)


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
class EngineConfig:
    # None = plafond dynamique calcule sur la RAM totale (total - reserve OS, borne)
    measured_cap_bytes: int | None = None
    safety_fraction: float = 0.80
    cap_is_relative: bool = False  # tests: budget de travail ajouté au RSS de base
    fixed_overhead_bytes: int = 64 * 1024 * 1024
    safety_pad_bytes: int = 64 * 1024 * 1024
    spool_chunk_units: int = 200_000
    adaptive: bool = True
    cpu_high_percent: float = 90.0
    throttle_sleep_s: float = 0.05
    min_throttle_interval_s: float = 0.1  # ne pas payer 50 ms pour chaque micro-paquet
    min_throttle_sleep_s: float = 0.0005
    mem_low_fraction: float = 0.25
    deep_throttle_sleep_s: float = 0.25
    max_oom_retries: int = 4
    max_wait_cycles: int = 200
    max_packet_units: int | None = None  # test d'invariance seulement; None = pas de limite
    min_one_packet: bool = False
    payload_chunk_bytes: int = 8 * 1024 * 1024
    sampler_interval_s: float = 0.005
    part_rotate_bytes: int = 64 * 1024 * 1024  # regroupe les écritures de parties
    commit_every_packets: int = 256  # regroupe aussi les validations SQLite
    commit_every_bytes: int = 8 * 1024 * 1024
    disk_reserve_bytes: int = 512 * 1024 * 1024  # réserve de sécurité sur le disque réel
    disk_quota_bytes: int | None = None  # budget de résultats pour tests; None = disque réel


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
    measured_cap_bytes_effective: int = 0
    cap_ceiling_bytes: int = 0
    mem_total_start: int = 0
    mem_available_start: int = 0
    guard_basis: dict[str, Any] = field(default_factory=dict)
    part_files_written: list[str] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)
    config: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class PacketEngine:
    def __init__(self, workdir: str, config: EngineConfig | None = None) -> None:
        self.workdir = os.path.abspath(workdir)
        self.parts_dir = os.path.join(self.workdir, "parts")
        self.db_path = os.path.join(self.workdir, "queue.sqlite")
        os.makedirs(self.parts_dir, exist_ok=True)
        self.cfg = config or EngineConfig()
        self._dynamic_cap = self.cfg.measured_cap_bytes is None
        if self._dynamic_cap:
            self.cfg.measured_cap_bytes = res.dynamic_cap_bytes()
        self._guard_basis = res.guard_basis()
        self.conn = sqlite3.connect(self.db_path, timeout=30.0)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS queue ("
            "seq INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT NOT NULL, "
            "start INTEGER, stop INTEGER, n_units INTEGER NOT NULL, "
            "payload BLOB, bytes_per_unit INTEGER NOT NULL)"
        )
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS parts ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, seq INTEGER NOT NULL, "
            "n_units INTEGER NOT NULL, path TEXT NOT NULL, offset INTEGER NOT NULL DEFAULT 0, "
            "nbytes INTEGER NOT NULL, sha256 TEXT NOT NULL)"
        )
        cols = {row[1] for row in self.conn.execute("PRAGMA table_info(parts)")}
        if "offset" not in cols:
            self.conn.execute("ALTER TABLE parts ADD COLUMN offset INTEGER NOT NULL DEFAULT 0")
        self.conn.commit()
        self.cpu_meter = res.CpuMeter()
        self._pending_cache = self._pending_units()
        self._parts_bytes_on_disk = int(
            self.conn.execute("SELECT COALESCE(SUM(nbytes), 0) FROM parts").fetchone()[0]
        )
        self._active_cap_ceiling = int(self.cfg.safety_fraction * self.cfg.measured_cap_bytes)
        self._part_fh = None
        self._part_path: str | None = None
        self._part_file_bytes = 0
        self._part_group_no = 0
        self._files_written: list[str] = []

    # ---------- file sur disque ----------
    def _pending_units(self) -> int:
        row = self.conn.execute("SELECT COALESCE(SUM(n_units), 0) FROM queue").fetchone()
        return int(row[0])

    def _queue_disk_bytes(self) -> int:
        total = 0
        for suffix in ("", "-wal", "-shm"):
            p = self.db_path + suffix
            try:
                total += os.path.getsize(p)
            except FileNotFoundError:
                pass
        return total

    def _current_disk_bytes(self) -> int:
        return self._queue_disk_bytes() + self._parts_bytes_on_disk

    def enqueue(self, units: Iterable[Any] | range, bytes_per_unit: int) -> tuple[int, float]:
        """Écrit toutes les unités dans la file disque; rien n'est gardé en RAM."""
        t0 = time.monotonic()
        if bytes_per_unit <= 0:
            raise ValueError("bytes_per_unit doit être > 0")
        if isinstance(units, range):
            chunk = max(1, int(self.cfg.spool_chunk_units))
            if self.cfg.max_packet_units is not None:
                chunk = min(chunk, max(1, int(self.cfg.max_packet_units)))
            rows = []
            total = 0
            for start in range(units.start, units.stop, units.step * chunk):
                stop = min(units.stop, start + units.step * chunk)
                n = len(range(start, stop, units.step))
                if n <= 0:
                    continue
                rows.append(("range", start, stop, n, None, int(bytes_per_unit)))
                total += n
            if rows:
                self.conn.executemany(
                    "INSERT INTO queue(kind,start,stop,n_units,payload,bytes_per_unit) VALUES (?,?,?,?,?,?)",
                    rows,
                )
                self.conn.commit()
            self._pending_cache = self._pending_units()
            return total, time.monotonic() - t0

        # Unités génériques: lots bornés, picklés dans des BLOB SQLite.
        max_units = max(32, min(5000, int(self.cfg.payload_chunk_bytes // max(1, bytes_per_unit))))
        if self.cfg.max_packet_units is not None:
            max_units = max(1, min(max_units, int(self.cfg.max_packet_units)))
        total = 0
        batch: list[tuple[Any, ...]] = []
        buf: list[Any] = []

        def flush_rows() -> None:
            if batch:
                self.conn.executemany(
                    "INSERT INTO queue(kind,start,stop,n_units,payload,bytes_per_unit) VALUES (?,?,?,?,?,?)",
                    batch,
                )
                self.conn.commit()
                batch.clear()

        for u in units:
            buf.append(u)
            if len(buf) >= max_units:
                batch.append(("payload", None, None, len(buf), sqlite3.Binary(pickle.dumps(buf, protocol=pickle.HIGHEST_PROTOCOL)), int(bytes_per_unit)))
                total += len(buf)
                buf = []
                if len(batch) >= 1000:
                    flush_rows()
        if buf:
            batch.append(("payload", None, None, len(buf), sqlite3.Binary(pickle.dumps(buf, protocol=pickle.HIGHEST_PROTOCOL)), int(bytes_per_unit)))
            total += len(buf)
        flush_rows()
        self._pending_cache = self._pending_units()
        return total, time.monotonic() - t0

    def _load_packet(self, need: int) -> tuple[Any, list[dict[str, Any]], int]:
        """Assemble un paquet à partir des premières lignes, sans charger le reste."""
        consumed: list[dict[str, Any]] = []
        pieces: list[Any] = []
        kind0: str | None = None
        remaining = need
        first_start = first_stop = None
        cur = self.conn.execute(
            "SELECT seq,kind,start,stop,n_units,payload,bytes_per_unit FROM queue ORDER BY seq"
        )
        for row in cur:
            if remaining <= 0:
                break
            row_kind = row["kind"]
            row_n = int(row["n_units"])
            take = min(row_n, remaining)
            if kind0 is None:
                kind0 = row_kind
            if row_kind != kind0:
                raise RuntimeError("file mélangeant range et payload dans un même paquet")
            if row_kind == "range":
                start, stop = int(row["start"]), int(row["stop"])
                rest = range(start + take, stop) if start + take < stop else None
                if first_start is None:
                    first_start = start
                    first_stop = start
                if first_stop != start:
                    raise RuntimeError("intervalles non contigus dans la file")
                first_stop = start + take
            else:
                payload = pickle.loads(bytes(row["payload"]))
                piece = payload[:take]
                rest = payload[take:] if take < len(payload) else None
                pieces.extend(piece)
            consumed.append({"row": row, "take": take, "rest": rest, "kind": row_kind})
            remaining -= take
            if remaining <= 0:
                break
        got = need - remaining
        units_obj: Any = range(first_start, first_stop) if kind0 == "range" else pieces  # type: ignore[arg-type]
        return units_obj, consumed, got

    def _commit_packet(
        self,
        consumed: list[dict[str, Any]],
        packet_units: int,
        part_path: str,
        part_offset: int,
        nbytes: int,
        digest: str,
    ) -> None:
        first_seq = int(consumed[0]["row"]["seq"])
        # Pas de commit ici: le lot de paquets est validé ensemble par run().
        for item in consumed:
            row = item["row"]
            rest = item["rest"]
            seq = int(row["seq"])
            if rest is None:
                self.conn.execute("DELETE FROM queue WHERE seq=?", (seq,))
            elif item["kind"] == "range":
                self.conn.execute(
                    "UPDATE queue SET start=?, stop=?, n_units=? WHERE seq=?",
                    (rest.start, rest.stop, len(rest), seq),
                )
            else:
                blob = pickle.dumps(rest, protocol=pickle.HIGHEST_PROTOCOL)
                self.conn.execute(
                    "UPDATE queue SET n_units=?, payload=? WHERE seq=?",
                    (len(rest), sqlite3.Binary(blob), seq),
                )
        self.conn.execute(
            "INSERT INTO parts(seq,n_units,path,offset,nbytes,sha256) VALUES (?,?,?,?,?,?)",
            (first_seq, packet_units, part_path, int(part_offset), nbytes, digest),
        )

    # ---------- écriture groupée des parties ----------
    def _close_part(self) -> None:
        if self._part_fh is not None:
            try:
                self._part_fh.flush()
                self._part_fh.close()
            finally:
                self._part_fh = None
                self._part_path = None
                self._part_file_bytes = 0

    def _append_result(self, out_bytes: bytes) -> tuple[str, int]:
        """Ajoute un résultat à la partie courante; ouvre un nouveau fichier à la rotation."""
        if self._part_fh is None or self._part_file_bytes >= self.cfg.part_rotate_bytes:
            self._close_part()
            self._part_group_no += 1
            name = f"part-{self._part_group_no:05d}-{uuid.uuid4().hex[:10]}.bin"
            self._part_path = os.path.join(self.parts_dir, name)
            self._part_fh = open(self._part_path, "ab")
            self._part_file_bytes = 0
            self._files_written.append(name)
        offset = int(self._part_fh.tell())
        self._part_fh.write(out_bytes)
        # flush différé au commit du lot (ou à la fermeture du fichier)
        self._part_file_bytes += len(out_bytes)
        self._parts_bytes_on_disk += len(out_bytes)
        return self._part_path, offset  # type: ignore[return-value]

    # ---------- garde-fou disque ----------
    def result_disk_available(self) -> int:
        cfg = self.cfg
        if cfg.disk_quota_bytes is not None:
            return max(0, int(cfg.disk_quota_bytes) - self._parts_bytes_on_disk - int(cfg.disk_reserve_bytes))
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

    # ---------- gouverneur mémoire / CPU ----------
    def choose_packet_units(self, pending: int, est_bpu: int, rss_now: int, mem_avail: int, cpu_pct: float) -> tuple[int, dict[str, Any]]:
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
        t_start = time.monotonic()
        rss_start = res.current_rss_bytes()
        self.cpu_meter.sample()
        units_total, spool_s = self.enqueue(units, bytes_per_unit)
        self._guard_basis = res.guard_basis()
        if self._dynamic_cap:
            self.cfg.measured_cap_bytes = res.dynamic_cap_bytes()
        if self.cfg.cap_is_relative:
            base_rss = res.current_rss_bytes()
            self._active_cap_ceiling = int(self.cfg.safety_fraction * self.cfg.measured_cap_bytes) + base_rss
        else:
            self._active_cap_ceiling = int(self.cfg.safety_fraction * self.cfg.measured_cap_bytes)
        result = RunResult(
            name=name,
            units_total=units_total,
            bytes_per_unit_declared=bytes_per_unit,
            spool_s=spool_s,
            rss_start=rss_start,
            measured_cap_bytes_effective=int(self.cfg.measured_cap_bytes),
            cap_ceiling_bytes=int(self._active_cap_ceiling),
            mem_total_start=int(self._guard_basis.get("system_total_bytes", 0)),
            mem_available_start=int(self._guard_basis.get("system_available_bytes", 0)),
            guard_basis=dict(self._guard_basis),
        )
        disk_bpu = int(disk_bytes_per_unit) if disk_bytes_per_unit is not None else 0
        result.disk_bytes_per_unit = disk_bpu
        result.disk_guard_enabled = disk_bpu > 0
        avail_start = self.result_disk_available()
        result.disk_checked_available_start = avail_start
        if disk_bpu > 0 and units_total > 0:
            # Préflight: refuse avant tout calcul si les résultats ne tiennent pas.
            self._check_disk_for_units(units_total, disk_bpu, self._pending_units())

        est_bpu = int(bytes_per_unit)
        disk_peak = self._current_disk_bytes()
        rss_peak_sampled = rss_start
        mem_min = res.mem_available_bytes()
        cpu_samples: list[float] = []
        t_compute = 0.0
        packet_no = 0
        batch_packets = 0
        batch_bytes = 0
        mutating = False
        last_packet_dt = 0.0
        last_throttle_t = 0.0
        sampler = res.ResourceSampler(interval_s=self.cfg.sampler_interval_s)
        sampler.start()
        try:
            while True:
                pending_before = self._pending_cache
                if pending_before <= 0:
                    break
                # --- régulation en continu ---
                cpu_pct = self.cpu_meter.sample()
                cpu_samples.append(cpu_pct)
                rss_now = res.current_rss_bytes()
                memavail = res.mem_available_bytes()
                throttled = False
                now_t = time.monotonic()
                if cpu_pct > self.cfg.cpu_high_percent and (now_t - last_throttle_t) >= self.cfg.min_throttle_interval_s:
                    # Pause proportionnelle au dernier paquet, bornée: les micro-paquets
                    # ne paient pas 50 ms chacun.
                    pause = min(
                        self.cfg.throttle_sleep_s,
                        max(self.cfg.min_throttle_sleep_s, last_packet_dt * 0.05),
                    )
                    time.sleep(pause)
                    last_throttle_t = time.monotonic()
                    result.cpu_throttles += 1
                    result.throttle_sleep_s += pause
                    throttled = True
                    self.cpu_meter.sample()
                if memavail < int(self.cfg.mem_low_fraction * res.mem_total_bytes()):
                    time.sleep(self.cfg.deep_throttle_sleep_s)
                    result.mem_throttles += 1
                    result.throttle_sleep_s += self.cfg.deep_throttle_sleep_s
                    throttled = True
                    memavail = res.mem_available_bytes()
                    rss_now = res.current_rss_bytes()

                wait_cycles = 0
                while True:
                    n, info = self.choose_packet_units(pending_before, est_bpu, rss_now, memavail, cpu_pct)
                    if n >= 1:
                        break
                    wait_cycles += 1
                    result.mem_throttles += 1
                    if wait_cycles >= self.cfg.max_wait_cycles:
                        if self.cfg.min_one_packet:
                            n = 1
                            result.below_budget_packets += 1
                            break
                        raise MemoryError(
                            f"RAM insuffisante pour un paquet de {name}: usable={info['usable']} est_bpu={est_bpu}; "
                            "la file reste intacte sur disque."
                        )
                    time.sleep(min(1.0, self.cfg.deep_throttle_sleep_s * wait_cycles))
                    memavail = res.mem_available_bytes()
                    rss_now = res.current_rss_bytes()
                    cpu_pct = self.cpu_meter.sample()

                # Garde-fou disque pour le paquet courant.
                if disk_bpu > 0:
                    self._check_disk_for_units(n, disk_bpu, pending_before)

                # --- calcul avec réessai si MemoryError ---
                attempt = 0
                while True:
                    packet_units_obj, consumed, got = self._load_packet(n)
                    if got != n or not consumed:
                        raise RuntimeError(f"file incohérente: attendu {n}, chargé {got}")
                    sampler.reset()
                    t0 = time.monotonic()
                    try:
                        out = compute(packet_units_obj)
                    except MemoryError:
                        if attempt >= self.cfg.max_oom_retries:
                            raise
                        attempt += 1
                        result.oom_retries += 1
                        est_bpu = max(est_bpu * 2, est_bpu + 1)
                        n = max(1, n // 2)
                        time.sleep(self.cfg.deep_throttle_sleep_s)
                        continue
                    dt = time.monotonic() - t0
                    break

                if not isinstance(out, (bytes, bytearray, memoryview)):
                    raise TypeError("compute doit retourner bytes/bytearray/memoryview")
                out_bytes = bytes(out)
                packet_no += 1
                mutating = True
                part_path, part_offset = self._append_result(out_bytes)
                digest = hashlib.sha256(out_bytes).hexdigest()
                self._commit_packet(consumed, n, part_path, part_offset, len(out_bytes), digest)
                mutating = False
                self._pending_cache = max(0, pending_before - n)
                pending_after = self._pending_cache
                batch_packets += 1
                batch_bytes += len(out_bytes)
                # Regroupe les validations SQLite: moins de commits, moins de latence.
                if (
                    pending_after == 0
                    or batch_packets >= max(1, int(self.cfg.commit_every_packets))
                    or batch_bytes >= max(1, int(self.cfg.commit_every_bytes))
                ):
                    if self._part_fh is not None:
                        self._part_fh.flush()
                    self.conn.commit()
                    batch_packets = 0
                    batch_bytes = 0

                peak_rss = sampler.rss_peak
                packet_mem_min = sampler.mem_available_min
                last_packet_dt = dt
                t_compute += dt
                result.packets += 1
                result.max_packet_units = max(result.max_packet_units, n)
                result.min_packet_units = n if result.min_packet_units == 0 else min(result.min_packet_units, n)
                result.disk_output_bytes += len(out_bytes)
                rss_peak_sampled = max(rss_peak_sampled, peak_rss)
                mem_min = min(mem_min, packet_mem_min or memavail)
                disk_now = self._current_disk_bytes()
                disk_peak = max(disk_peak, disk_now)
                event = PacketEvent(
                    packet=packet_no,
                    units=n,
                    cell_bytes=len(out_bytes),
                    est_bpu=est_bpu,
                    rss_before=rss_now,
                    rss_peak=peak_rss,
                    mem_available_before=memavail,
                    mem_available_min=packet_mem_min,
                    cpu_percent=cpu_pct,
                    pending_units_before=pending_before,
                    pending_units_after=pending_after,
                    compute_s=dt,
                    part_bytes=len(out_bytes),
                    part_path=os.path.basename(part_path),
                    part_offset=part_offset,
                    throttled=throttled,
                    oom_retry=attempt > 0,
                    est_peak_under_cap=(rss_now + info.get("limit_add", 0) <= self._active_cap_ceiling),
                )
                if log_events:
                    result.events.append(asdict(event))

                # Retour d'expérience: n'ajuste que si le pic dépasse franchement l'estimation.
                if self.cfg.adaptive and n > 0:
                    observed_delta = max(0, peak_rss - rss_now)
                    declared_total = n * est_bpu
                    threshold = max(32 * 1024 * 1024, int(declared_total * 1.15))
                    if observed_delta > threshold and observed_delta > 0:
                        proposed = int(observed_delta * 1.10 / n) + 1
                        est_bpu = max(est_bpu, min(proposed, max(est_bpu * 2, est_bpu + 1)))
                del packet_units_obj, consumed, out, out_bytes
        except BaseException:
            sampler.stop()
            if mutating:
                # Panne au milieu d'une écriture de paquet: on annule le lot non validé.
                try:
                    self.conn.rollback()
                except Exception:
                    pass
                self._parts_bytes_on_disk = int(
                    self.conn.execute("SELECT COALESCE(SUM(nbytes), 0) FROM parts").fetchone()[0]
                )
                self._pending_cache = self._pending_units()
            else:
                # Panne dans le calcul d'un paquet suivant: les paquets déjà prêts
                # dans le lot sont validés, la file garde le paquet en échec.
                try:
                    if self._part_fh is not None:
                        self._part_fh.flush()
                    self.conn.commit()
                except Exception:
                    try:
                        self.conn.rollback()
                    except Exception:
                        pass
            self._close_part()
            raise

        if batch_packets > 0:
            if self._part_fh is not None:
                self._part_fh.flush()
            self.conn.commit()
        sampler.stop()
        self._close_part()
        result.bytes_per_unit_effective = est_bpu
        result.compute_s = t_compute
        result.total_s = time.monotonic() - t_start
        result.avg_packet_units = (units_total / result.packets) if result.packets else 0.0
        result.throughput_units_s = (units_total / t_compute) if t_compute > 0 else 0.0
        result.disk_peak_bytes = max(disk_peak, self._current_disk_bytes())
        result.queue_db_bytes = self._queue_disk_bytes()
        result.rss_peak_sampled = max(rss_peak_sampled, res.current_rss_bytes())
        result.vmhwm = res.peak_rss_bytes()
        result.mem_available_min = min(mem_min, res.mem_available_bytes())
        result.pending_final = self._pending_cache
        result.cpu_percent_avg = sum(cpu_samples) / len(cpu_samples) if cpu_samples else 0.0
        result.cpu_percent_max = max(cpu_samples) if cpu_samples else 0.0
        result.config = asdict(self.cfg)
        result.part_files_written = list(self._files_written)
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
    def iter_parts(self, chunk_size: int = 1024 * 1024) -> Iterable[bytes]:
        """Relit les parties dans l'ordre exact de la table parts (id croissant)."""
        rows = self.conn.execute("SELECT path, offset, nbytes FROM parts ORDER BY id").fetchall()
        cur_path: str | None = None
        fh = None
        try:
            for path, offset, nbytes in rows:
                if path != cur_path:
                    if fh is not None:
                        fh.close()
                    fh = open(path, "rb")
                    cur_path = path
                fh.seek(int(offset))
                remaining = int(nbytes)
                while remaining > 0:
                    b = fh.read(min(chunk_size, remaining))
                    if not b:
                        raise IOError(f"partie tronquée: {path} offset={offset}")
                    remaining -= len(b)
                    yield b
        finally:
            if fh is not None:
                fh.close()

    def ordered_reduce(self, initial: Any, step: Callable[[Any, bytes], Any]) -> Any:
        """Réduction ordonnée: applique step sur chaque partie dans l'ordre exact.

        Pour une somme flottante, step doit ajouter CHAQUE valeur de la partie à
        l'accumulateur, dans l'ordre. Il ne faut jamais additionner des sommes
        partielles entre elles: l'ordre des additions flottantes changerait.
        """
        acc = initial
        for chunk in self.iter_parts():
            acc = step(acc, chunk)
        return acc

    def merge_parts(self, destination: str, chunk_size: int = 1024 * 1024) -> str:
        os.makedirs(os.path.dirname(os.path.abspath(destination)), exist_ok=True)
        h = hashlib.sha256()
        tmp = destination + ".tmp"
        with open(tmp, "wb") as out:
            for chunk in self.iter_parts(chunk_size):
                h.update(chunk)
                out.write(chunk)
            out.flush()
        os.replace(tmp, destination)
        return h.hexdigest()

    def part_count(self) -> int:
        """Nombre de parties logiques (paquets validés)."""
        return int(self.conn.execute("SELECT COUNT(*) FROM parts").fetchone()[0])

    def part_file_count(self) -> int:
        """Nombre de fichiers de parties réellement créés."""
        return int(self.conn.execute("SELECT COUNT(DISTINCT path) FROM parts").fetchone()[0])

    def pending_units(self) -> int:
        return self._pending_units()

    def close(self) -> None:
        self._close_part()
        try:
            self.conn.close()
        except Exception:
            pass


def cleanup_workdir(workdir: str) -> None:
    shutil.rmtree(workdir, ignore_errors=True)
