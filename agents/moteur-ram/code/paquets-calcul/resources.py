"""Mesures réelles des ressources (Linux /proc, repli psutil Windows/Linux)."""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, field

try:
    import psutil
except Exception:  # pragma: no cover
    psutil = None


# Garde mémoire dynamique (remplace l'ancien plafond figé à 6,21 Go).
# - réserve OS + autres processus : 3 Go
# - marge de sécurité sous la RAM disponible : 1,5 Go (voir mesures/RAPPORT)
# - plafond de secours dur : 12 Go
OS_RESERVE_BYTES = 3_000_000_000
GUARD_SAFETY_MARGIN_BYTES = 1_500_000_000
FALLBACK_CEILING_BYTES = 12_000_000_000
MIN_GUARD_BYTES = 512_000_000
LEGACY_CAP_BYTES = 6_210_000_000


def _has_proc() -> bool:
    return os.path.exists("/proc/meminfo")


def _read_text(path: str) -> str:
    with open(path, "r", encoding="ascii", errors="replace") as fh:
        return fh.read()


def meminfo() -> dict[str, int]:
    """Retourne MemTotal, MemFree, MemAvailable en octets."""
    out: dict[str, int] = {}
    if _has_proc():
        for line in _read_text("/proc/meminfo").splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0] in ("MemTotal:", "MemFree:", "MemAvailable:", "Cached:", "SwapTotal:", "SwapFree:"):
                out[parts[0][:-1]] = int(parts[1]) * 1024
        return out
    if psutil is None:
        return out
    vm = psutil.virtual_memory()
    sm = psutil.swap_memory()
    out["MemTotal"] = int(vm.total)
    out["MemFree"] = int(getattr(vm, "free", 0) or 0)
    out["MemAvailable"] = int(vm.available)
    out["Cached"] = int(getattr(vm, "cached", 0) or 0)
    out["SwapTotal"] = int(sm.total)
    out["SwapFree"] = int(sm.free)
    return out


def _status_kib(key: str) -> int:
    for line in _read_text("/proc/self/status").splitlines():
        if line.startswith(key + ":"):
            return int(line.split()[1]) * 1024
    return 0


def current_rss_bytes() -> int:
    if os.path.exists("/proc/self/status"):
        return _status_kib("VmRSS")
    if psutil is None:
        return 0
    try:
        return int(psutil.Process().memory_info().rss)
    except Exception:
        return 0


def peak_rss_bytes() -> int:
    """Pic RSS du processus depuis son démarrage (VmHWM, ou peak_wset Windows)."""
    if os.path.exists("/proc/self/status"):
        return _status_kib("VmHWM")
    if psutil is None:
        return 0
    try:
        mi = psutil.Process().memory_info()
        pk = getattr(mi, "peak_wset", None)
        return int(max(mi.rss, pk or 0))
    except Exception:
        return 0


def mem_available_bytes() -> int:
    return meminfo().get("MemAvailable", 0)


def mem_total_bytes() -> int:
    return meminfo().get("MemTotal", 0)


def dynamic_cap_bytes(total_bytes: int | None = None,
                      os_reserve_bytes: int = OS_RESERVE_BYTES,
                      fallback_ceiling_bytes: int = FALLBACK_CEILING_BYTES) -> int:
    """Plafond de secours calculé sur la RAM totale : total - réserve OS, borné."""
    if total_bytes is None:
        total_bytes = mem_total_bytes()
    if total_bytes <= 0:
        return int(LEGACY_CAP_BYTES)
    cap = min(int(total_bytes) - int(os_reserve_bytes), int(fallback_ceiling_bytes))
    return int(max(MIN_GUARD_BYTES, cap))


def dynamic_guard_bytes(total_bytes: int | None = None,
                        available_bytes: int | None = None,
                        os_reserve_bytes: int = OS_RESERVE_BYTES,
                        safety_margin_bytes: int = GUARD_SAFETY_MARGIN_BYTES,
                        fallback_ceiling_bytes: int = FALLBACK_CEILING_BYTES) -> int:
    """Seuil d'arrêt RSS sûr, calculé sur la RAM réelle disponible et totale."""
    if total_bytes is None:
        total_bytes = mem_total_bytes()
    if available_bytes is None:
        available_bytes = mem_available_bytes()
    if total_bytes <= 0 or available_bytes <= 0:
        return int(LEGACY_CAP_BYTES)
    by_total = int(total_bytes) - int(os_reserve_bytes)
    by_available = int(available_bytes) - int(safety_margin_bytes)
    guard = min(by_total, by_available, int(fallback_ceiling_bytes))
    return int(max(MIN_GUARD_BYTES, guard))


def guard_basis(total_bytes: int | None = None,
                available_bytes: int | None = None) -> dict[str, int]:
    if total_bytes is None:
        total_bytes = mem_total_bytes()
    if available_bytes is None:
        available_bytes = mem_available_bytes()
    return {
        "system_total_bytes": int(total_bytes),
        "system_available_bytes": int(available_bytes),
        "os_reserve_bytes": int(OS_RESERVE_BYTES),
        "safety_margin_bytes": int(GUARD_SAFETY_MARGIN_BYTES),
        "fallback_ceiling_bytes": int(FALLBACK_CEILING_BYTES),
        "dynamic_cap_bytes": dynamic_cap_bytes(total_bytes),
        "dynamic_guard_bytes": dynamic_guard_bytes(total_bytes, available_bytes),
    }


def _cpu_times() -> tuple[float, float]:
    """(idle, total) cumulés sur tous les cœurs."""
    if os.path.exists("/proc/stat"):
        line = _read_text("/proc/stat").splitlines()[0]
        vals = [int(x) for x in line.split()[1:]]
        idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
        return float(idle), float(sum(vals))
    if psutil is None:
        return 0.0, 0.0
    t = psutil.cpu_times()
    idle = float(t.idle) + float(getattr(t, "iowait", 0.0) or 0.0)
    return idle, float(sum(t))


class CpuMeter:
    """Pourcentage d'occupation CPU du système entre deux appels."""

    def __init__(self) -> None:
        self._idle, self._total = _cpu_times()

    def sample(self) -> float:
        idle, total = _cpu_times()
        di = max(0.0, idle - self._idle)
        dt = max(1e-9, total - self._total)
        self._idle, self._total = idle, total
        return max(0.0, min(100.0, 100.0 * (1.0 - di / dt)))


def directory_size(path: str) -> int:
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except FileNotFoundError:
                pass
    return total


@dataclass
class ResourceSampler:
    """Échantillonne RSS et RAM disponible pendant un calcul (thread séparé)."""

    interval_s: float = 0.005
    rss_peak: int = 0
    mem_available_min: int = 0
    samples: int = 0
    _stop: threading.Event = field(default_factory=threading.Event, repr=False)
    _thread: threading.Thread | None = field(default=None, repr=False)
    _started: bool = False

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.samples += 1
            try:
                rss = current_rss_bytes()
                if rss > self.rss_peak:
                    self.rss_peak = rss
                ma = mem_available_bytes()
                if self.mem_available_min == 0 or ma < self.mem_available_min:
                    self.mem_available_min = ma
            except OSError:
                pass
            self._stop.wait(self.interval_s)

    def start(self) -> None:
        self.reset()
        self.samples = 0
        self._stop.clear()
        self._started = True
        self._thread = threading.Thread(target=self._loop, name="rss-sampler", daemon=True)
        self._thread.start()

    def reset(self) -> None:
        """Remet le pic au RSS courant (le thread d'échantillonnage reste actif)."""
        self.rss_peak = current_rss_bytes()
        self.mem_available_min = mem_available_bytes()

    def stop(self) -> "ResourceSampler":
        if not self._started:
            return self
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._started = False
        rss = current_rss_bytes()
        if rss > self.rss_peak:
            self.rss_peak = rss
        ma = mem_available_bytes()
        if self.mem_available_min == 0 or ma < self.mem_available_min:
            self.mem_available_min = ma
        return self
