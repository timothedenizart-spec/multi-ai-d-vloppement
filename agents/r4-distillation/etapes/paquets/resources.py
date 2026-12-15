"""Mesures réelles des ressources Linux (/proc), sans dépendance externe."""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, field


def _read_text(path: str) -> str:
    with open(path, "r", encoding="ascii", errors="replace") as fh:
        return fh.read()


def meminfo() -> dict[str, int]:
    """Retourne MemTotal, MemFree, MemAvailable en octets."""
    out: dict[str, int] = {}
    for line in _read_text("/proc/meminfo").splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0] in ("MemTotal:", "MemFree:", "MemAvailable:", "Cached:", "SwapTotal:", "SwapFree:"):
            out[parts[0][:-1]] = int(parts[1]) * 1024
    return out


def _status_kib(key: str) -> int:
    for line in _read_text("/proc/self/status").splitlines():
        if line.startswith(key + ":"):
            return int(line.split()[1]) * 1024
    return 0


def current_rss_bytes() -> int:
    return _status_kib("VmRSS")


def peak_rss_bytes() -> int:
    """Pic RSS du processus depuis son démarrage (VmHWM)."""
    return _status_kib("VmHWM")


def mem_available_bytes() -> int:
    return meminfo().get("MemAvailable", 0)


def mem_total_bytes() -> int:
    return meminfo().get("MemTotal", 0)


def _cpu_times() -> tuple[int, int]:
    """(idle, total) en jiffies, cumulés sur tous les cœurs."""
    line = _read_text("/proc/stat").splitlines()[0]
    vals = [int(x) for x in line.split()[1:]]
    idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
    return idle, sum(vals)


class CpuMeter:
    """Pourcentage d'occupation CPU du système entre deux appels."""

    def __init__(self) -> None:
        self._idle, self._total = _cpu_times()

    def sample(self) -> float:
        idle, total = _cpu_times()
        di = max(0, idle - self._idle)
        dt = max(1, total - self._total)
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
