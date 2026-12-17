"""Mesures réelles des ressources sous Windows, même API que ``resources.py``.

Le module historique ``agents/paquets-calcul/resources.py`` lit ``/proc`` : il ne
fonctionne pas sous Windows. Ce module fournit les mêmes fonctions avec les API
Win32 natives (``GetProcessMemoryInfo``, ``GlobalMemoryStatusEx``,
``GetSystemTimes``), sans thread d'échantillonnage pour le pic RSS puisque
``PeakWorkingSetSize`` est déjà le pic exact tenu par l'OS.

Repli automatique sur ``psutil`` si les appels Win32 échouent.
"""
from __future__ import annotations

import ctypes
import os
import sys
import threading
import time
from dataclasses import dataclass, field

_IS_WIN = sys.platform.startswith("win")

# --------------------------------------------------------------------------- #
# Win32 (ctypes)
# --------------------------------------------------------------------------- #
if _IS_WIN:
    from ctypes import wintypes

    class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    class _PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
            ("PrivateUsage", ctypes.c_size_t),
        ]

    class _MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", wintypes.DWORD),
            ("dwMemoryLoad", wintypes.DWORD),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    class _FILETIME(ctypes.Structure):
        _fields_ = [("dwLowDateTime", wintypes.DWORD), ("dwHighDateTime", wintypes.DWORD)]

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _psapi = ctypes.WinDLL("psapi", use_last_error=True)
    try:
        _get_mem = _psapi.GetProcessMemoryInfo
        _get_mem.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
        _get_mem.restype = wintypes.BOOL
    except AttributeError:
        _get_mem = _k32.K32GetProcessMemoryInfo
        _get_mem.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
        _get_mem.restype = wintypes.BOOL
    _self_handle = _k32.GetCurrentProcess
    _self_handle.restype = wintypes.HANDLE
    _global_mem = _k32.GlobalMemoryStatusEx
    _global_mem.argtypes = [ctypes.POINTER(_MEMORYSTATUSEX)]
    _global_mem.restype = wintypes.BOOL
    _get_times = _k32.GetSystemTimes
    _get_times.argtypes = [ctypes.POINTER(_FILETIME), ctypes.POINTER(_FILETIME), ctypes.POINTER(_FILETIME)]
    _get_times.restype = wintypes.BOOL
    _HANDLE = _self_handle()

    def _win_mem() -> tuple[int, int]:
        m = _PROCESS_MEMORY_COUNTERS_EX()
        m.cb = ctypes.sizeof(m)
        if not _get_mem(_HANDLE, ctypes.byref(m), m.cb):
            raise OSError(ctypes.get_last_error(), "GetProcessMemoryInfo")
        return int(m.WorkingSetSize), int(m.PeakWorkingSetSize)

    def _win_sys_mem() -> tuple[int, int]:
        s = _MEMORYSTATUSEX()
        s.dwLength = ctypes.sizeof(s)
        if not _global_mem(ctypes.byref(s)):
            raise OSError(ctypes.get_last_error(), "GlobalMemoryStatusEx")
        return int(s.ullTotalPhys), int(s.ullAvailPhys)

    def _ft_val(ft: _FILETIME) -> int:
        return (int(ft.dwHighDateTime) << 32) | int(ft.dwLowDateTime)

    def _win_cpu_times() -> tuple[int, int]:
        """(idle, total) en unités 100 ns, cumulés sur tous les cœurs."""
        idle = _FILETIME()
        kernel = _FILETIME()
        user = _FILETIME()
        if not _get_times(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
            raise OSError(ctypes.get_last_error(), "GetSystemTimes")
        i = _ft_val(idle)
        # Le temps kernel inclut le temps idle.
        k = _ft_val(kernel)
        u = _ft_val(user)
        return i, k + u

    _HAS_WIN = True
else:  # pragma: no cover - Linux
    _HAS_WIN = False


# --------------------------------------------------------------------------- #
# Repli psutil
# --------------------------------------------------------------------------- #
_ps_proc = None
try:
    import psutil  # type: ignore

    _ps_proc = psutil.Process(os.getpid())
except Exception:  # pragma: no cover
    psutil = None  # type: ignore


def _psutil_mem() -> tuple[int, int]:
    if _ps_proc is None:
        raise RuntimeError("ni Win32 ni psutil disponibles")
    mi = _ps_proc.memory_info()
    rss = int(mi.rss)
    peak = int(getattr(mi, "peak_wset", 0) or 0)
    return rss, max(peak, rss)


def _psutil_sys_mem() -> tuple[int, int]:
    vm = psutil.virtual_memory()
    return int(vm.total), int(vm.available)


def current_rss_bytes() -> int:
    if _HAS_WIN:
        try:
            return _win_mem()[0]
        except OSError:
            pass
    return _psutil_mem()[0]


def linux_vmhwm_bytes(status_path: str = "/proc/self/status") -> int:
    """Lit VmHWM (pic RSS, en Ko) dans /proc/self/status sous Linux."""
    with open(status_path, "r", encoding="ascii", errors="replace") as f:
        for line in f:
            if line.startswith("VmHWM:"):
                parts = line.split()
                if len(parts) >= 2:
                    return int(parts[1]) * 1024
    raise OSError("VmHWM absent de /proc/self/status")


def peak_rss_bytes() -> int:
    """Pic RSS du processus depuis son démarrage.

    Windows : PeakWorkingSetSize. Linux : VmHWM (/proc/self/status), puis
    psutil ; repli final sur le RSS courant. Le chemin Linux est relu et testé
    sur un faux fichier status ici (Windows), pas encore exécuté sur un vrai
    noyau Linux.
    """
    if _HAS_WIN:
        try:
            return _win_mem()[1]
        except OSError:
            pass
    if not _HAS_WIN:
        try:
            return linux_vmhwm_bytes()
        except OSError:
            pass
    return _psutil_mem()[1]


def mem_info() -> tuple[int, int]:
    """(total, disponible) en octets pour la RAM système."""
    if _HAS_WIN:
        try:
            return _win_sys_mem()
        except OSError:
            pass
    return _psutil_sys_mem()


def mem_available_bytes() -> int:
    return mem_info()[1]


def mem_total_bytes() -> int:
    return mem_info()[0]


def _cpu_times() -> tuple[int, int]:
    if _HAS_WIN:
        try:
            return _win_cpu_times()
        except OSError:
            pass
    if psutil is not None:
        vals = psutil.cpu_times()
        idle = float(vals.idle) + float(getattr(vals, "interrupt", 0.0) or 0.0)
        total = float(sum(vals))
        # psutil retourne des secondes ; on garde une unité cohérente.
        return int(idle * 1e7), int(total * 1e7)
    return (0, 1)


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

    interval_s: float = 0.01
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

    def start(self) -> "ResourceSampler":
        self.reset()
        self.samples = 0
        self._stop.clear()
        self._started = True
        self._thread = threading.Thread(target=self._loop, name="rss-sampler-nt", daemon=True)
        self._thread.start()
        return self

    def reset(self) -> None:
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


def lower_priority() -> bool:
    """Passe le processus courant sous la priorité normale (PC partagé)."""
    try:
        if _HAS_WIN:
            # BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
            if _k32.SetPriorityClass(_HANDLE, 0x00004000):
                return True
        elif psutil is not None:
            psutil.Process().nice(5)
            return True
    except Exception:
        pass
    return False
