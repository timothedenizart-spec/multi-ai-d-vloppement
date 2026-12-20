"""Mesure reelle de la memoire du processus courant (Linux /proc, repli psutil)."""
import ctypes
import os
import threading
import time

try:
    import psutil
except Exception:  # pragma: no cover
    psutil = None

if hasattr(os, "sysconf"):
    try:
        PAGE = os.sysconf("SC_PAGE_SIZE")
    except (ValueError, OSError):
        PAGE = 4096
else:
    PAGE = 4096

CEILING_BYTES = 6_210_000_000  # ancien plafond mesure (repli seulement)
GUARD_BYTES = 5_800_000_000    # ancien seuil fige (repli seulement)

# Garde memoire dynamique calculee sur la machine reelle.
OS_RESERVE_BYTES = 3_000_000_000
GUARD_SAFETY_MARGIN_BYTES = 1_500_000_000
FALLBACK_CEILING_BYTES = 12_000_000_000
MIN_GUARD_BYTES = 512_000_000


def _has_proc():
    return os.path.exists("/proc/self/status")


def _status_field(name):
    with open("/proc/self/status", "r") as f:
        for line in f:
            if line.startswith(name + ":"):
                return int(line.split()[1]) * 1024
    return 0


def rss_bytes():
    """RSS courant du processus, en octets."""
    if _has_proc():
        return _status_field("VmRSS")
    if psutil is None:
        return 0
    try:
        return int(psutil.Process().memory_info().rss)
    except Exception:
        return 0


def vmhwm_bytes():
    """Pic RSS (high water mark) du processus depuis son demarrage, en octets."""
    if _has_proc():
        return _status_field("VmHWM")
    return peak_rss_of_pid(os.getpid())


def peak_rss_of_pid(pid):
    if psutil is None:
        return 0
    try:
        mi = psutil.Process(pid).memory_info()
        pk = getattr(mi, "peak_wset", None)
        return int(max(mi.rss, pk or 0))
    except Exception:
        return 0


def rss_of_pid(pid):
    if _has_proc():
        try:
            with open(f"/proc/{pid}/status", "r") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        return int(line.split()[1]) * 1024
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            return 0
        return 0
    if psutil is None:
        return 0
    try:
        return int(psutil.Process(pid).memory_info().rss)
    except Exception:
        return 0


def free_mem_bytes():
    """RAM disponible reelle du systeme, en octets."""
    if os.path.exists("/proc/meminfo"):
        try:
            with open("/proc/meminfo", "r") as f:
                for line in f:
                    if line.startswith("MemAvailable:"):
                        return int(line.split()[1]) * 1024
        except OSError:
            pass
        return 0
    if psutil is None:
        return 0
    try:
        return int(psutil.virtual_memory().available)
    except Exception:
        return 0


def total_mem_bytes():
    if os.path.exists("/proc/meminfo"):
        try:
            with open("/proc/meminfo", "r") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        return int(line.split()[1]) * 1024
        except OSError:
            pass
        return 0
    if psutil is None:
        return 0
    try:
        return int(psutil.virtual_memory().total)
    except Exception:
        return 0


def dynamic_guard_bytes(total_bytes=None, available_bytes=None,
                        os_reserve_bytes=OS_RESERVE_BYTES,
                        safety_margin_bytes=GUARD_SAFETY_MARGIN_BYTES,
                        fallback_ceiling_bytes=FALLBACK_CEILING_BYTES):
    """Seuil d'arret RSS sur : min(total - reserve OS, disponible - marge, plafond)."""
    if total_bytes is None:
        total_bytes = total_mem_bytes()
    if available_bytes is None:
        available_bytes = free_mem_bytes()
    if total_bytes <= 0 or available_bytes <= 0:
        return int(GUARD_BYTES)
    guard = min(int(total_bytes) - int(os_reserve_bytes),
                int(available_bytes) - int(safety_margin_bytes),
                int(fallback_ceiling_bytes))
    return int(max(MIN_GUARD_BYTES, guard))


def resolve_guard_bytes(plan_guard=None, total_bytes=None, available_bytes=None,
                        os_reserve_bytes=OS_RESERVE_BYTES,
                        safety_margin_bytes=GUARD_SAFETY_MARGIN_BYTES,
                        fallback_ceiling_bytes=FALLBACK_CEILING_BYTES):
    """Garde effective : dynamique, bridable par le plan (valeur plus basse)."""
    if total_bytes is None:
        total_bytes = total_mem_bytes()
    if available_bytes is None:
        available_bytes = free_mem_bytes()
    dynamic = dynamic_guard_bytes(total_bytes, available_bytes,
                                  os_reserve_bytes, safety_margin_bytes,
                                  fallback_ceiling_bytes)
    requested = int(plan_guard) if plan_guard is not None else None
    effective = dynamic if requested is None else min(requested, dynamic)
    by_plan = requested is not None and requested <= dynamic
    return {
        "effective_bytes": int(effective),
        "dynamic_bytes": int(dynamic),
        "plan_bytes": requested,
        "source": "plan" if by_plan else "dynamic",
        "capped_by_plan": bool(requested is not None and requested < dynamic),
        "system_total_bytes": int(total_bytes),
        "system_available_bytes": int(available_bytes),
        "os_reserve_bytes": int(os_reserve_bytes),
        "safety_margin_bytes": int(safety_margin_bytes),
        "fallback_ceiling_bytes": int(fallback_ceiling_bytes),
    }


def malloc_trim():
    """Rend a l'OS la memoire libre de la glibc (utile avec torch)."""
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


class GuardThread:
    """Garde en memoire : tue le processus avant le plafond (thread daemon)."""

    def __init__(self, limit_bytes=None, interval=0.005, exit_code=42, on_trip=None):
        self.limit = int(dynamic_guard_bytes() if limit_bytes is None else limit_bytes)
        self.interval = interval
        self.exit_code = exit_code
        self.on_trip = on_trip
        self.tripped = False
        self.peak_seen = 0
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._t.start()
        return self

    def _run(self):
        while not self._stop.is_set():
            r = rss_bytes()
            if r > self.peak_seen:
                self.peak_seen = r
            if r > self.limit:
                self.tripped = True
                if self.on_trip:
                    try:
                        self.on_trip(r)
                    except Exception:
                        pass
                os._exit(self.exit_code)
            time.sleep(self.interval)

    def stop(self):
        self._stop.set()
        if self._t.is_alive():
            self._t.join(timeout=1)

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()
        return False


def touch_pages(arr):
    """Toucher chaque page pour forcer l'allocation RSS reelle."""
    n = arr.nbytes
    if n == 0:
        return
    flat = arr.view(__import__("numpy").uint8).reshape(-1)
    flat[::PAGE] = 1


def gb(n):
    return n / 1e9


def gib(n):
    return n / (1024 ** 3)


def mb(n):
    return n / 1e6
