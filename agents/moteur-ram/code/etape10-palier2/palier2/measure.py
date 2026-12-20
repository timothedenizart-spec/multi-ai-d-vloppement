"""Mesure memoire et disque multiplateforme (Windows + Linux).

Garde memoire : 5,80 Go (5 800 000 000 octets, unites decimales du PLAN).
Marge disque : 2 Go (2 000 000 000 octets, PLAN section 6).
"""
import os
import shutil
import threading
import time

try:
    import psutil
except Exception:  # pragma: no cover
    psutil = None

GUARD_BYTES = 5_800_000_000      # ancien seuil fige (repli seulement)
OOM_OBSERVED_BYTES = 6_040_000_000
CEILING_BYTES = 6_210_000_000    # ancien plafond mesure 8 Go (repli seulement)
GUARD_MARGIN_BYTES = OOM_OBSERVED_BYTES - GUARD_BYTES
DISK_RESERVE_BYTES = 2_000_000_000

# Garde memoire dynamique calculee sur la machine reelle.
OS_RESERVE_BYTES = 3_000_000_000          # OS + autres processus
GUARD_SAFETY_MARGIN_BYTES = 1_500_000_000 # marge mesuree sous la RAM disponible
FALLBACK_CEILING_BYTES = 12_000_000_000   # plafond de secours dur
MIN_GUARD_BYTES = 512_000_000


def _self_process():
    return psutil.Process() if psutil is not None else None


def rss_bytes():
    """RSS courant du processus, en octets."""
    proc = _self_process()
    if proc is None:
        return 0
    try:
        return int(proc.memory_info().rss)
    except Exception:
        return 0


def peak_rss_bytes():
    """Pic RSS du processus depuis son demarrage, en octets."""
    proc = _self_process()
    if proc is None:
        return 0
    try:
        mi = proc.memory_info()
        pk = getattr(mi, "peak_wset", None)
        if pk:
            return int(pk)
        return int(mi.rss)
    except Exception:
        return 0


def rss_of_pid(pid):
    if psutil is None:
        return 0
    try:
        return int(psutil.Process(pid).memory_info().rss)
    except Exception:
        return 0


def peak_rss_of_pid(pid):
    if psutil is None:
        return 0
    try:
        mi = psutil.Process(pid).memory_info()
        pk = getattr(mi, "peak_wset", None)
        return int(max(mi.rss, pk or 0))
    except Exception:
        return 0


def free_mem_bytes():
    if psutil is None:
        return 0
    try:
        return int(psutil.virtual_memory().available)
    except Exception:
        return 0


def total_mem_bytes():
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
    """Seuil RSS sur : min(total - reserve OS, disponible - marge, plafond)."""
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


def disk_free_bytes(path="."):
    root = os.path.abspath(path or ".")
    while root and not os.path.exists(root):
        parent = os.path.dirname(root)
        if parent == root:
            break
        root = parent
    return int(shutil.disk_usage(root or ".").free)


def malloc_trim():
    return None


class GuardThread:
    """Tue le processus (code 42) avant la garde de 5,80 Go."""

    def __init__(self, limit_bytes=None, interval=0.005, exit_code=42):
        self.limit = int(dynamic_guard_bytes() if limit_bytes is None else limit_bytes)
        self.interval = float(interval)
        self.exit_code = int(exit_code)
        self.tripped = False
        self.peak_seen = 0
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._t.start()
        return self

    def _run(self):
        proc = _self_process()
        while not self._stop.is_set():
            try:
                rss = int(proc.memory_info().rss) if proc is not None else 0
            except Exception:
                rss = 0
            if rss > self.peak_seen:
                self.peak_seen = rss
            if rss > self.limit:
                self.tripped = True
                os._exit(self.exit_code)
            time.sleep(self.interval)

    def stop(self):
        self._stop.set()
        if self._t.is_alive():
            self._t.join(timeout=1.0)

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()
        return False


def mb(n):
    return n / 1e6


def gb(n):
    return n / 1e9
