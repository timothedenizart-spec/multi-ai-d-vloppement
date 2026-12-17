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

GUARD_BYTES = 5_800_000_000
OOM_OBSERVED_BYTES = 6_040_000_000
CEILING_BYTES = 6_210_000_000
GUARD_MARGIN_BYTES = OOM_OBSERVED_BYTES - GUARD_BYTES
DISK_RESERVE_BYTES = 2_000_000_000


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


def _linux_vmhwm_bytes(status_path="/proc/self/status"):
    """Lit VmHWM (pic RSS, en Ko) dans /proc/self/status sous Linux."""
    with open(status_path, "r", encoding="ascii", errors="replace") as f:
        for line in f:
            if line.startswith("VmHWM:"):
                parts = line.split()
                if len(parts) >= 2:
                    return int(parts[1]) * 1024
    raise OSError("VmHWM absent")


def peak_rss_bytes():
    """Pic RSS du processus depuis son demarrage, en octets.

    Windows : peak_wset. Linux : VmHWM (/proc/self/status), puis repli sur le
    RSS courant. Le chemin Linux est teste sur un faux fichier status ; pas
    encore execute sur un vrai noyau Linux.
    """
    proc = _self_process()
    if proc is None:
        return 0
    try:
        mi = proc.memory_info()
        pk = getattr(mi, "peak_wset", None)
        if pk:
            return int(pk)
        if os.name != "nt":
            try:
                return _linux_vmhwm_bytes()
            except OSError:
                pass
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

    def __init__(self, limit_bytes=GUARD_BYTES, interval=0.005, exit_code=42):
        self.limit = int(limit_bytes)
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
