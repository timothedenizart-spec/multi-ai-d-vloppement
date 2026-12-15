"""Mesure reelle de la memoire et du disque (Linux /proc, shutil)."""
import ctypes
import os
import shutil
import threading
import time

PAGE = os.sysconf("SC_PAGE_SIZE")
CEILING_BYTES = 6_210_000_000      # plafond mesure annonce : 6,21 Go (decimal)
OOM_OBSERVED_BYTES = 6_040_000_000 # OOM noyau observe : 6,04 Go
GUARD_BYTES = 5_800_000_000        # seuil d arret de la garde : 5,80 Go
GUARD_MARGIN_BYTES = OOM_OBSERVED_BYTES - GUARD_BYTES  # marge : 240 Mo
DISK_RESERVE_BYTES = 256_000_000   # garde-fou disque : 256 Mo toujours libres


def _status_field(name):
    with open("/proc/self/status", "r") as f:
        for line in f:
            if line.startswith(name + ":"):
                return int(line.split()[1]) * 1024
    return 0


def rss_bytes():
    """RSS courant du processus, en octets."""
    return _status_field("VmRSS")


def vmhwm_bytes():
    """Pic RSS (high water mark) du processus depuis son demarrage, en octets."""
    return _status_field("VmHWM")


def rss_of_pid(pid):
    try:
        with open(f"/proc/{pid}/status", "r") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return 0
    return 0


def free_mem_bytes():
    """MemAvailable du systeme, en octets."""
    try:
        with open("/proc/meminfo", "r") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 0


def total_mem_bytes():
    with open("/proc/meminfo", "r") as f:
        for line in f:
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) * 1024
    return 0


def disk_free_bytes(path="."):
    """Espace disque libre pour le systeme de fichiers de path, en octets."""
    root = path
    while root and not os.path.exists(root):
        parent = os.path.dirname(root)
        if parent == root:
            break
        root = parent
    if not root:
        root = "."
    return shutil.disk_usage(root).free


def malloc_trim():
    """Rend a l'OS la memoire libre de la glibc (utile avec torch)."""
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


class GuardThread:
    """Garde en memoire : tue le processus avant le plafond (thread daemon)."""

    def __init__(self, limit_bytes=GUARD_BYTES, interval=0.005, exit_code=42, on_trip=None):
        self.limit = limit_bytes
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
