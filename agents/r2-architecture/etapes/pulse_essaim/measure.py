"""Mesure reelle de la memoire du processus courant (Linux /proc)."""
import ctypes
import os
import threading
import time

PAGE = os.sysconf("SC_PAGE_SIZE")
CEILING_BYTES = 6_210_000_000  # plafond mesure annonce : 6,21 Go (decimal)
GUARD_BYTES = 5_800_000_000    # seuil d arret de la garde, marge de 410 Mo
DISK_GUARD_BYTES = 1_000_000_000  # marge libre minimale sur le disque des checkpoints


def disk_free_bytes(path):
    """Espace libre du systeme de fichiers qui contient path, en octets."""
    try:
        st = os.statvfs(path)
        return st.f_bavail * st.f_frsize
    except OSError:
        return 0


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
