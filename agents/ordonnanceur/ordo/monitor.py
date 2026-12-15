"""Mesure des ressources : RSS du processus et de ses workers, RAM libre, CPU, disque."""
import os
import shutil
import time


def read_proc_status(pid):
    """Lit VmRSS / VmHWM / VmSize depuis /proc/<pid>/status (octets)."""
    try:
        with open(f"/proc/{pid}/status", "r") as f:
            txt = f.read()
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return None
    out = {}
    for line in txt.splitlines():
        if line.startswith(("VmRSS:", "VmHWM:", "VmSize:")):
            k, v = line.split(":", 1)
            out[k] = int(v.split()[0]) * 1024
    return out


def read_meminfo():
    d = {}
    with open("/proc/meminfo", "r") as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 2:
                d[parts[0].rstrip(":")] = int(parts[1]) * 1024
    return d


def _cpu_times():
    with open("/proc/stat", "r") as f:
        parts = f.readline().split()
    vals = [int(x) for x in parts[1:]]
    idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
    total = sum(vals[:8])
    return total, idle


class ResourceMonitor:
    def __init__(self, workdir):
        self.workdir = workdir
        self.nproc = os.cpu_count() or 1
        self._prev_cpu = _cpu_times()
        self._prev_t = time.monotonic()

    def sample(self, worker_pids=()):
        now = time.monotonic()
        cur_cpu = _cpu_times()
        dt = now - self._prev_t
        total_d = cur_cpu[0] - self._prev_cpu[0]
        idle_d = cur_cpu[1] - self._prev_cpu[1]
        cpu_busy = 100.0 * (1.0 - idle_d / total_d) if total_d > 0 and dt > 0 else 0.0
        self._prev_cpu = cur_cpu
        self._prev_t = now

        mem = read_meminfo()
        main = read_proc_status("self") or {}
        w_rss = 0
        w_hwm = 0
        n_w = 0
        for pid in worker_pids:
            st = read_proc_status(pid)
            if st:
                n_w += 1
                w_rss += st.get("VmRSS", 0)
                w_hwm += st.get("VmHWM", 0)
        try:
            du = shutil.disk_usage(self.workdir)
            disk_free, disk_used, disk_total = du.free, du.used, du.total
        except OSError:
            disk_free = disk_used = disk_total = 0
        return {
            "t": time.time(),
            "mono": now,
            "main_rss": main.get("VmRSS", 0),
            "main_hwm": main.get("VmHWM", 0),
            "workers_rss": w_rss,
            "workers_hwm_sum": w_hwm,
            "n_workers": n_w,
            "tree_rss": main.get("VmRSS", 0) + w_rss,
            "mem_total": mem.get("MemTotal", 0),
            "mem_free": mem.get("MemFree", 0),
            "mem_available": mem.get("MemAvailable", 0),
            "cpu_busy_pct": cpu_busy,
            "nproc": self.nproc,
            "disk_free": disk_free,
            "disk_used": disk_used,
            "disk_total": disk_total,
        }
