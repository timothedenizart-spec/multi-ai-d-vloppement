"""Mesure reelle de la machine : RAM, processus Python, coeurs."""
import json
import os
import platform
import sys
import time

import psutil


def python_processes():
    out = []
    for p in psutil.process_iter(["pid", "name", "cmdline", "memory_info", "cpu_times"]):
        try:
            name = (p.info["name"] or "").lower()
            if "python" not in name:
                continue
            mi = p.info.get("memory_info")
            out.append({
                "pid": p.info["pid"],
                "rss_bytes": int(mi.rss) if mi else None,
                "private_bytes": int(getattr(mi, "private", 0) or 0) if mi else None,
                "cmdline": " ".join(p.info.get("cmdline") or [])[:300],
            })
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return out


def snapshot():
    vm = psutil.virtual_memory()
    sm = psutil.swap_memory()
    selfp = psutil.Process()
    return {
        "timestamp": time.time(),
        "platform": platform.platform(),
        "cpu_logical": psutil.cpu_count(logical=True),
        "cpu_physical": psutil.cpu_count(logical=False),
        "ram_total_bytes": int(vm.total),
        "ram_available_bytes": int(vm.available),
        "ram_used_bytes": int(vm.used),
        "ram_percent": float(vm.percent),
        "swap_total_bytes": int(sm.total),
        "swap_used_bytes": int(sm.used),
        "self_pid": os.getpid(),
        "self_rss_bytes": int(selfp.memory_info().rss),
        "python_processes": python_processes(),
    }


if __name__ == "__main__":
    out_path = sys.argv[1] if len(sys.argv) > 1 else None
    snap = snapshot()
    text = json.dumps(snap, ensure_ascii=False, indent=1)
    if out_path:
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(text)
    print(text)
