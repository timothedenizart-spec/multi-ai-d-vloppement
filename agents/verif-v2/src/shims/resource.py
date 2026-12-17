"""Windows shim for the Unix-only `resource` module (verification harness only)."""
import psutil


class _Usage:
    @property
    def ru_maxrss(self):
        proc = psutil.Process()
        try:
            info = proc.memory_info()
            peak = getattr(info, "peak_wset", info.rss)
        except Exception:
            peak = 0
        # Linux reports KiB; peak_rss_gib divides by 1024**2 to get GiB.
        return int(peak / 1024)


def getrusage(who=0):
    return _Usage()


RUSAGE_SELF = 0
