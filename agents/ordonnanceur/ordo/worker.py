"""Worker : relit les payloads sur disque, exécute la fonction de calcul inchangée."""
import time
import traceback

from . import reseau

np = reseau.np


def _status():
    rss = hwm = 0
    try:
        with open("/proc/self/status", "r") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    rss = int(line.split()[1]) * 1024
                elif line.startswith("VmHWM:"):
                    hwm = int(line.split()[1]) * 1024
    except OSError:
        pass
    return rss, hwm


def worker_main(conn, dim, key):
    x = reseau.key_vector(key, dim)
    try:
        conn.send(("hello", __import__("os").getpid()))
        while True:
            try:
                msg = conn.recv()
            except EOFError:
                break
            if msg is None:
                break
            kind, batch_id, jobs = msg
            t0 = time.perf_counter()
            failed = None
            try:
                for job in jobs:
                    cnt = job["count"]
                    raw = np.fromfile(job["payload"], dtype=np.uint8)
                    wb = cnt * dim * 4
                    W = raw[:wb].view(np.float32).reshape(cnt, dim)
                    bias = raw[wb:].view(np.float32)
                    scores, sigs = reseau.compute_task(W, bias, x)
                    with open(job["result"], "wb") as f:
                        f.write(np.ascontiguousarray(scores, dtype="<f8").tobytes())
                        f.write(np.ascontiguousarray(sigs, dtype=np.uint8).tobytes())
            except Exception:
                failed = traceback.format_exc()
            elapsed = time.perf_counter() - t0
            rss, hwm = _status()
            if failed:
                conn.send(("error", batch_id, failed, rss, hwm))
            else:
                conn.send(("done", batch_id, elapsed, rss, hwm))
    finally:
        try:
            conn.close()
        except Exception:
            pass
