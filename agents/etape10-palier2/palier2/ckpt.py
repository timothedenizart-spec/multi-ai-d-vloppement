"""Checkpoints disque atomiques + garde-fou disque (marge 2 Go)."""
import hashlib
import json
import os

import numpy as np

from palier2.measure import DISK_RESERVE_BYTES, disk_free_bytes


class DiskGuardError(OSError):
    """Levee quand l'ecriture ferait passer le disque sous la reserve."""


def fsync_dir(path):
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def ensure_disk_space(path, needed_bytes=0, reserve_bytes=DISK_RESERVE_BYTES):
    root = path if os.path.isdir(path) else (os.path.dirname(os.path.abspath(path)) or ".")
    while root and not os.path.exists(root):
        parent = os.path.dirname(root)
        if parent == root:
            break
        root = parent
    free = disk_free_bytes(root or ".")
    needed = max(0, int(needed_bytes))
    if free < needed + int(reserve_bytes):
        raise DiskGuardError(
            "garde disque: libre=%d octets, besoin=%d, reserve=%d (%s)"
            % (free, needed, int(reserve_bytes), root)
        )
    return free


def _atomic_write(path, write_fn, estimate_bytes=0):
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    ensure_disk_space(d, estimate_bytes)
    tmp = path + ".tmp"
    try:
        write_fn(tmp)
        if disk_free_bytes(d) < DISK_RESERVE_BYTES:
            raise DiskGuardError(
                "garde disque apres ecriture: libre=%d < reserve=%d (%s)"
                % (disk_free_bytes(d), DISK_RESERVE_BYTES, d)
            )
        try:
            with open(tmp, "rb") as f:
                os.fsync(f.fileno())
        except OSError:
            pass
        os.replace(tmp, path)
    except Exception:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except OSError:
            pass
        raise
    fsync_dir(d)


def save_npy(path, arr):
    def w(tmp):
        with open(tmp, "wb") as f:
            np.save(f, arr, allow_pickle=False)
    _atomic_write(path, w, estimate_bytes=int(getattr(arr, "nbytes", 0)))
    return os.path.getsize(path)


def load_npy(path, mmap_mode=None):
    return np.load(path, mmap_mode=mmap_mode, allow_pickle=False)


def save_json(path, obj):
    def w(tmp):
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=1)
    _atomic_write(path, w)
    return os.path.getsize(path)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_bytes(path, data, estimate_bytes=None):
    def w(tmp):
        with open(tmp, "wb") as f:
            f.write(data)
    if estimate_bytes is None:
        estimate_bytes = len(data)
    _atomic_write(path, w, estimate_bytes=estimate_bytes)
    return os.path.getsize(path)


def save_torch(path, obj, estimate_bytes=0):
    import torch

    def w(tmp):
        torch.save(obj, tmp)
    _atomic_write(path, w, estimate_bytes=int(estimate_bytes) or 8_000_000)
    return os.path.getsize(path)


def load_torch(path, map_location="cpu"):
    import torch
    return torch.load(path, map_location=map_location, weights_only=False)


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def dir_bytes(path):
    total = 0
    for root, _dirs, files in os.walk(path):
        for fn in files:
            try:
                total += os.path.getsize(os.path.join(root, fn))
            except OSError:
                pass
    return total
