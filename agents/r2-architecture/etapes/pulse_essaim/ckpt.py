"""Checkpoints sur disque : ecriture atomique + fsync, formats .npy/.pt/.json/.bin."""
import hashlib
import json
import os
import time

import numpy as np
from pulse_essaim.measure import DISK_GUARD_BYTES, disk_free_bytes

_disk_reserve = DISK_GUARD_BYTES


class DiskGuardError(RuntimeError):
    """Arret propre quand l'espace disque libre passe sous la reserve."""


def set_disk_guard(nbytes):
    global _disk_reserve
    _disk_reserve = int(nbytes)


def fsync_dir(path):
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def _atomic_write(path, write_fn):
    d = os.path.dirname(path)
    os.makedirs(d, exist_ok=True)
    if disk_free_bytes(d) < _disk_reserve:
        raise DiskGuardError(f"disque libre {disk_free_bytes(d)} < reserve {_disk_reserve}")
    tmp = path + ".tmp"
    try:
        write_fn(tmp)
        with open(tmp, "rb") as f:
            os.fsync(f.fileno())
        if disk_free_bytes(d) < _disk_reserve:
            raise DiskGuardError(f"disque libre apres ecriture {disk_free_bytes(d)} < reserve {_disk_reserve}")
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise
    os.replace(tmp, path)
    fsync_dir(d)


def save_npy(path, arr):
    def w(tmp):
        with open(tmp, "wb") as f:
            np.save(f, arr, allow_pickle=False)
    _atomic_write(path, w)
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


def save_bytes(path, data):
    def w(tmp):
        with open(tmp, "wb") as f:
            f.write(data)
    _atomic_write(path, w)
    return os.path.getsize(path)


def save_torch(path, obj):
    import torch

    def w(tmp):
        torch.save(obj, tmp)
    _atomic_write(path, w)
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


def now():
    return time.time()
