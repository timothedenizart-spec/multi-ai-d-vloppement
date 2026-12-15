"""Utilitaires communs aux etapes du reseau 350 couches."""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np


def code_dir() -> Path:
    # etapes_reseau/common.py -> etapes/etapes_reseau -> reseau-350-couches -> code/
    return Path(__file__).resolve().parents[2] / "code"


def add_code_path() -> None:
    p = str(code_dir())
    if p not in sys.path:
        sys.path.insert(0, p)


def src_config(state_dir: str):
    """Importe src.config avec C.STATE pointe sur l'etat fourni (lecture seule)."""
    add_code_path()
    from src import config as C

    C.STATE = state_dir
    return C


def load_net(state_dir: str, mode: str = "r"):
    C = src_config(state_dir)
    from src.network import Net

    return C, Net(mode=mode)


def mem_field(name: str) -> int:
    try:
        with open("/proc/self/status", "r") as fh:
            for line in fh:
                if line.startswith(name + ":"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 0


def hwm_bytes() -> int:
    return mem_field("VmHWM")


def rss_bytes() -> int:
    return mem_field("VmRSS")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_array(arr: np.ndarray) -> str:
    return sha256_bytes(np.ascontiguousarray(arr).tobytes())


def save_npz_atomic(path: str, **arrays) -> int:
    """Ecrit un .npz de facon atomique (tmp + fsync + rename), sans ajouter .npz au tmp."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        np.savez(fh, **arrays)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    return os.path.getsize(path)


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def write_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=1)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def timer():
    return time.perf_counter()


def probe_arrays(state_dir: str, task: int, split: str, n: int, seed: int):
    """Meme tirage que src.selection.probe_batch, en ne lisant que les 2 tableaux utiles.

    np.load sur un .npz est paresseux : chaque tableau est decompresse a la demande.
    Les valeurs et l'indice aleatoire sont identiques a probe_batch(data, ...).
    """
    C = src_config(state_dir)
    name = C.TASK_NAMES[task]
    with np.load(os.path.join(state_dir, "datasets.npz"), allow_pickle=False) as z:
        x = z[f"{name}_{split}_x"]
        y = z[f"{name}_{split}_y"]
    rng = np.random.default_rng(C.SEED + seed + task)
    idx = rng.choice(x.shape[0], size=min(n, x.shape[0]), replace=False)
    return (np.ascontiguousarray(x[idx], dtype=np.float32),
            np.ascontiguousarray(y[idx]))
