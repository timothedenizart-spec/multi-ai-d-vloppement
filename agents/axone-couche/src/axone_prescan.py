"""Pré-scan des adresses de micro-neurones principaux touchées par les lots d'entraînement.

Les 1400 lots utilisés par un run (gelés 2801..3600 + conjoints 3601..4200, graine donnée)
sont parcourus ; seules les adresses touchées sont matérialisées dans la table compacte.
Les adresses non vues sont ignorées à l'inférence (comme activate(..., createMissing=false)
dans AXONE). Le résultat est mis en cache dans work/cache/.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch

SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
from axone_layer import AxoneBridge, AxoneConfig, _U64  # noqa: E402
from common import WORK  # noqa: E402


class _RawFeatures:
    """Vue minimale pour appeler _feature_arrays sans table."""

    def __init__(self, cfg: AxoneConfig):
        self.cfg = cfg
        cache = np.load(WORK / "assets" / "axone_cache.npz", allow_pickle=False)
        self.content = torch.from_numpy(cache["content"].astype(np.float32))
        self.token_len = torch.from_numpy(cache["token_len"].astype(np.int64))

    _feature_arrays = AxoneBridge._feature_arrays


def scan_main_addresses(seed: int, cfg: AxoneConfig, data, batches: range | None = None) -> np.ndarray:
    cache_path = WORK / "cache" / f"axone_main_addrs_s{seed}_ng{cfg.max_ngram}_bag{cfg.bag_lags}.npz"
    if cache_path.exists():
        return np.load(cache_path)["addrs"]
    from pulse.tokenizer import token_batch
    raw = _RawFeatures(cfg)
    presence = np.zeros(cfg.main_micro_capacity, dtype=bool)
    t0 = time.time()
    if batches is None:
        batches = range(2801, 4201)
    for batch in batches:
        x, _, _ = token_batch(data, 8, 128, batch, seed=seed)
        addr, _, _, _ = raw._feature_arrays(x.numpy().astype(np.int64), None)
        presence[addr] = True
    addrs = np.flatnonzero(presence).astype(np.int32)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, addrs=addrs)
    print(f"[prescan s{seed}] {addrs.size} adresses matérialisées / {cfg.main_micro_capacity} "
          f"en {time.time() - t0:.1f}s -> {cache_path.name}", flush=True)
    return addrs


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--max-ngram", type=int, default=4)
    args = ap.parse_args()
    sys.path.insert(0, str(SRC))
    from common import load_inputs
    torch.set_num_threads(1)
    _, data = load_inputs()
    for s in [int(v) for v in args.seeds.split(",")]:
        cfg = AxoneConfig(max_ngram=args.max_ngram)
        scan_main_addresses(s, cfg, data)
