"""Utilitaires communs du systeme en deux phases.

Chemins, garde memoire dynamique, ecritures atomiques, chargement du socle
P.U.L.S.E. et de la reference v6, magasin de versions bit-exact avec reprise.
Aucun poids, corpus ou dump n'est copie dans le depot.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import psutil
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve()
SRC = HERE.parent
AGENT = HERE.parents[1]
BRANCH = HERE.parents[3]
WORKSPACE = HERE.parents[4]

VENDOR_SOCLE = WORKSPACE / "repo" / "agents" / "assemblage-v6" / "vendor" / "socle_e1"
ASSETS = WORKSPACE / "repo" / "agents" / "assemblage-v6" / "assets"
AXONE_WORK = WORKSPACE / "pulse-essaim-axone-couche" / "work"
AXONE_SRC = WORKSPACE / "axone-boucle" / "agents" / "axone-boucle" / "src"
SGJEPA_SRC = WORKSPACE / "sg-jepa-causal" / "agents" / "sg-jepa-causal" / "src"
CORPUS2 = WORKSPACE / "socle" / "agents" / "socle-e1" / "data" / "corpus2"
WORK_DIR = AGENT / "work"
MESURES = AGENT / "mesures"

for p in (VENDOR_SOCLE, AXONE_SRC, SGJEPA_SRC):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from pulse.langue import LangueConfig, build_model  # noqa: E402
from pulse.tokenizer import BPETokenizer, BPECharFallback, TokenizedCorpus, token_batch  # noqa: E402

LN2 = 0.6931471805599453


def garde_memoire() -> dict:
    """Garde validee : min(RAM totale - 3 Go, RAM libre - 1.5 Go, 12 Go)."""
    vm = psutil.virtual_memory()
    plafond = min(int(vm.total) - 3_000_000_000,
                  int(vm.available) - 1_500_000_000,
                  12_000_000_000)
    return {
        "ram_total_octets": int(vm.total),
        "ram_disponible_octets": int(vm.available),
        "garde_octets": int(plafond),
        "ram_total_go": round(vm.total / 1e9, 3),
        "ram_disponible_go": round(vm.available / 1e9, 3),
        "garde_go": round(plafond / 1e9, 3),
        "formule": "min(RAM totale - 3,0 Go, RAM libre - 1,5 Go, 12,0 Go)",
    }


def rss_mo() -> float:
    p = psutil.Process(os.getpid())
    mi = p.memory_info()
    peak = getattr(mi, "peak_wset", None)
    return round(max(mi.rss, peak or 0) / (1024 ** 2), 1)


def atomic_write_json(path: Path | str, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(obj, ensure_ascii=False, indent=2))
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_torch_save(path: Path | str, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    torch.save(obj, tmp)
    with tmp.open("r+b") as f:
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def state_hash(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for name, t in sorted(model.state_dict().items()):
        h.update(name.encode("utf-8"))
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def tensor_sha256(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


class VersionStore:
    """Magasin de versions avec sauvegarde atomique et rollback bit-exact."""

    def __init__(self, root: Path | str):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.journal = self.root / "versions.jsonl"

    def list(self) -> list[dict]:
        if not self.journal.exists():
            return []
        return [json.loads(l) for l in self.journal.read_text(encoding="utf-8").splitlines() if l.strip()]

    def save(self, model: torch.nn.Module, label: str, extra: dict | None = None) -> dict:
        digest = state_hash(model)
        recs = self.list()
        n = len(recs)
        path = self.root / f"v{n:04d}_{label}.pt"
        payload = {"state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                   "sha256": digest, "label": label}
        if extra:
            payload["extra"] = extra
        atomic_torch_save(path, payload)
        rec = {"version": n, "label": label, "path": str(path), "sha256": digest,
               "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
        with self.journal.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        return rec

    def rollback(self, model: torch.nn.Module, version: int | None = None) -> dict:
        versions = self.list()
        if not versions:
            raise RuntimeError("aucune version sauvegardee")
        rec = versions[version if version is not None else -1]
        payload = torch.load(rec["path"], map_location="cpu", weights_only=False)
        model.load_state_dict(payload["state_dict"], strict=True)
        got = state_hash(model)
        if got != payload["sha256"]:
            raise RuntimeError(f"rollback non bit-exact : {got} != {payload['sha256']}")
        return {**rec, "restored": True, "restored_at": time.strftime("%Y-%m-%dT%H:%M:%S")}


def load_tokenizer():
    bpe = BPETokenizer.load(ASSETS / "e10_bpe1024.json")
    return BPECharFallback.load(ASSETS / "e10_bpe1024_oov.json", bpe)


def load_corpus2():
    return TokenizedCorpus.load(AXONE_WORK / "e10_tok.pt")


def cfg_from_payload(payload: dict) -> LangueConfig:
    return LangueConfig.from_dict(payload.get("cfg", {}))


def build_reference(seed: int = 0):
    """Construit PULSE + pont v6 dense et charge ref_v6_s<seed>.pt."""
    from model_v6 import PulseRefV6
    path = AXONE_WORK / "full" / f"ref_v6_s{seed}.pt"
    if not path.exists():
        raise FileNotFoundError(f"poids introuvables : {path}")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    cfg = cfg_from_payload(payload)
    base = build_model(cfg)
    model = PulseRefV6(base, hidden=384, seed=seed)
    model.load_state_dict(payload["model"], strict=True)
    model.eval()
    return model, payload, path


def load_ref_payload(seed: int = 0) -> tuple[dict, Path]:
    path = AXONE_WORK / "full" / f"ref_v6_s{seed}.pt"
    if not path.exists():
        raise FileNotFoundError(f"poids introuvables : {path}")
    return torch.load(path, map_location="cpu", weights_only=False), path


def bpc_from_nll(nll: float, chars: int) -> float:
    return float(nll) / (max(int(chars), 1) * LN2)


def cross_entropy_sum(logits: torch.Tensor, y: torch.Tensor) -> float:
    return float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1),
                                 reduction="sum"))
