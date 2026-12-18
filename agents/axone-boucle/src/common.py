"""Chemins et utilitaires communs du chantier boucle AXONE (socle P.U.L.S.E. v6).

Chemins :
  ROOT       = agents/axone-boucle (code, assets, vendor, mesures)
  WORKSPACE  = racine du dossier de travail local
  WORK       = workspace/axone-boucle-work (versions, journaux, runs)
  AXONE_WORK = workspace/pulse-essaim-axone-couche/work (corpus, poids v6)
  AXONE_REF  = agents/axone-couche/axone_ref (corpus.ts, source des reponses predefinies)
"""
from __future__ import annotations

import csv
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = Path(__file__).resolve().parents[4]
WORK = WORKSPACE / "axone-boucle-work"
AXONE_WORK = WORKSPACE / "pulse-essaim-axone-couche" / "work"
AXONE_REF = ROOT.parent / "axone-couche" / "axone_ref"
VENDOR = ROOT / "vendor" / "socle_e1"
if str(VENDOR) not in sys.path:
    sys.path.insert(0, str(VENDOR))

LN2 = math.log(2.0)
SEQ_LEN = 128


def ensure_dirs() -> None:
    for sub in ("versions", "runs", "logs"):
        (WORK / sub).mkdir(parents=True, exist_ok=True)


def save_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def load_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_tokenizer():
    from pulse.tokenizer import BPETokenizer, BPECharFallback
    bpe = BPETokenizer.load(ROOT / "assets" / "e10_bpe1024.json")
    return BPECharFallback.load(ROOT / "assets" / "e10_bpe1024_oov.json", bpe)


def load_val_corpus():
    from pulse.tokenizer import TokenizedCorpus
    return TokenizedCorpus.load(AXONE_WORK / "e10_tok.pt")


def load_bench_rows() -> dict:
    def rows(p: Path):
        return list(csv.DictReader(p.open(encoding="utf-8")))
    return {
        "test40": rows(ROOT / "assets" / "e10_test_phrases.csv"),
        "test_large": rows(ROOT / "assets" / "test_large_v3.csv"),
        "test_ext": rows(AXONE_WORK / "test_ext_v6.csv"),
    }


def make_cfg(seed: int, *, max_steps: int = 2800):
    from pulse.langue import LangueConfig
    return LangueConfig(
        d_model=48, n_heads=2, n_subspaces=2, tie_output=True,
        adapter_hidden=4842, vocab_size=1024, tokenizer="bpe1024_oov",
        seq_len=128, batch_size=8, lr=3e-3, weight_decay=0.01, grad_clip=1.0,
        seed=int(seed), max_steps=int(max_steps), max_seconds=1e9,
        eval_every=500, checkpoint_every=500, val_seq_len=128, val_batches=64,
    )


def load_v6_model(seed: int = 0, weights: str = "ref_v6"):
    """Charge le modele de reference v6 (d) : socle + pont MLP dense 384.

    Poids lus dans AXONE_WORK/full/<weights>_s<seed>.pt (jamais commites).
    """
    from pulse.langue import build_model
    from model_v6 import PulseRefV6
    path = AXONE_WORK / "full" / f"{weights}_s{seed}.pt"
    if not path.exists():
        raise FileNotFoundError(f"poids introuvables : {path}")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    base = build_model(make_cfg(seed, max_steps=2800))
    model = PulseRefV6(base, hidden=384, seed=seed)
    model.load_state_dict(payload["model"], strict=True)
    model.eval()
    return model


def forward_logits(model, x: torch.Tensor, **kw) -> torch.Tensor:
    out = model(x, **kw) if kw else model(x)
    return out["logits"] if isinstance(out, dict) else out


LIAISON_PREFIXES = ("latent.", "feedback.")


def sanitize_for_socle(text: str) -> str:
    """Normalisation avant encodage par le tokenizer du socle (alphabet 33 caracteres).

    Retire les accents (NFKD + ASCII), passe en minuscules, remplace tout caractere
    hors alphabet (a-z, espace, . , ! ? ' et retour ligne) par un espace, puis
    reduit les espaces multiples.
    """
    import re
    import unicodedata
    t = (text or "").replace("œ", "oe").replace("Œ", "oe").replace("æ", "ae").replace("Æ", "ae")
    t = unicodedata.normalize("NFKD", t)
    t = "".join(ch for ch in t if not unicodedata.combining(ch))
    t = t.encode("ascii", "ignore").decode("ascii").lower()
    t = re.sub(r"[^a-z.,!?'\n ]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def encode_socle(tok, text: str) -> tuple[list[int], list[int]]:
    """Encode toujours un texte normalise pour le tokenizer du socle."""
    return tok.encode_with_lengths(sanitize_for_socle(text))


def load_boucle_model(seed: int = 0):
    """Reference v6 (d) enveloppee dans PulseAxoneBoucle (couches de liaison a zero).

    Les poids v6 ne contiennent pas les cles des couches de liaison (latent.*,
    feedback.*) : elles restent a leur initialisation (portes a zero). Tout autre
    cle manquante ou inattendue leve une erreur explicite.
    """
    from pulse.langue import build_model
    from couches import PulseAxoneBoucle
    path = AXONE_WORK / "full" / f"ref_v6_s{seed}.pt"
    if not path.exists():
        raise FileNotFoundError(f"poids introuvables : {path}")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    base = build_model(make_cfg(seed, max_steps=2800))
    model = PulseAxoneBoucle(base, d_model=48, with_v6_bridge=True)
    sd = {}
    for k, v in payload["model"].items():
        sd[("v6." + k[4:]) if k.startswith("mlp.") else k] = v
    missing, unexpected = model.load_state_dict(sd, strict=False)
    missing_non_liaison = [k for k in missing if not k.startswith(LIAISON_PREFIXES)]
    if missing_non_liaison or unexpected:
        raise RuntimeError(
            f"chargement des poids v6 invalide : cles manquantes hors liaison="
            f"{missing_non_liaison!r} ; cles inattendues={list(unexpected)!r}")
    model.liaison_keys_kept_at_init = list(missing)
    model.eval()
    return model


@torch.no_grad()
def evaluate_val_batched(model, data, seq_len: int = 128, max_windows: int | None = None,
                         batch_size: int = 32) -> dict:
    model.eval()
    ids, lens = data.val_ids, data.val_lens
    n_windows = ids.numel() // (seq_len + 1)
    count = n_windows if max_windows is None else min(int(max_windows), n_windows)
    starts = [int(i * n_windows / count) * (seq_len + 1) for i in range(count)]
    xs = torch.stack([ids[s:s + seq_len] for s in starts])
    ys = torch.stack([ids[s + 1:s + seq_len + 1] for s in starts])
    yls = torch.stack([lens[s + 1:s + seq_len + 1] for s in starts])
    total_nll = total_tokens = total_chars = correct = 0
    t0 = time.time()
    for i in range(0, count, batch_size):
        x, y, yl = xs[i:i + batch_size], ys[i:i + batch_size], yls[i:i + batch_size]
        logits = forward_logits(model, x)
        nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="sum")
        total_nll += float(nll)
        total_tokens += int(y.numel())
        total_chars += int(yl.sum())
        correct += int((logits.argmax(dim=-1) == y).sum())
    model.train()
    return {
        "val_loss": total_nll / max(total_tokens, 1),
        "val_bpc": total_nll / (total_chars * LN2),
        "val_top1": correct / max(total_tokens, 1),
        "val_tokens": total_tokens, "val_chars": total_chars,
        "windows": count, "seconds": time.time() - t0,
    }


@torch.no_grad()
def evaluate_phrases_batched(model, tok, rows: list[dict], batch_size: int = 16) -> dict:
    model.eval()
    items = []
    for row in rows:
        ids, lens = tok.encode_with_lengths(row["text"])
        items.append((ids[:-1], ids[1:], lens[1:]))
    items.sort(key=lambda z: len(z[0]))
    total_nll = total_chars = total_tokens = correct = 0
    for i in range(0, len(items), batch_size):
        chunk = items[i:i + batch_size]
        maxlen = max(len(x) for x, _, _ in chunk)
        xs, ys, yls = [], [], []
        for x, y, yl in chunk:
            pad = maxlen - len(x)
            xs.append(x + [0] * pad)
            ys.append(y + [0] * pad)
            yls.append(yl + [0] * pad)
        x = torch.tensor(xs, dtype=torch.long)
        y = torch.tensor(ys, dtype=torch.long)
        yl = torch.tensor(yls, dtype=torch.long)
        logits = forward_logits(model, x)
        logp = F.log_softmax(logits, dim=-1)
        nll_tok = -logp.gather(-1, y.unsqueeze(-1)).squeeze(-1)
        real = yl > 0
        total_nll += float((nll_tok * real).sum())
        total_tokens += int(real.sum())
        total_chars += int(yl.sum())
        correct += int(((logits.argmax(dim=-1) == y) & real).sum())
    model.train()
    return {
        "test_bpc": total_nll / (total_chars * LN2),
        "test_nll": total_nll, "test_chars": total_chars,
        "test_tokens": total_tokens, "test_phrases": len(rows),
        "test_top1": correct / max(total_tokens, 1),
    }


def retention_report(model, tok, data, benches: dict | None = None) -> dict:
    """Retention sur les bancs v6 : val_full, test40, test large, test externe."""
    benches = benches or load_bench_rows()
    val = evaluate_val_batched(model, data, 128, max_windows=None, batch_size=32)
    out = {"val_bpc_full": val["val_bpc"], "val_top1_full": val["val_top1"]}
    for key, rows in benches.items():
        r = evaluate_phrases_batched(model, tok, rows, batch_size=16)
        out[f"{key}_bpc"] = r["test_bpc"]
        out[f"{key}_top1"] = r["test_top1"]
    return out
