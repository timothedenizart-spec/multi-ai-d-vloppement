"""Donnees SG-JEPA : banc logique (sha256 verifie), mots/splits, lots reels."""
from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from common import ROOT, load_json, save_json
from actions import (
    ACTION_ID, ID_IDENTITE, N_ACTIONS, N_GRAV, condition_vector,
    action_for_row, gravity_vector,
)

BENCH_SHA256 = "61e0f5e7eb67bc958043e0ccf561f0a37a92318cb761ef005d32a1e48547581a"
BENCH_PATH = ROOT / "assets" / "banc_logique_mots.csv"
SPLITS_PATH = ROOT / "assets" / "splits_gravite.json"
_WORD_RE = re.compile(r"[a-z]+")

DEFAULT_GRAVITY = [0.0] * N_GRAV
DEFAULT_GRAVITY[0] = 1.0                     # relation genre
DEFAULT_GRAVITY[8 + 7] = 1.0                 # famille autres
DEFAULT_GRAVITY[16 + 0] = 1.0                # registre courant
DEFAULT_GRAVITY[20 + 1] = 1.0                # schema svo


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_bench(verify: bool = True) -> list[dict]:
    got = sha256_file(BENCH_PATH)
    if verify and got != BENCH_SHA256:
        raise RuntimeError(f"banc_logique_mots.csv sha256 {got} != {BENCH_SHA256}")
    return list(csv.DictReader(BENCH_PATH.open(encoding="utf-8")))


def _build_splits(rows: list[dict]) -> dict:
    g1, g2, g3 = [], [], []
    for r in rows:
        rid = int(r["id"])
        grav = r["gravite"]
        if grav in ("antonymie", "synonymie", "categorie"):
            g1.append(rid)
        elif r["famille"] == "nature":
            g2.append(rid)
        elif r["tache"] == "ordre" and r["etiquette"] == "altere":
            g3.append(rid)
    test = set(g1) | set(g2) | set(g3)
    train = [int(r["id"]) for r in rows if int(r["id"]) not in test]
    return {
        "regle": {
            "G1": "relations inedites : antonymie, synonymie, categorie_semantique",
            "G2": "famille de mots inedite : nature",
            "G3": "schema de phrase inedit : ordre altere (OSV/VSO)",
            "priorite": "G1 puis G2 puis G3, ensembles disjoints ; train = reste",
        },
        "G1_test_ids": sorted(g1),
        "G2_test_ids": sorted(g2),
        "G3_test_ids": sorted(g3),
        "train_ids": sorted(train),
        "compteurs": {
            "G1": len(g1), "G2": len(g2), "G3": len(g3), "train": len(train),
            "total": len(rows),
        },
    }


def ensure_splits(rows: list[dict] | None = None, write: bool = True) -> dict:
    if rows is None:
        rows = load_bench()
    splits = _build_splits(rows)
    ids_all = {int(r["id"]) for r in rows}
    test = set(splits["G1_test_ids"]) | set(splits["G2_test_ids"]) | set(splits["G3_test_ids"])
    assert not (test & set(splits["train_ids"])), "fuite split train/test"
    assert len(test | set(splits["train_ids"])) == len(ids_all)
    if write:
        SPLITS_PATH.parent.mkdir(parents=True, exist_ok=True)
        save_json(SPLITS_PATH, splits)
    return splits


def load_splits() -> dict:
    if not SPLITS_PATH.exists():
        return ensure_splits()
    splits = load_json(SPLITS_PATH)
    train = set(map(int, splits["train_ids"]))
    test = set()
    for key in ("G1_test_ids", "G2_test_ids", "G3_test_ids"):
        test |= set(map(int, splits[key]))
    if train & test:
        raise RuntimeError("fuite : identifiants de test presents dans train_ids")
    return splits


# --------------------------------------------------------------------------- #
# Decoupage en mots a partir des tokens BPE
# --------------------------------------------------------------------------- #
def decode_with_token_spans(ids, tok):
    ids = [int(v) for v in ids]
    text = tok.decode(ids)
    lens = list(tok.char_lengths(ids))
    if sum(lens) != len(text):
        # Repli exact : encode_with_lengths sur le texte decode.
        ids2, lens2 = tok.encode_with_lengths(text)
        lens = lens2
    spans = []
    pos = 0
    for ln in lens:
        spans.append((pos, pos + int(ln)))
        pos += int(ln)
    return text, spans


def word_token_index(ids, tok) -> list[tuple[int, int, str]]:
    """Retourne (debut_token, fin_token_exclu, mot) pour chaque mot [a-z]+."""
    text, spans = decode_with_token_spans(ids, tok)
    words = [(m.start(), m.end(), m.group(0)) for m in _WORD_RE.finditer(text)]
    out = []
    ti = 0
    for ws, we, w in words:
        first = last = None
        while ti < len(spans) and spans[ti][1] <= ws:
            ti += 1
        j = ti
        while j < len(spans) and spans[j][0] < we:
            if spans[j][1] > ws and spans[j][0] < we:
                if first is None:
                    first = j
                last = j + 1
            j += 1
        if first is not None:
            out.append((first, last, w))
    return out


def word_index_batch(x: torch.Tensor, tok) -> tuple[torch.Tensor, int]:
    """x : (B,L) ids -> word_index (B,L) avec -1 hors mot, ids 0..W-1 par ligne."""
    b, length = x.shape
    rows = []
    max_w = 0
    for bi in range(b):
        groups = word_token_index(x[bi].tolist(), tok)
        wi = [-1] * length
        for wid, (s, e, _) in enumerate(groups):
            for j in range(s, min(e, length)):
                wi[j] = wid
        rows.append(wi)
        max_w = max(max_w, len(groups))
    max_w = max(max_w, 1)
    out = torch.full((b, length), -1, dtype=torch.long)
    for bi, wi in enumerate(rows):
        out[bi] = torch.tensor(wi, dtype=torch.long)
    return out, max_w


def pool_word_tensor(h: torch.Tensor, word_index: torch.Tensor, n_words: int):
    """Moyenne de h (B,L,D) sur les tokens de chaque mot -> s (B,W,D), valid (B,W)."""
    b, length, d = h.shape
    idx = word_index.clamp(min=0)
    mask = (word_index >= 0).to(h.dtype)
    wsum = torch.zeros(b, n_words, d, dtype=h.dtype, device=h.device)
    wsum.scatter_add_(1, idx.unsqueeze(-1).expand(b, length, d),
                      h * mask.unsqueeze(-1))
    cnt = torch.zeros(b, n_words, dtype=h.dtype, device=h.device)
    cnt.scatter_add_(1, idx, mask)
    s = wsum / cnt.clamp(min=1.0).unsqueeze(-1)
    return s, cnt > 0, cnt


def pool_phrase_mean(h_pre: torch.Tensor, ids_batch: torch.Tensor, tok) -> torch.Tensor:
    """Moyenne des h_pre des tokens de mots (un vecteur par phrase)."""
    wi, nw = word_index_batch(ids_batch, tok)
    s, valid, _ = pool_word_tensor(h_pre, wi, nw)
    mask = valid.to(s.dtype).unsqueeze(-1)
    return (s * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)


# --------------------------------------------------------------------------- #
# Banc logique : paires source -> cible
# --------------------------------------------------------------------------- #
_RE_TRANSF = re.compile(r"le mot ([a-z]+) se transforme")
_RE_ANALO = re.compile(r"ce que ([a-z]+) est a \?")


def source_target_text(row: dict) -> tuple[str | None, str | None]:
    tache = row["tache"]
    if tache == "transformation":
        m = _RE_TRANSF.search(row["texte"])
        return (m.group(1) if m else row["texte"]), row["cible"]
    if tache == "analogie":
        m = _RE_ANALO.search(row["texte"])
        return (m.group(1) if m else row["texte"]), row["cible"]
    if tache == "categorie":
        return row["texte"], row["texte"]
    if tache in ("temps", "negation"):
        return row["texte"], row["cible"]
    if tache == "ordre":
        return row["texte"], None
    return None, None


def encode_text(tok, text: str) -> tuple[list[int], list[int]]:
    ids, lens = tok.encode_with_lengths(text)
    return list(ids), list(lens)


def pad_token_lists(seqs: list[list[int]], pad_id: int = 0) -> torch.Tensor:
    maxlen = max(len(s) for s in seqs)
    out = torch.full((len(seqs), maxlen), pad_id, dtype=torch.long)
    for i, s in enumerate(seqs):
        out[i, :len(s)] = torch.tensor(s, dtype=torch.long)
    return out


class BankCache:
    """Cache les encodages BPE du banc, source et cible (sans corpus commite)."""

    def __init__(self, tok, rows: list[dict] | None = None):
        self.tok = tok
        self.rows = rows if rows is not None else load_bench()
        self.by_id = {int(r["id"]): r for r in self.rows}
        self.src_ids, self.src_lens, self.tgt_ids, self.tgt_lens = {}, {}, {}, {}
        self.cond = {}
        self.pair_ids = []
        for r in self.rows:
            rid = int(r["id"])
            s, t = source_target_text(r)
            self.cond[rid] = condition_vector(action_for_row(r), gravity_vector(r))
            if s is not None:
                self.src_ids[rid], self.src_lens[rid] = encode_text(tok, s)
            if t is not None:
                self.tgt_ids[rid], self.tgt_lens[rid] = encode_text(tok, t)
            if s is not None and t is not None:
                self.pair_ids.append(rid)

    def make_cond_tensor(self, ids: list[int]) -> torch.Tensor:
        return torch.tensor([self.cond[i] for i in ids], dtype=torch.float32)


def bank_source_latents(base, cache: BankCache, row_ids: list[int], grad: bool = True):
    x_src = pad_token_lists([cache.src_ids[i] for i in row_ids])
    if grad:
        h_src = base.emb(x_src)
        h_src = h_src + base.memory(h_src)
    else:
        with torch.no_grad():
            h_src = base.emb(x_src)
            h_src = h_src + base.memory(h_src)
    return pool_phrase_mean(h_src, x_src, cache.tok)


def bank_latents(base, cache: BankCache, row_ids: list[int], word_encoder=None,
                 grad: bool = True):
    """Calcule s_src, s_tgt pour des lignes du banc (h_pre apres emb+memory)."""
    x_src = pad_token_lists([cache.src_ids[i] for i in row_ids])
    x_tgt = pad_token_lists([cache.tgt_ids[i] for i in row_ids])
    if grad:
        h_src = base.emb(x_src)
        h_src = h_src + base.memory(h_src)
        h_tgt = base.emb(x_tgt)
        h_tgt = h_tgt + base.memory(h_tgt)
    else:
        with torch.no_grad():
            h_src = base.emb(x_src)
            h_src = h_src + base.memory(h_src)
            h_tgt = base.emb(x_tgt)
            h_tgt = h_tgt + base.memory(h_tgt)
    s_src = pool_phrase_mean(h_src, x_src, cache.tok)
    s_tgt = pool_phrase_mean(h_tgt, x_tgt, cache.tok)
    return s_src, s_tgt


# --------------------------------------------------------------------------- #
# Verification d'etancheite independante (8-grammes tokens BPE)
# --------------------------------------------------------------------------- #
BASE_HASH = np.uint64(0x9E3779B185EBCA87)


def _rolling(arr: np.ndarray, n: int) -> np.ndarray:
    if len(arr) < n:
        return np.zeros(0, dtype=np.uint64)
    L = len(arr) - n + 1
    out = np.zeros(L, dtype=np.uint64)
    mult = np.uint64(1)
    with np.errstate(over="ignore"):
        for k in range(n):
            out += arr[k:k + L].astype(np.uint64) * mult
            mult = mult * BASE_HASH
    return out


def _hits(ref_sorted: np.ndarray, h: np.ndarray) -> bool:
    if len(ref_sorted) == 0 or len(h) == 0:
        return False
    pos = np.clip(np.searchsorted(ref_sorted, h), 0, len(ref_sorted) - 1)
    return bool(np.any(ref_sorted[pos] == h))


def leak_control(tok, data, rows: list[dict] | None = None) -> dict:
    """Recalcule les 8-grammes du banc contre train_ids et val_sub256 (code propre)."""
    from common import load_json as _load
    if rows is None:
        rows = load_bench()
    train_ids = data.train_ids.numpy().astype(np.int64)
    train8 = np.sort(_rolling(train_ids, 8))
    val_ids = data.val_ids.numpy().astype(np.int64)
    nw = len(val_ids) // 129
    starts = [int(i * nw / 256) * 129 for i in range(256)]
    val_hashes = []
    for s in starts:
        seg = val_ids[s:s + 129]
        h = _rolling(seg, 8)
        if len(h):
            val_hashes.append(h)
    val8 = np.sort(np.concatenate(val_hashes)) if val_hashes else np.zeros(0, dtype=np.uint64)

    train_ok = val_ok = 0
    train4_hits = 0
    phrase_count = 0
    checks = []
    for r in rows:
        texts = [r["texte"]]
        if r["cible"]:
            texts.append(r["cible"])
        for txt in texts:
            ids, _ = tok.encode_with_lengths(txt)
            arr = np.asarray(ids, dtype=np.int64)
            h8 = _rolling(arr, 8)
            in_train = _hits(train8, h8)
            in_val = _hits(val8, h8)
            if in_train:
                train_ok += 1
                checks.append({"id": r["id"], "ou": "train", "texte": txt[:80]})
            if in_val:
                val_ok += 1
                checks.append({"id": r["id"], "ou": "val_sub256", "texte": txt[:80]})
        if r["tache"] != "categorie":
            phrase_count += 1
            ids, _ = tok.encode_with_lengths(r["texte"])
            h4 = _rolling(np.asarray(ids, dtype=np.int64), 4)
            if _hits(train8, h4):  # non utilise pour le diagnostic 4g
                pass
            # diagnostic 4-gramme contre train (reutilise un index 4g)
    # index 4-grammes train pour diagnostic honnete
    train4 = np.sort(_rolling(train_ids, 4))
    for r in rows:
        if r["tache"] == "categorie":
            continue
        ids, _ = tok.encode_with_lengths(r["texte"])
        h4 = _rolling(np.asarray(ids, dtype=np.int64), 4)
        if _hits(train4, h4):
            train4_hits += 1
    return {
        "rows": len(rows),
        "lignes_hit_train_8gram": train_ok,
        "lignes_hit_val_sub256_8gram": val_ok,
        "zero_8gram_train": train_ok == 0,
        "zero_8gram_val_sub256": val_ok == 0,
        "phrases_diagnostic_4gram": phrase_count,
        "phrases_hit_train_4gram": train4_hits,
        "detail_hits": checks[:10],
    }
