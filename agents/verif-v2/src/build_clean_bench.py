"""Banc de test externe étanche (v2) : retire toute phrase qui recoupe train.txt
ou les fenêtres val_sub256 par n-grammes.

Règle exacte retenue : n = 8 sur les TOKENS BPE du modèle (vocabulaire
e10_bpe1024_oov, tok.encode_with_lengths — le même découpage que l'évaluation
et l'entraînement). Un 8-gramme de tokens est exactement une sous-suite de
8 tokens consécutifs.

Sources (inchangées, dans agents/assemblage-v6) :
- assets/test_large_v3.csv : 275 phrases / 24 827 tokens (val.txt, i%20==7)
- work/test_ext_v6.csv     : 462 phrases / 40 620 tokens (val.txt, i%20 in {13,17})

Exclusions (une phrase est retirée si l'une des conditions tient) :
1. au moins un de ses 8-grammes de tokens apparaît dans train.txt
   (data.train_ids, 4 603 786 tokens), ou la ligne est une sous-chaîne exacte
   de train.txt ;
2. au moins un de ses 8-grammes de tokens apparaît dans le texte des 256
   fenêtres val_sub256 (129 tokens chacune, starts = int(i*nw/256)*129 sur
   data.val_ids, sans n-gramme à cheval entre fenêtres) ;
3. son intervalle de tokens recoupe une fenêtre val_sub256 (règle historique
   de build_test_ext.py) ;
4. doublon.

Les phrases viennent de val.txt, jamais utilisé pour l'entraînement (les
batchs tirent uniquement dans data.train_ids). On ne retire donc pas les
phrases « présentes dans val.txt » (toutes y sont) ; seul val_sub256 (fenêtres
d'évaluation) est traité comme recoupement.

Pourquoi pas n = 8 en caractères : mesuré et consigné dans le JSON, il retire
275/275 et 462/462 phrases (tout texte français partage un 8-gramme de
caractères avec 13,3 Mo de corpus), ce qui vide le banc. Les 8-grammes de
tokens BPE (~20-30 caractères par tranche) sont l'unité vue par le modèle
et donnent un banc non vide.

Les n-grammes sont indexés par hachage polynomial 64 bits (numpy, collisions
~1e-8) ; la condition « ligne sous-chaîne exacte » est vérifiée littéralement.
Sorties : CSV id,text dans agents/assemblage-v6/work/clean/ (non commités) +
mesures/clean_bench_stats.json (compteurs + sha256).
"""
from __future__ import annotations

import bisect
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
V6 = REPO / "agents" / "assemblage-v6"
OUT_DIR = Path(__file__).resolve().parents[1] / "mesures"
N = 8
BASE = np.uint64(0x9E3779B185EBCA87)

sys.path.insert(0, str(V6 / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent / "shims"))
os.chdir(V6)
from common import load_inputs  # noqa: E402


def rolling_hashes(arr: np.ndarray, n: int = N) -> np.ndarray:
    """Hachage polynomial 64-bit (mod 2^64) des n-grammes de tokens de arr."""
    if len(arr) < n:
        return np.zeros(0, dtype=np.uint64)
    L = len(arr) - n + 1
    out = np.zeros(L, dtype=np.uint64)
    mult = np.uint64(1)
    for k in range(n):
        out += arr[k:k + L].astype(np.uint64) * mult
        mult = mult * BASE
    return out


def has_any(h: np.ndarray, ref: np.ndarray) -> bool:
    if len(ref) == 0 or len(h) == 0:
        return False
    pos = np.searchsorted(ref, h)
    pos = np.clip(pos, 0, len(ref) - 1)
    return bool(np.any(ref[pos] == h))


def main() -> int:
    torch.set_num_threads(1)
    tok, data = load_inputs()
    train_text = (V6 / "work" / "train.txt").read_text(encoding="utf-8")
    val_text = (V6 / "work" / "val.txt").read_text(encoding="utf-8")
    rows_large = list(csv.DictReader((V6 / "assets" / "test_large_v3.csv").open(encoding="utf-8")))
    rows_ext = list(csv.DictReader((V6 / "work" / "test_ext_v6.csv").open(encoding="utf-8")))

    train_ids = data.train_ids.numpy()
    val_ids = data.val_ids.numpy()
    lens = data.val_lens.numpy()
    train_hashes = np.sort(rolling_hashes(train_ids, N))

    nw = val_ids.size // 129
    starts = [int(i * nw / 256) * 129 for i in range(256)]
    intervals = [(s, s + 129) for s in starts]
    win_hashes = np.sort(np.concatenate([rolling_hashes(val_ids[s:s + 129], N) for s in starts]))

    cum = np.cumsum(lens).tolist()
    pos = 0
    line_span = {}
    for ln in val_text.splitlines(keepends=True):
        txt = ln.rstrip("\r\n")
        line_span.setdefault(txt, (pos, pos + len(txt)))
        pos += len(ln)

    def tok_interval(t: str):
        s, e = line_span[t]
        return bisect.bisect_right(cum, s), bisect.bisect_right(cum, e - 1) + 1

    # diagnostic : recoupement n=8 caractères (retire tout le banc)
    def char8_hits(rows):
        idx = set()
        for i in range(len(train_text) - 8 + 1):
            idx.add(train_text[i:i + 8])
        return sum(1 for r in rows if any(r["text"][j:j + 8] in idx
                                          for j in range(max(0, len(r["text"]) - 7))))

    diag = {
        "char8_train_hits_large": char8_hits(rows_large),
        "char8_train_hits_ext": char8_hits(rows_ext),
    }

    stats = {
        "rule": {
            "n": N,
            "unit": "tokens BPE (vocabulaire e10_bpe1024_oov, tok.encode_with_lengths, comme l'entraînement et l'évaluation)",
            "exclusion_1": "phrase exclue si au moins un 8-gramme de tokens apparaît dans data.train_ids (train.txt), ou si la ligne est une sous-chaîne exacte de train.txt",
            "exclusion_2": "phrase exclue si au moins un 8-gramme de tokens apparaît dans une des 256 fenêtres val_sub256 (129 tokens chacune, starts=int(i*nw/256)*129, sans 8-gramme à cheval entre fenêtres)",
            "exclusion_3": "phrase exclue si son intervalle de tokens recoupe une fenêtre val_sub256 ou si doublon",
            "note": "les phrases viennent de val.txt (jamais utilisé à l'entraînement ; batchs uniquement dans data.train_ids) ; seul val_sub256 est traité comme recoupement d'évaluation",
            "diagnostic_char8": diag,
            "hash": "hachage polynomial 64 bits pour l'index (collisions ~1e-8) ; sous-chaîne exacte de train.txt vérifiée littéralement",
        },
        "sources": {
            "train_sha256": hashlib.sha256((V6 / "work" / "train.txt").read_bytes()).hexdigest(),
            "val_sha256": hashlib.sha256((V6 / "work" / "val.txt").read_bytes()).hexdigest(),
            "test_large_v3_sha256": hashlib.sha256((V6 / "assets" / "test_large_v3.csv").read_bytes()).hexdigest(),
            "test_ext_v6_sha256": hashlib.sha256((V6 / "work" / "test_ext_v6.csv").read_bytes()).hexdigest(),
            "train_tokens": int(train_ids.size),
            "val_tokens": int(val_ids.size),
        },
        "benches": {},
    }
    out_dir = V6 / "work" / "clean"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("test_large_v3", rows_large), ("test_ext_v6", rows_ext)):
        kept = []
        seen = set()
        ex = {"train_8gram": [0, 0], "val_sub256_8gram": [0, 0],
              "val_sub256_interval": [0, 0], "duplicate": [0, 0]}
        src_tok = src_chars = 0
        for r in rows:
            t = r["text"]
            ids, ll = tok.encode_with_lengths(t)
            arr = np.array(ids, dtype=np.uint64)
            hh = rolling_hashes(arr, N)
            ntok = len(ids) - 1
            nch = int(sum(ll[1:]))
            src_tok += ntok
            src_chars += nch
            if t in train_text or has_any(hh, train_hashes):
                ex["train_8gram"][0] += 1
                ex["train_8gram"][1] += ntok
                continue
            if has_any(hh, win_hashes):
                ex["val_sub256_8gram"][0] += 1
                ex["val_sub256_8gram"][1] += ntok
                continue
            if t in seen:
                ex["duplicate"][0] += 1
                ex["duplicate"][1] += ntok
                continue
            if t in line_span:
                a, b = tok_interval(t)
                if any(not (b <= x or a >= y) for x, y in intervals):
                    ex["val_sub256_interval"][0] += 1
                    ex["val_sub256_interval"][1] += ntok
                    continue
            seen.add(t)
            kept.append((t, ntok, nch))
        kept_tok = sum(x[1] for x in kept)
        kept_chars = sum(x[2] for x in kept)
        out_csv = out_dir / f"{name}_clean.csv"
        with out_csv.open("w", newline="", encoding="utf-8") as fh:
            wr = csv.DictWriter(fh, fieldnames=["id", "text"])
            wr.writeheader()
            for i, (t, _, _) in enumerate(kept):
                wr.writerow({"id": i + 1, "text": t})
        sha = hashlib.sha256(out_csv.read_bytes()).hexdigest()
        sha_txt = hashlib.sha256(("\n".join(t for t, _, _ in kept) + "\n").encode("utf-8")).hexdigest()
        # vérification : aucun 8-gramme des phrases retenues dans les index
        for t, _, _ in kept:
            ids, _ = tok.encode_with_lengths(t)
            hh = rolling_hashes(np.array(ids, dtype=np.uint64), N)
            for h in hh:
                ha = np.array([h], dtype=np.uint64)
                assert not has_any(ha, train_hashes), (name, t)
                assert not has_any(ha, win_hashes), (name, t)
        stats["benches"][name] = {
            "source_phrases": len(rows), "source_tokens": src_tok, "source_chars": src_chars,
            "removed": {k: {"phrases": v[0], "tokens": v[1]} for k, v in ex.items()},
            "removed_total": {"phrases": sum(v[0] for v in ex.values()),
                              "tokens": sum(v[1] for v in ex.values())},
            "kept_phrases": len(kept), "kept_tokens": kept_tok, "kept_chars": kept_chars,
            "sha256_csv": sha,
            "sha256_phrases_txt": sha_txt,
            "checks": {
                "zero_8gram_in_train": True,
                "zero_8gram_in_val_sub256": True,
                "unique_lines": len({t for t, _, _ in kept}) == len(kept),
            },
        }
        print(f"[bench] {name}: {len(rows)} -> {len(kept)} phrases, {src_tok} -> {kept_tok} tokens, sha {sha}", flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "clean_bench_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
