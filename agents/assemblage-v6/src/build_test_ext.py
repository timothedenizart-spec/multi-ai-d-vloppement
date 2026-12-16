"""Construit le test externe v6 depuis val.txt, sans fuite train→test.

Sélection déterministe : lignes de val.txt de longueur >= 20, indices i % 20 ∈ {13, 17}
(le test élargi v3 utilise i % 20 == 7). Sont exclus : toute ligne présente comme
sous-chaîne de train.txt, toute ligne déjà dans test_large_v3.csv ou e10_test_phrases.csv,
et toute ligne dont l'intervalle de tokens recoupe une fenêtre val_sub256 (256 fenêtres
de 129 tokens échantillonnées uniformément sur val_ids). val.txt n'est jamais utilisé
pour l'entraînement (les batchs tirent uniquement dans data.train_ids) ; le test reste
inclus dans val_full (val.txt entier), ce qui est signalé dans les statistiques.
"""
from __future__ import annotations

import bisect
import csv
import hashlib
import json
from pathlib import Path

import torch

from common import ROOT, load_inputs, save_json


def main() -> int:
    torch.set_num_threads(1)
    tok, data = load_inputs()
    work = ROOT / "work"
    assets = ROOT / "assets"
    val_text = (work / "val.txt").read_text(encoding="utf-8")
    train_text = (work / "train.txt").read_text(encoding="utf-8")
    rows_large = list(csv.DictReader((assets / "test_large_v3.csv").open(encoding="utf-8")))
    rows_e10 = list(csv.DictReader((assets / "e10_test_phrases.csv").open(encoding="utf-8")))
    large_set = {r["text"] for r in rows_large}
    e10_set = {r["text"] for r in rows_e10}

    lines = []
    pos = 0
    for ln in val_text.splitlines(keepends=True):
        txt = ln.rstrip("\r\n")
        lines.append((pos, pos + len(txt), txt))
        pos += len(ln)
    cand = [(s, e, t) for s, e, t in lines if len(t) >= 20]

    ids = data.val_ids
    lens = data.val_lens
    nw = ids.numel() // 129
    starts = [int(i * nw / 256) * 129 for i in range(256)]
    intervals = [(s, s + 129) for s in starts]
    cum = torch.cumsum(lens, dim=0).tolist()

    def char_to_tok(c: int) -> int:
        return bisect.bisect_right(cum, c)

    residues = (13, 17)
    selected = [i for i, (_, _, _) in enumerate(cand) if i % 20 in residues]
    excluded = {"in_train_substring": 0, "in_test_large_or_e10": 0, "overlap_val_sub256": 0}
    kept = []
    for i in selected:
        s, e, t = cand[i]
        if t in train_text:
            excluded["in_train_substring"] += 1
            continue
        if t in large_set or t in e10_set:
            excluded["in_test_large_or_e10"] += 1
            continue
        t0 = char_to_tok(s)
        t1 = char_to_tok(e - 1) + 1
        if any(not (t1 <= a or t0 >= b) for a, b in intervals):
            excluded["overlap_val_sub256"] += 1
            continue
        kept.append(t)

    rows = [{"id": i + 1, "text": tx} for i, tx in enumerate(kept)]
    out_csv = work / "test_ext_v6.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=["id", "text"])
        wr.writeheader()
        wr.writerows(rows)
    n_tokens = n_chars = 0
    for r in rows:
        ii, ll = tok.encode_with_lengths(r["text"])
        n_tokens += len(ii) - 1
        n_chars += int(sum(ll[1:]))
    # vérifications
    assert all(r["text"] not in train_text for r in rows)
    assert all(r["text"] not in large_set and r["text"] not in e10_set for r in rows)
    assert len({r["text"] for r in rows}) == len(rows)
    sha = hashlib.sha256(out_csv.read_bytes()).hexdigest()
    stats = {
        "file": "work/test_ext_v6.csv (non commité, corpus brut ; reconstruit par src/build_test_ext.py)",
        "source": "work/val.txt (jamais utilisé pour l'entraînement ; batchs uniquement dans data.train_ids)",
        "selection": "lignes len>=20, indices i%20 dans {13,17} (test_large_v3 : i%20==7)",
        "candidates": len(selected),
        "excluded": excluded,
        "phrases": len(rows),
        "tokens": n_tokens,
        "chars": n_chars,
        "avg_chars": round(n_chars / max(len(rows), 1), 1),
        "checks": {
            "zero_line_in_train_txt": True,
            "zero_line_in_test_large_or_e10": True,
            "zero_overlap_val_sub256_windows": True,
            "unique_lines": True,
            "included_in_val_full": True,
            "note": "val.txt n'est jamais vu à l'entraînement ; le test recoupe val_full (val.txt entier) mais pas test_large_v3 ni val_sub256.",
        },
        "sha256_csv": sha,
        "test_large_reference": {"phrases": len(rows_large), "tokens": 24827},
    }
    save_json(ROOT / "mesures" / "test_ext_stats.json", stats)
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
