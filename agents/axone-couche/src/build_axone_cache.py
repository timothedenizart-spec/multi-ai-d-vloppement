"""Construit le cache non appris de la couche AXONE dans work/assets/axone_cache.npz.

Contenu :
- token_emb (1024, 256) float32 : encodeur de hachage AXONE appliqué aux jetons BPE
  (tokenEmbedding(stem(jeton)) * poids de contenu 1.0 / 0.1). Non appris.
- centroids (72, 256) float32 normalisés : centroïdes AXONE exacts depuis axone_spec.json.
- match_mat (1024, 72) float32 : 1 si le radical du jeton BPE appartient à l'identité
  de l'expert (mots-clés + nom), pour le score mots-clés du routeur.
- content (1024,) float32 : 1.0 contenu, 0.1 mot vide, 0.0 non alphanumérique.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
import axone_hash as ah  # noqa: E402
from common import ROOT, WORK  # noqa: E402


def main() -> int:
    from pulse.tokenizer import BPETokenizer
    bpe = BPETokenizer.load(WORK / "assets" / "e10_bpe1024.json")
    tokens = list(bpe.tokens)
    assert len(tokens) == 1024
    spec = json.loads((ROOT / "assets" / "axone_spec.json").read_text(encoding="utf-8"))
    experts = spec["experts"]
    assert len(experts) == 72

    tok_emb = np.zeros((1024, 256), dtype=np.float32)
    content = np.zeros(1024, dtype=np.float32)
    token_len = np.asarray([len(t) for t in tokens], dtype=np.int32)
    stems = []
    for i, tok in enumerate(tokens):
        clean = tok.strip().lower()
        has_alnum = any(c.isalnum() for c in clean)
        is_stop = clean in ah.STOPWORDS
        content[i] = 0.0 if not has_alnum else (0.1 if is_stop else 1.0)
        key = ah.stem(clean) if clean else tok
        tok_emb[i] = np.asarray(ah.token_embedding(key), dtype=np.float32) * content[i]
        stems.append(ah.stem(clean))
    centroids = np.asarray([e["centroid"] for e in experts], dtype=np.float32)
    norms = np.linalg.norm(centroids, axis=1, keepdims=True)
    centroids = centroids / np.maximum(norms, 1e-8)

    match = np.zeros((1024, 72), dtype=np.float32)
    for j, e in enumerate(experts):
        ident = set(ah.stem(w) for w in list(e["keywords"]) + ah.tokenize(e["name"]))
        for i, st in enumerate(stems):
            if content[i] > 0 and st in ident:
                match[i, j] = 1.0

    # Tables de micro-neurones par expert : capacité 1 000 000 d'adresses par expert,
    # seules les adresses touchées par les traits jetons (n1 + croisement expert x dernier
    # jeton) sont matérialisées (≤ 2 x 1024 par expert, collisions fusionnées).
    exp_cap = ah.EXPERT_MICRO_CAPACITY
    exp_row_n1 = np.zeros((72, 1024), dtype=np.int32)
    exp_row_e1 = np.zeros((72, 1024), dtype=np.int32)
    total_rows = 0
    max_per_expert = 0
    for j, e in enumerate(experts):
        addr_to_row: dict[int, int] = {}
        for i, tok in enumerate(tokens):
            a_n1 = ah.hash_string(f"n1:{tok}") % exp_cap
            a_e1 = ah.hash_string(f"e1:{e['stableId']}\u0001{tok}") % exp_cap
            for a, arr in ((a_n1, exp_row_n1), (a_e1, exp_row_e1)):
                if a not in addr_to_row:
                    addr_to_row[a] = total_rows + len(addr_to_row)
                arr[j, i] = addr_to_row[a]
        total_rows += len(addr_to_row)
        max_per_expert = max(max_per_expert, len(addr_to_row))

    out = WORK / "assets" / "axone_cache.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        token_emb=tok_emb,
        centroids=centroids,
        match_mat=match,
        content=content,
        token_len=token_len,
        functions=np.asarray([e["functionCode"] for e in experts]),
        stable_ids=np.asarray([e["stableId"] for e in experts]),
        names=np.asarray([e["name"] for e in experts]),
        exp_row_n1=exp_row_n1,
        exp_row_e1=exp_row_e1,
        exp_total_rows=np.asarray(total_rows, dtype=np.int64),
        exp_max_rows=np.asarray(max_per_expert, dtype=np.int64),
    )
    print(f"écrit {out}: token_emb {tok_emb.shape}, centroids {centroids.shape}, "
          f"match_mat couverture {float(match.mean()):.4f}, "
          f"familles {sorted(set(e['functionCode'] for e in experts))}, "
          f"micro-experts matérialisés {total_rows} (max {max_per_expert}/expert sur capacité {exp_cap})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
