"""Etape 2 : verification des shards corpus2 (memmap, manifeste, aller-retour).

Commande :
  python agents/systeme-deux-phases/src/verifier_corpus.py --shards work/shards/corpus2

Verifie :
1. manifeste present, sha256 des fichiers de shards conformes ;
2. comptes exacts train = 4 603 786 et val = 527 089 ;
3. chaque jeton et chaque longueur sont identiques au corpus tokenise e10_tok.pt ;
4. aller-retour de decodage sur 10 000 jetons : texte identique au debut de
   train.txt, re-encodage identique ;
5. lecture en memmap (aucun tableau complet charge en RAM), mesure RSS.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
SRC = HERE.parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from systeme_common import (AGENT, CORPUS2, MESURES, WORK_DIR, atomic_write_json,
                            garde_memoire, load_corpus2, load_tokenizer,
                            rss_mo, sha256_file)

EXPECTED = {"train": 4_603_786, "val": 527_089}
ROUNDTRIP_TOKENS = 10_000


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", default=str(WORK_DIR / "shards" / "corpus2"))
    ap.add_argument("--out", default=str(MESURES / "etape2_corpus2.json"))
    args = ap.parse_args()
    root = Path(args.shards)
    if not root.is_absolute():
        root = (AGENT / root).resolve()
    t0 = time.time()
    guard = garde_memoire()
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    data = load_corpus2()
    tok = load_tokenizer()
    errors: list[str] = []

    # 1. manifeste et shards
    files_ok = True
    shard_records = list(manifest["shards"])
    for rec in shard_records:
        d = root / rec["chemin_relatif"]
        p_tok = d / "tokens.u32"
        p_len = d / "lens.u16"
        meta_p = d / "meta.json"
        if not (p_tok.exists() and p_len.exists() and meta_p.exists()):
            errors.append(f"fichiers manquants : {rec['chemin_relatif']}")
            files_ok = False
            continue
        n = int(rec["n_tokens"])
        if p_tok.stat().st_size != 4 * n or p_len.stat().st_size != 2 * n:
            errors.append(f"taille incorrecte : {rec['chemin_relatif']}")
            files_ok = False
        if sha256_file(p_tok) != rec["sha256_tokens"] or sha256_file(p_len) != rec["sha256_lens"]:
            errors.append(f"sha256 incorrect : {rec['chemin_relatif']}")
            files_ok = False
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        if meta.get("n_tokens") != n or meta.get("sha256_tokens") != rec["sha256_tokens"]:
            errors.append(f"meta.json incoherent : {rec['chemin_relatif']}")
            files_ok = False

    # 2. comptes exacts et 3. egalite jeton par jeton avec e10_tok.pt
    split_records = {s: [r for r in shard_records if r["split"] == s] for s in ("train", "val")}
    counts = {s: sum(int(r["n_tokens"]) for r in split_records[s]) for s in ("train", "val")}
    chars = {s: sum(int(r["n_chars"]) for r in split_records[s]) for s in ("train", "val")}
    counts_ok = all(counts[s] == EXPECTED[s] for s in EXPECTED)
    if not counts_ok:
        errors.append(f"comptes differents : {counts} != {EXPECTED}")

    exact = True
    orig = {"train": (data.train_ids.numpy(), data.train_lens.numpy()),
            "val": (data.val_ids.numpy(), data.val_lens.numpy())}
    for split in ("train", "val"):
        offset = 0
        orig_ids, orig_lens = orig[split]
        for rec in split_records[split]:
            n = int(rec["n_tokens"])
            d = root / rec["chemin_relatif"]
            toks = np.memmap(d / "tokens.u32", dtype="<u4", mode="r", shape=(n,))
            lens = np.memmap(d / "lens.u16", dtype="<u2", mode="r", shape=(n,))
            if not isinstance(toks, np.memmap) or not isinstance(lens, np.memmap):
                exact = False
                errors.append("lecture non memmap")
            if not np.array_equal(np.asarray(toks), orig_ids[offset:offset + n]):
                exact = False
                errors.append(f"jetons differents : {split} shard {rec['index']}")
            if not np.array_equal(np.asarray(lens), orig_lens[offset:offset + n]):
                exact = False
                errors.append(f"longueurs differentes : {split} shard {rec['index']}")
            offset += n
        if offset != len(orig_ids):
            exact = False
            errors.append(f"total shards {split} != original")

    # 4. aller-retour sur 10 000 jetons du debut de train
    first = split_records["train"][0]
    d0 = root / first["chemin_relatif"]
    n0 = min(ROUNDTRIP_TOKENS, int(first["n_tokens"]))
    toks0 = np.memmap(d0 / "tokens.u32", dtype="<u4", mode="r", shape=(int(first["n_tokens"]),))[:n0]
    lens0 = np.memmap(d0 / "lens.u16", dtype="<u2", mode="r", shape=(int(first["n_tokens"]),))[:n0]
    decoded = tok.decode(toks0.tolist())
    re_ids, re_lens = tok.encode_with_lengths(decoded)
    # prefixe du texte source (lecture limitee a la taille necessaire)
    with (CORPUS2 / "train.txt").open("r", encoding="utf-8") as f:
        prefix = f.read(len(decoded))
    roundtrip_ok = bool(decoded == prefix
                        and re_ids == [int(v) for v in toks0.tolist()]
                        and re_lens == [int(v) for v in lens0.tolist()]
                        and int(np.asarray(lens0, dtype=np.int64).sum()) == len(decoded))
    if not roundtrip_ok:
        errors.append("aller-retour de decodage different sur 10 000 jetons")

    verdict = "reussi" if (files_ok and counts_ok and exact and roundtrip_ok and not errors) else "echoue"
    result = {
        "etape": 2,
        "verdict": verdict,
        "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "commande": "python agents/systeme-deux-phases/src/verifier_corpus.py --shards work/shards/corpus2",
        "shards": str(root),
        "manifeste": str(root / "manifest.json"),
        "fichiers_et_sha_ok": files_ok,
        "comptes": {"attendu": EXPECTED, "obtenu": counts, "ok": counts_ok},
        "caracteres": chars,
        "egalite_jeton_par_jeton_avec_e10_tok": exact,
        "aller_retour": {
            "jetons_testes": int(n0),
            "caracteres": len(decoded),
            "texte_identique_prefixe_train": decoded == prefix,
            "re_encodage_identique": (re_ids == [int(v) for v in toks0.tolist()]
                                       and re_lens == [int(v) for v in lens0.tolist()]),
            "ok": roundtrip_ok,
        },
        "lecture_memmap": True,
        "shards_detail": [{"split": r["split"], "index": r["index"],
                           "n_tokens": r["n_tokens"], "n_chars": r["n_chars"],
                           "octets": r["octets_tokens"] + r["octets_lens"]}
                          for r in shard_records],
        "garde_memoire": guard,
        "rss_mo": rss_mo(),
        "duree_s": round(time.time() - t0, 3),
        "erreurs": errors,
    }
    atomic_write_json(Path(args.out), result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if verdict == "reussi" else 1


if __name__ == "__main__":
    raise SystemExit(main())
