"""Etape 2 : preparation de shards memmap + manifeste + tokenisation streaming.

Source corpus2 : train.txt et val.txt deja normalises, tokenises avec le BPE 1024
existant et le repli caractere OOV. La tokenisation se fait par blocs de lignes
(la frontiere de ligne est une frontiere de chunk BPE) et les jetons sont
ecrits dans des shards binaires lus ensuite en memmap.

Reprise : un etat sur disque (state.json) est ecrit atomiquement apres chaque
bloc. En cas de coupure, les fichiers partiels sont tronques a la taille
enregistree et le bloc courant est rejoue ; les shards deja finalises restent.

Commande :
  python agents/systeme-deux-phases/src/preparer_corpus.py --source corpus2 \
      --out work/shards/corpus2 --shard-tokens 1000000
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
SRC = HERE.parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from systeme_common import (AGENT, ASSETS, CORPUS2, MESURES, WORK_DIR, atomic_write_json,
                            garde_memoire, load_tokenizer, rss_mo, sha256_file)


def state_path(out: Path) -> Path:
    return out / "state.json"


def manifest_path(out: Path) -> Path:
    return out / "manifest.json"


def read_state(out: Path) -> dict | None:
    p = state_path(out)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def save_state(out: Path, state: dict) -> None:
    atomic_write_json(state_path(out), state)


def tokenizer_info() -> dict:
    bpe = ASSETS / "e10_bpe1024.json"
    oov = ASSETS / "e10_bpe1024_oov.json"
    return {"bpe_fichier": bpe.name, "bpe_sha256": sha256_file(bpe),
            "oov_fichier": oov.name, "oov_sha256": sha256_file(oov),
            "vocab_size": 1024, "alphabet": "33 caracteres, BPE 1024, repli OOV"}


def source_info() -> dict:
    train = CORPUS2 / "train.txt"
    val = CORPUS2 / "val.txt"
    meta_path = CORPUS2 / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return {
        "source": "corpus2",
        "chemin": str(CORPUS2),
        "fichiers": {
            "train.txt": {"sha256": sha256_file(train), "octets": train.stat().st_size},
            "val.txt": {"sha256": sha256_file(val), "octets": val.stat().st_size},
            "meta.json": {"sha256": sha256_file(meta_path), "octets": meta_path.stat().st_size},
        },
        "livres": len(meta.get("books", [])),
        "licence": "domaine public (Project Gutenberg) - licence par livre dans meta.json",
        "meta": meta,
    }


def stopline_iter(path: Path, start_line: int, target_chars: int):
    """Yield (line_index_after_chunk, texte_du_bloc). Les lignes sont intactes."""
    with path.open("r", encoding="utf-8") as f:
        for _ in range(start_line):
            if not f.readline():
                break
        buf: list[str] = []
        size = 0
        idx = start_line
        for line in f:
            buf.append(line)
            size += len(line)
            idx += 1
            if size >= target_chars:
                yield idx, "".join(buf)
                buf = []
                size = 0
        if buf:
            yield idx, "".join(buf)


def copy_atomic(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + f".{os.getpid()}.tmp")
    shutil.copyfile(src, tmp)
    with tmp.open("r+b") as f:
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, dst)


def part_paths(out: Path, split: str, shard_index: int) -> tuple[Path, Path, Path]:
    d = out / "part" / f"{split}_shard_{shard_index:06d}"
    return d, d / "tokens.u32", d / "lens.u16"


def finalize_current(out: Path, state: dict, source: dict, tok_info: dict) -> None:
    """Finalise le shard courant (copie atomique depuis les partiels)."""
    split = state["split"]
    idx = state["shard_index"]
    n = int(state["n_tokens_current"])
    if n <= 0:
        return
    _, p_tok, p_len = part_paths(out, split, idx)
    dest = out / "shards" / split / f"shard_{idx:06d}"
    dtok = dest / "tokens.u32"
    dlen = dest / "lens.u16"
    copy_atomic(p_tok, dtok)
    copy_atomic(p_len, dlen)
    if dtok.stat().st_size != 4 * n or dlen.stat().st_size != 2 * n:
        raise RuntimeError("taille de shard incoherente a la finalisation")
    rec = {
        "split": split,
        "index": idx,
        "chemin_relatif": f"shards/{split}/shard_{idx:06d}",
        "n_tokens": n,
        "n_chars": int(state["n_chars_current"]),
        "octets_tokens": 4 * n,
        "octets_lens": 2 * n,
        "sha256_tokens": sha256_file(dtok),
        "sha256_lens": sha256_file(dlen),
        "tokenizer_sha256": tok_info["bpe_sha256"],
        "source": "corpus2",
        "licence": "domaine public (Project Gutenberg)",
    }
    atomic_write_json(dest / "meta.json", {**rec, "source_sha256": source["fichiers"][f"{split}.txt"]["sha256"]})
    state["shards"].append(rec)
    state["total_tokens"][split] += n
    state["total_chars"][split] += int(state["n_chars_current"])
    state["shard_index"] = idx + 1
    state["n_tokens_current"] = 0
    state["n_chars_current"] = 0
    state["part_tokens_bytes"] = 0
    state["part_lens_bytes"] = 0


def clean_unrecorded(out: Path, state: dict) -> None:
    """Supprime les shards non enregistres et les partiels hors etat."""
    recorded = {s["chemin_relatif"] for s in state["shards"]}
    shards_root = out / "shards"
    if shards_root.exists():
        for d in sorted(shards_root.glob("*/*")):
            rel = d.relative_to(out).as_posix()
            if rel not in recorded:
                shutil.rmtree(d, ignore_errors=True)
    part_root = out / "part"
    if part_root.exists():
        keep = f"{state['split']}_shard_{state['shard_index']:06d}" if state.get("split") in ("train", "val") else None
        for d in sorted(part_root.glob("*")):
            if d.name != keep:
                shutil.rmtree(d, ignore_errors=True)


def append_part(p_tok: Path, p_len: Path, ids: list[int], lens: list[int]) -> None:
    p_tok.parent.mkdir(parents=True, exist_ok=True)
    a = np.asarray(ids, dtype="<u4")
    b = np.asarray(lens, dtype="<u2")
    with p_tok.open("ab") as f:
        a.tofile(f)
        f.flush()
        os.fsync(f.fileno())
    with p_len.open("ab") as f:
        b.tofile(f)
        f.flush()
        os.fsync(f.fileno())


def build_manifest(out: Path, state: dict, source: dict, tok_info: dict, args) -> dict:
    splits = {}
    for split in ("train", "val"):
        ss = [s for s in state["shards"] if s["split"] == split]
        splits[split] = {
            "n_tokens": int(state["total_tokens"][split]),
            "n_chars": int(state["total_chars"][split]),
            "n_shards": len(ss),
            "shards": [s["chemin_relatif"] for s in ss],
        }
    return {
        "format": 1,
        "source": "corpus2",
        "cree": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "commande": "python agents/systeme-deux-phases/src/preparer_corpus.py --source corpus2 --out work/shards/corpus2 --shard-tokens 1000000",
        "source_sha256": source["fichiers"],
        "source_livres": source["livres"],
        "source_licence": source["licence"],
        "tokenizer": tok_info,
        "shard_tokens_cible": int(args.shard_tokens),
        "chunk_chars": int(args.chunk_chars),
        "splits": splits,
        "shards": state["shards"],
        "garde_memoire_fin": garde_memoire(),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="corpus2", choices=["corpus2"])
    ap.add_argument("--out", default=str(WORK_DIR / "shards" / "corpus2"))
    ap.add_argument("--shard-tokens", type=int, default=1_000_000)
    ap.add_argument("--chunk-chars", type=int, default=100_000)
    ap.add_argument("--reset", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    if not out.is_absolute():
        # Chemins de travail relatifs au dossier de l'agent : agents/systeme-deux-phases/.
        out = (AGENT / out).resolve()
    if out.name != "corpus2" and args.source == "corpus2":
        pass

    t0 = time.time()
    source = source_info()
    tok_info = tokenizer_info()
    tok = load_tokenizer()
    guard = garde_memoire()
    expected_keys = {
        "format": 1, "source": "corpus2",
        "source_sha256": source["fichiers"],
        "tokenizer_bpe_sha256": tok_info["bpe_sha256"],
        "tokenizer_oov_sha256": tok_info["oov_sha256"],
        "shard_tokens": int(args.shard_tokens),
        "chunk_chars": int(args.chunk_chars),
    }
    state = None if args.reset else read_state(out)
    if state is not None:
        compatible = (state.get("format") == expected_keys["format"]
                      and state.get("source") == expected_keys["source"]
                      and state.get("source_sha256") == expected_keys["source_sha256"]
                      and state.get("tokenizer_bpe_sha256") == expected_keys["tokenizer_bpe_sha256"]
                      and state.get("tokenizer_oov_sha256") == expected_keys["tokenizer_oov_sha256"]
                      and state.get("shard_tokens") == expected_keys["shard_tokens"]
                      and state.get("chunk_chars") == expected_keys["chunk_chars"])
        if not compatible:
            state = None
    if state is None:
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True, exist_ok=True)
        state = {
            "format": 1,
            "source": "corpus2",
            "source_sha256": source["fichiers"],
            "tokenizer_bpe_sha256": tok_info["bpe_sha256"],
            "tokenizer_oov_sha256": tok_info["oov_sha256"],
            "shard_tokens": int(args.shard_tokens),
            "chunk_chars": int(args.chunk_chars),
            "split": "train",
            "line_index": 0,
            "shard_index": 0,
            "n_tokens_current": 0,
            "n_chars_current": 0,
            "part_tokens_bytes": 0,
            "part_lens_bytes": 0,
            "shards": [],
            "total_tokens": {"train": 0, "val": 0},
            "total_chars": {"train": 0, "val": 0},
            "complete": False,
        }
        save_state(out, state)
    else:
        clean_unrecorded(out, state)
        # Tronquer les partiels a la taille enregistree dans l'etat.
        if state["split"] in ("train", "val") and state["n_tokens_current"] > 0:
            _, p_tok, p_len = part_paths(out, state["split"], state["shard_index"])
            for p, size in ((p_tok, state["part_tokens_bytes"]), (p_len, state["part_lens_bytes"])):
                if p.exists():
                    with p.open("r+b") as f:
                        f.truncate(int(size))
                elif size > 0:
                    raise RuntimeError(f"partiel manquant : {p}")

    if state.get("complete") and manifest_path(out).exists():
        print(json.dumps({"statut": "deja_complet", "manifest": str(manifest_path(out)),
                          "total_tokens": state["total_tokens"]}, ensure_ascii=False))
        return 0

    # Reprise : si etat non complet, on repart de la split/line_index enregistres.
    for split in ("train", "val"):
        if state["split"] == "done":
            break
        if state["split"] != split:
            continue
        src = CORPUS2 / f"{split}.txt"
        for line_after, text in stopline_iter(src, int(state["line_index"]), int(args.chunk_chars)):
            ids, lens = tok.encode_with_lengths(text)
            if len(ids) != len(lens):
                raise RuntimeError("ids/lens de tailles differentes")
            _, p_tok, p_len = part_paths(out, split, int(state["shard_index"]))
            append_part(p_tok, p_len, ids, lens)
            state["line_index"] = int(line_after)
            state["n_tokens_current"] += len(ids)
            state["n_chars_current"] += int(sum(lens))
            state["part_tokens_bytes"] = p_tok.stat().st_size
            state["part_lens_bytes"] = p_len.stat().st_size
            if state["n_tokens_current"] >= int(args.shard_tokens):
                finalize_current(out, state, source, tok_info)
                # supprimer le partiel apres commit de l'etat
                save_state(out, state)
                _, p_tok, p_len = part_paths(out, split, int(state["shard_index"]) - 1)
                shutil.rmtree(p_tok.parent, ignore_errors=True)
            else:
                save_state(out, state)
        # Fin de la split : finaliser le dernier shard eventuel.
        if state["n_tokens_current"] > 0:
            finalize_current(out, state, source, tok_info)
        if split == "train":
            state["split"] = "val"
            state["line_index"] = 0
            state["shard_index"] = 0
            save_state(out, state)
            # nettoyer d'eventuels partiels train restants
            shutil.rmtree(out / "part", ignore_errors=True)
        else:
            state["split"] = "done"
            state["complete"] = True
            save_state(out, state)
            shutil.rmtree(out / "part", ignore_errors=True)

    # Ecrire le manifeste final atomiquement.
    manifest = build_manifest(out, state, source, tok_info, args)
    atomic_write_json(manifest_path(out), manifest)
    result = {
        "statut": "reussi",
        "source": "corpus2",
        "sortie": str(out),
        "total_tokens": state["total_tokens"],
        "total_chars": state["total_chars"],
        "shards": len(state["shards"]),
        "garde_memoire_debut": guard,
        "garde_memoire_fin": garde_memoire(),
        "rss_mo": rss_mo(),
        "duree_s": round(time.time() - t0, 3),
        "manifest": str(manifest_path(out)),
    }
    atomic_write_json(MESURES / "etape2_preparation_corpus2.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
