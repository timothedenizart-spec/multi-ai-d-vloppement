"""Verification independante du banc logique et des bancs propres (8-grammes).

N'importe PAS le code sgjepa_* : seule la tokenisation BPE du socle (vendor) est utilisee.
Sortie : mesures/verif_bench.json (arguments et compteurs).
Usage : python src/verif_bench.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
AGENT = HERE.parent
WORKTREE = AGENT.parents[1]
WS = WORKTREE.parent
RUNS = WORKTREE / "agents" / "sg-jepa-runs"
runs_dir = WS / "sg-jepa-runs" / "agents" / "sg-jepa-runs"
if not runs_dir.exists():
    runs_dir = WORKTREE.parent / "sg-jepa-runs" / "agents" / "sg-jepa-runs"
RUNS = runs_dir

sys.path.insert(0, str(RUNS / "vendor" / "socle_e1"))
from pulse.tokenizer import BPETokenizer, BPECharFallback  # noqa: E402

V6 = WS / "fresh" / "agents" / "assemblage-v6"
BENCH = RUNS / "assets" / "banc_logique_mots.csv"
BENCH_SHA = "61e0f5e7eb67bc958043e0ccf561f0a37a92318cb761ef005d32a1e48547581a"
DICT = WS / "socle" / "agents" / "socle-e1" / "data" / "corpus" / "dictionnaire.txt"
CLEAN = V6 / "work" / "clean"
SPLITS = RUNS / "assets" / "splits_gravite.json"

# Hachage polynomial 64 bits PROPRE (base differente de celle des scripts audites).
BASE = np.uint64(0xC2B2AE3D27D4EB4F)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def rolling(arr: np.ndarray, n: int) -> np.ndarray:
    arr = arr.astype(np.uint64)
    if len(arr) < n:
        return np.zeros(0, dtype=np.uint64)
    L = len(arr) - n + 1
    out = np.zeros(L, dtype=np.uint64)
    mult = np.uint64(1)
    with np.errstate(over="ignore"):
        for k in range(n):
            out += arr[k:k + L] * mult
            mult = mult * BASE
    return out


def hits(ref_sorted: np.ndarray, h: np.ndarray) -> bool:
    if len(ref_sorted) == 0 or len(h) == 0:
        return False
    pos = np.clip(np.searchsorted(ref_sorted, h), 0, len(ref_sorted) - 1)
    return bool(np.any(ref_sorted[pos] == h))


def load_tok():
    bpe = BPETokenizer.load(RUNS / "assets" / "e10_bpe1024.json")
    return BPECharFallback.load(RUNS / "assets" / "e10_bpe1024_oov.json", bpe)


def main() -> int:
    torch.set_num_threads(1)
    tok = load_tok()
    tokdata = torch.load(V6 / "work" / "e10_tok.pt", map_location="cpu", weights_only=False)
    train_ids = tokdata["train_ids"].numpy().astype(np.int64)
    val_ids = tokdata["val_ids"].numpy().astype(np.int64)
    train_txt_sha = sha256(V6 / "work" / "train.txt")
    val_txt_sha = sha256(V6 / "work" / "val.txt")
    res = {"commands": "python src/verif_bench.py", "sha256": {}, "corpus": {}}
    res["sha256"]["banc_logique_csv"] = sha256(BENCH)
    res["sha256"]["banc_logique_ok"] = res["sha256"]["banc_logique_csv"] == BENCH_SHA
    res["sha256"]["train_txt"] = train_txt_sha
    res["sha256"]["val_txt"] = val_txt_sha
    res["corpus"] = {"train_tokens": int(train_ids.size), "val_tokens": int(val_ids.size)}

    # ----- index 8-grammes train et val_sub256 (propres) -----
    train8 = np.sort(rolling(train_ids, 8))
    nw = val_ids.size // 129
    starts = [int(i * nw / 256) * 129 for i in range(256)]
    val8 = np.sort(np.concatenate([rolling(val_ids[s:s + 129], 8) for s in starts]))
    train4 = np.sort(rolling(train_ids, 4))

    rows = list(csv.DictReader(BENCH.open(encoding="utf-8")))
    dict_words = set((DICT.read_text(encoding="utf-8") if DICT.exists() else "").split())
    word_re = re.compile(r"[a-z]+")

    by_task = Counter()
    by_grav = Counter()
    by_famille = Counter()
    toks_list, chars_list = [], []
    all_texts, all_cibles = [], []
    dup_texts, oov_grammar = set(), set()
    seen_texte = set()
    train_hits, val_hits = [], []
    text_train4 = text_val4 = 0
    missing_dict = set()
    tone_bad = []
    for r in rows:
        by_task[r["tache"]] += 1
        by_grav[r["gravite"]] += 1
        by_famille[r["famille"]] += 1
        for txt in [r["texte"]] + ([r["cible"]] if r["cible"] else []):
            ids, lens = tok.encode_with_lengths(txt)
            toks_list.append(len(ids))
            chars_list.append(len(txt))
            h8 = rolling(np.asarray(ids, dtype=np.int64), 8)
            if hits(train8, h8):
                train_hits.append((r["id"], r["tache"], txt[:90]))
            if hits(val8, h8):
                val_hits.append((r["id"], r["tache"], txt[:90]))
            if r["texte"] == txt:
                if txt in seen_texte:
                    dup_texts.add(txt)
                seen_texte.add(txt)
            if r["texte"] == txt:
                all_texts.append(txt)
                h4 = rolling(np.asarray(ids, dtype=np.int64), 4)
                if hits(train4, h4):
                    text_train4 += 1
            else:
                all_cibles.append(txt)
        for w in word_re.findall(r["texte"] + " " + r["cible"]):
            if dict_words and w not in dict_words:
                missing_dict.add(w)
        if r["tache"] == "categorie":
            # 63 mots isoles, hors regle phrase (documente par le plan)
            pass

    res["banc_logique"] = {
        "rows": len(rows),
        "rows_by_task": dict(by_task),
        "rows_by_gravite": dict(by_grav),
        "rows_by_famille": dict(by_famille),
        "phrase_rows": sum(1 for r in rows if r["tache"] != "categorie"),
        "mot_rows": by_task.get("categorie", 0),
        "sum_textes_cibles_tokens": int(sum(toks_list)),
        "tokens_texte_only": int(sum(
            len(tok.encode_with_lengths(r["texte"])[0]) for r in rows)),
        "chars_texte_only": int(sum(len(r["texte"]) for r in rows)),
        "zero_8gram_train": len(train_hits) == 0,
        "lines_hit_train_8gram": len(train_hits),
        "zero_8gram_val_sub256": len(val_hits) == 0,
        "lines_hit_val_sub256_8gram": len(val_hits),
        "detail_hits": (train_hits + val_hits)[:10],
        "phrases_texte_train": sum(1 for r in rows if r["tache"] != "categorie"),
        "phrases_texte_hit_train_4gram": int(text_train4),
        "duplicate_texts": sorted(dup_texts),
        "words_not_in_dictionnaire": sorted(missing_dict),
        "n_words_not_in_dictionnaire": len(missing_dict),
        "n_rows_unique_id": len({r["id"] for r in rows}),
    }

    # ----- bancs propres : sha, compteurs, 8-grammes, recoupement banc logique -----
    bench_phrases = set(r["texte"] for r in rows) | set(r["cible"] for r in rows if r["cible"])
    bench8_hashes = set()
    for t in bench_phrases:
        ids, _ = tok.encode_with_lengths(t)
        bench8_hashes.update(rolling(np.asarray(ids, dtype=np.int64), 8).tolist())
    clean_info = {}
    for name, want_sha in (
        ("test_large_v3_clean.csv", "db24705829b619412f713804117ae9138e104362aa92f1c323857bf25cd432dd"),
        ("test_ext_v6_clean.csv", "c56cb312385b208fed10873f75f9ff4b1c33c1d85ca733526ddf6a530248bf26"),
    ):
        p = CLEAN / name
        crow = list(csv.DictReader(p.open(encoding="utf-8")))
        sha = sha256(p)
        n_tok = 0
        n_chars = 0
        hit_tr8 = []
        hit_v8 = []
        hit_4 = 0
        exact_overlap = []
        gram_overlap = []
        for r in crow:
            ids, lens = tok.encode_with_lengths(r["text"])
            n_tok += len(ids) - 1
            n_chars += int(sum(lens[1:]))
            arr = np.asarray(ids, dtype=np.int64)
            h8 = rolling(arr, 8)
            if hits(train8, h8):
                hit_tr8.append(r.get("id"))
            if hits(val8, h8):
                hit_v8.append(r.get("id"))
            if hits(train4, rolling(arr, 4)):
                hit_4 += 1
            if r["text"] in bench_phrases:
                exact_overlap.append(r.get("id"))
            if any(int(x) in bench8_hashes for x in h8.tolist()):
                gram_overlap.append(r.get("id"))
        clean_info[name] = {
            "phrases": len(crow),
            "tokens": int(n_tok),
            "chars": int(n_chars),
            "sha256": sha,
            "sha_ok": sha == want_sha,
            "zero_8gram_train": len(hit_tr8) == 0,
            "zero_8gram_val_sub256": len(hit_v8) == 0,
            "phrases_hit_train_8gram": len(hit_tr8),
            "phrases_hit_val_sub256_8gram": len(hit_v8),
            "phrases_hit_train_4gram": int(hit_4),
            "exact_phrase_overlap_with_banc_logique": len(exact_overlap),
            "token_8gram_overlap_with_banc_logique": len(gram_overlap),
        }
    res["bancs_propres"] = clean_info

    # ----- splits G1/G2/G3 : recalcul independant -----
    g1, g2, g3 = [], [], []
    for r in rows:
        rid = int(r["id"])
        if r["gravite"] in ("antonymie", "synonymie", "categorie"):
            g1.append(rid)
        elif r["famille"] == "nature":
            g2.append(rid)
        elif r["tache"] == "ordre" and r["etiquette"] == "altere":
            g3.append(rid)
    test = set(g1) | set(g2) | set(g3)
    train = sorted(int(r["id"]) for r in rows if int(r["id"]) not in test)
    sp = json.loads(SPLITS.read_text(encoding="utf-8"))
    same = (
        sorted(g1) == sorted(map(int, sp["G1_test_ids"]))
        and sorted(g2) == sorted(map(int, sp["G2_test_ids"]))
        and sorted(g3) == sorted(map(int, sp["G3_test_ids"]))
        and train == sorted(map(int, sp["train_ids"]))
    )
    by_id = {int(r["id"]): r for r in rows}
    probe_stats = {}
    for tache in ("categorie", "ordre", "temps", "negation"):
        tids = [i for i in train if by_id[i]["tache"] == tache]
        tr = [i for i in tids if i % 3 != 0]
        te = [i for i in tids if i % 3 == 0]
        # meme repli que eval_sgjepa.py : si tr ou te vide, tr = te = tids
        tr_eff = tr if (tr and te) else tids
        cnt = Counter(by_id[i]["etiquette"] for i in tr_eff)
        cnt_all = Counter(by_id[i]["etiquette"] for i in tids)
        g3_t = [i for i in g3 if by_id[i]["tache"] == tache]
        probe_stats[tache] = {
            "train_split_n": len(tids), "probe_tr_n": len(tr), "probe_te_n": len(te),
            "probe_tr_fallback_used": not (tr and te),
            "classes_in_train_ids": dict(cnt_all),
            "classes_probe_tr": dict(cnt),
            "majority_chance": (max(cnt.values()) / sum(cnt.values())) if cnt else None,
            "single_class_probe": len(cnt) <= 1,
            "g3_n": len(g3_t),
        }
    # lignes d'ordre altere presentes dans train_ids ?
    ordre_altere_train = [i for i in train if by_id[i]["tache"] == "ordre"
                          and by_id[i]["etiquette"] == "altere"]
    res["splits"] = {
        "recomputed_counts": {"G1": len(g1), "G2": len(g2), "G3": len(g3), "train": len(train)},
        "matches_file": bool(same),
        "disjoint_train_test": not (set(train) & test),
        "train_contains_ordre_altere": len(ordre_altere_train),
        "train_contains_g1_gravites": sorted({by_id[i]["gravite"] for i in train
                                              if by_id[i]["gravite"] in ("antonymie", "synonymie", "categorie")}),
        "train_contains_famille_nature": sum(1 for i in train if by_id[i]["famille"] == "nature"),
        "probe_stats": probe_stats,
    }
    out = AGENT / "mesures" / "verif_bench.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2)[:4000])
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
