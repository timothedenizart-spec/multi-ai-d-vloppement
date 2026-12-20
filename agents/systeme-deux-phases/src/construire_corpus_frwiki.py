"""Construction de la tranche 100 M de jetons : corpus2 (livres) + Wikipedia fr.

Source Wikipedia : dump officiel pages-articles.xml.bz2, flux bz2 + XML iterparse.
Nettoyage wikitext -> normaliser_texte (copie exacte de wiki-couches) -> BPE 1024
existant + repli OOV -> shards uint32/uint16 en memmap.

- 100 000 000 jetons d'entrainement exactement : corpus2 train (4 603 786) +
  Wikipedia train (95 396 214), dans cet ordre.
- 1 000 000 jetons de validation tenus a l'ecart, pris sur des pages Wikipedia
  distinctes (page_id % 50 == 0), jamais dans train.
- Les 24 pages de questions.csv sont exclues.
- Reprise apres coupure : state.json atomique (apres chaque lot de pages),
  partiels tronques a la taille enregistree, pages deja vues sautees par page_id.
- Licences : GFDL + CC BY-SA 4.0 pour Wikipedia, domaine public Gutenberg pour
  corpus2 ; index d'articles (page_id, revision_id, titre, URL, licence) sur disque.
"""
from __future__ import annotations

import argparse
import bz2
import csv
import html
import json
import os
import re
import shutil
import sys
import time
import unicodedata
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
SRC = HERE.parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from systeme_common import (AGENT, ASSETS, AXONE_WORK, CORPUS2, MESURES, WORKSPACE,
                            WORK_DIR, atomic_write_json, garde_memoire, load_tokenizer,
                            rss_mo, sha256_file)

WIKI_DUMP_URL = "https://dumps.wikimedia.org/frwiki/latest/frwiki-latest-pages-articles.xml.bz2"
WIKI_DUMP_EXPECTED = 7_097_071_679
WIKI_LICENCE = "GFDL + CC BY-SA 4.0 (Wikimedia Foundation) - attribution et partage a l'identique"
QUESTIONS_CSV = WORKSPACE / "wiki-couches" / "agents" / "wiki-couches" / "assets" / "wiki_prereqs" / "questions.csv"

_ALPHABET_TEXTE = set("abcdefghijklmnopqrstuvwxyz '.,!?\n")
_CHIFFRES = {"0": "zero", "1": "un", "2": "deux", "3": "trois", "4": "quatre",
             "5": "cinq", "6": "six", "7": "sept", "8": "huit", "9": "neuf"}
_LIGATURES = {"œ": "oe", "æ": "ae", "ß": "ss"}


def normaliser_texte(text: str) -> str:
    """Copie exacte de normaliser_texte de wiki-couches/src/common.py."""
    import re as _re
    s = unicodedata.normalize("NFKD", str(text or ""))
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    out: list[str] = []
    for c in s:
        c = _LIGATURES.get(c, c)
        for ch in c:
            if ch in _ALPHABET_TEXTE:
                out.append(ch)
            elif ch in _CHIFFRES:
                out.append(" " + _CHIFFRES[ch] + " ")
            elif ch in "’‘`":
                out.append("'")
            elif ch in "\n":
                out.append("\n")
            else:
                out.append(" ")
    res = _re.sub(r"[ ]+", " ", "".join(out))
    res = "\n".join(line.strip() for line in res.split("\n"))
    return res.strip()


_RE_COMMENT = re.compile(r"<!--.*?-->", re.S)
_RE_REF = re.compile(r"<ref\b[^>]*?/>|<ref\b[^>]*?>.*?</ref\s*>", re.S | re.I)
_RE_TAG = re.compile(r"<[^>]+>")
_RE_TABLE = re.compile(r"\{\|.*?\|\}", re.S)
_RE_FILE = re.compile(r"\[\[\s*(?:Fichier|File|Image|Catégorie|Category)\s*:[^\[\]]*\]\]", re.S | re.I)
_RE_WIKILINK = re.compile(r"\[\[([^\[\]|]+)(?:\|([^\[\]]*))?\]\]")
_RE_EXTLINK = re.compile(r"\[(?:https?:)?//[^\s\]]+(?:\s+([^\]]*))?\]")
_RE_TEMPLATE = re.compile(r"\{\{[^{}]*\}\}", re.S)
_RE_HEADING = re.compile(r"^=+\s*(.*?)\s*=+\s*$", re.M)
_RE_QUOTES = re.compile(r"'{2,}")
_RE_LINE_MARK = re.compile(r"^[ \t]*[#*;:]+[ \t]*", re.M)
_RE_SPACES = re.compile(r"[ \t]+")
_RE_BLANK = re.compile(r"\n{3,}")


def nettoyer_wikitext(raw: str) -> str:
    """Nettoyage raisonnable du wikitext : garde le texte francais utile."""
    s = raw or ""
    s = _RE_COMMENT.sub(" ", s)
    s = _RE_REF.sub(" ", s)
    s = _RE_TABLE.sub(" ", s)
    prev = None
    while prev != s:
        prev = s
        s = _RE_TEMPLATE.sub(" ", s)
    s = _RE_FILE.sub(" ", s)
    s = _RE_WIKILINK.sub(lambda m: (m.group(2) if m.group(2) is not None else m.group(1)), s)
    s = _RE_EXTLINK.sub(lambda m: (m.group(1) or ""), s)
    s = _RE_TAG.sub(" ", s)
    s = _RE_HEADING.sub(r"\1", s)
    s = _RE_QUOTES.sub("", s)
    s = _RE_LINE_MARK.sub("", s)
    s = html.unescape(s)
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = _RE_SPACES.sub(" ", s)
    s = "\n".join(line.strip() for line in s.split("\n"))
    s = _RE_BLANK.sub("\n\n", s)
    return s.strip()


def load_excluded_titles() -> tuple[set[str], set[str]]:
    raw_set: set[str] = set()
    norm_set: set[str] = set()
    if QUESTIONS_CSV.exists():
        for row in csv.DictReader(QUESTIONS_CSV.open(encoding="utf-8")):
            t = (row.get("page_title") or "").strip()
            if t:
                raw_set.add(t.replace("_", " ").lower())
                norm_set.add(normaliser_texte(t))
    return raw_set, norm_set


def tag_name(elem) -> str:
    return elem.tag.rsplit("}", 1)[-1]


def state_path(out: Path) -> Path:
    return out / "state.json"


def manifest_path(out: Path) -> Path:
    return out / "manifest.json"


def load_state(out: Path) -> dict | None:
    p = state_path(out)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def part_paths(out: Path, split: str, shard_index: int) -> tuple[Path, Path, Path]:
    d = out / "part" / f"{split}_shard_{shard_index:06d}"
    return d, d / "tokens.u32", d / "lens.u16"


def clean_unrecorded(out: Path, state: dict) -> None:
    recorded = {s["chemin_relatif"] for s in state["shards"]}
    root = out / "shards"
    if root.exists():
        for d in sorted(root.glob("*/*")):
            if d.relative_to(out).as_posix() not in recorded:
                shutil.rmtree(d, ignore_errors=True)
    cur = state.get("cur", {})
    keep = set()
    for split in ("train", "val"):
        c = cur.get(split) or {}
        if c.get("n_tokens", 0) > 0:
            keep.add(f"{split}_shard_{int(c.get('shard_index', 0)):06d}")
    part_root = out / "part"
    if part_root.exists():
        for d in sorted(part_root.glob("*")):
            if d.name not in keep:
                shutil.rmtree(d, ignore_errors=True)


def append_part(p_tok: Path, p_len: Path, ids: list[int], lens: list[int]) -> None:
    p_tok.parent.mkdir(parents=True, exist_ok=True)
    a = np.asarray(ids, dtype="<u4")
    b = np.asarray(lens, dtype="<u2")
    with p_tok.open("ab") as f:
        a.tofile(f)
        f.flush()
    with p_len.open("ab") as f:
        b.tofile(f)
        f.flush()


def copy_atomic(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + f".{os.getpid()}.tmp")
    shutil.copyfile(src, tmp)
    with tmp.open("r+b") as f:
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, dst)


def finalize_split(out: Path, state: dict, split: str, source: str, licence: str,
                   extra_meta: dict, force: bool = False) -> list[Path]:
    """Finalise le shard courant de la split s'il est plein (ou force). Retourne les partiels a supprimer."""
    c = state["cur"][split]
    n = int(c.get("n_tokens", 0))
    if n <= 0 or (not force and n < int(state["shard_tokens"])):
        return []
    idx = int(c["shard_index"])
    _, p_tok, p_len = part_paths(out, split, idx)
    dest = out / "shards" / split / f"shard_{idx:06d}"
    dtok, dlen = dest / "tokens.u32", dest / "lens.u16"
    copy_atomic(p_tok, dtok)
    copy_atomic(p_len, dlen)
    if dtok.stat().st_size != 4 * n or dlen.stat().st_size != 2 * n:
        raise RuntimeError(f"taille shard incoherente {split} {idx}: {dtok.stat().st_size} vs {4*n}")
    rec = {
        "split": split, "index": idx,
        "chemin_relatif": f"shards/{split}/shard_{idx:06d}",
        "n_tokens": n, "n_chars": int(c["n_chars"]),
        "octets_tokens": 4 * n, "octets_lens": 2 * n,
        "sha256_tokens": sha256_file(dtok), "sha256_lens": sha256_file(dlen),
        "source": c.get("source", source), "licence": licence,
        "tokenizer_sha256": state["tokenizer_bpe_sha256"],
        **extra_meta,
    }
    atomic_write_json(dest / "meta.json", rec)
    state["shards"].append(rec)
    state["total_tokens"][split] += n
    state["total_chars"][split] += int(c["n_chars"])
    state["cur"][split] = {"shard_index": idx + 1, "n_tokens": 0, "n_chars": 0,
                           "tok_bytes": 0, "len_bytes": 0, "source": source}
    return [p_tok.parent]


def finalize_all_remaining(out: Path, state: dict, source: str, licence: str, extra_meta: dict) -> list[Path]:
    """Finalise un dernier shard (< shard_tokens) sans supprimer le partiel avant copie."""
    cleanup: list[Path] = []
    for split in ("train", "val"):
        cleanup += finalize_split(out, state, split, state["cur"][split].get("source", source),
                                  ("domaine public (Project Gutenberg)" if state["cur"][split].get("source") == "corpus2" else licence),
                                  extra_meta, force=True)
    return cleanup


def ingest_corpus2(out: Path, state: dict, tok, source_info: dict, shard_tokens: int) -> None:
    """Verse les jetons train de corpus2 dans les shards train (une seule fois)."""
    c2 = WORK_DIR / "shards" / "corpus2"
    manifest = json.loads((c2 / "manifest.json").read_text(encoding="utf-8"))
    if state["total_tokens"]["train"] != 0 or state["corpus2_done"]:
        return
    for rec in manifest["shards"]:
        if rec["split"] != "train":
            continue
        d = c2 / rec["chemin_relatif"]
        n = int(rec["n_tokens"])
        toks = np.memmap(d / "tokens.u32", dtype="<u4", mode="r", shape=(n,))
        lens = np.memmap(d / "lens.u16", dtype="<u2", mode="r", shape=(n,))
        ids = toks.tolist()
        ln = lens.tolist()
        append_part(*part_paths(out, "train", int(state["cur"]["train"]["shard_index"]))[1:], ids, ln)
        c = state["cur"]["train"]
        c["n_tokens"] += n
        c["n_chars"] += sum(ln)
        _, p_tok, p_len = part_paths(out, "train", int(c["shard_index"]))
        c["tok_bytes"], c["len_bytes"] = p_tok.stat().st_size, p_len.stat().st_size
        # finaliser si depasse le seuil
        while state["cur"]["train"]["n_tokens"] >= shard_tokens:
            cleanup = finalize_split(out, state, "train", "corpus2",
                                     "domaine public (Project Gutenberg)",
                                     {"corpus2": True})
            atomic_write_json(state_path(out), state)
            for p in cleanup:
                shutil.rmtree(p, ignore_errors=True)
    # Finaliser le dernier shard corpus2 (meme < seuil) pour ne jamais melanger
    # deux licences dans un meme shard.
    if state["cur"]["train"]["n_tokens"] > 0:
        cleanup = finalize_split(out, state, "train", "corpus2",
                                 "domaine public (Project Gutenberg)",
                                 {"corpus2": True}, force=True)
        atomic_write_json(state_path(out), state)
        for p in cleanup:
            shutil.rmtree(p, ignore_errors=True)
    state["cur"]["train"]["source"] = "frwiki"
    state["corpus2_done"] = True
    state["counts"]["corpus2_tokens_train"] = int(state["total_tokens"]["train"])
    atomic_write_json(state_path(out), state)


def build_manifest(out: Path, state: dict, args, source_info: dict, dump_sha256: str) -> dict:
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
        "source": "frwiki_livres_100m",
        "cree": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "cible": {"train_jetons": int(args.target_train), "val_jetons": int(args.target_val)},
        "composition_train": {
            "corpus2_livres_domaine_public_jetons": int(state["counts"].get("corpus2_tokens_train", 0)),
            "wikipedia_train_jetons": int(state["total_tokens"]["train"]) - int(state["counts"].get("corpus2_tokens_train", 0)),
        },
        "sources": {
            "wikipedia_fr": {
                "dump_url": WIKI_DUMP_URL,
                "dump_fichier": str(args.dump),
                "dump_octets_attendus": WIKI_DUMP_EXPECTED,
                "dump_octets": args.dump.stat().st_size,
                "dump_sha256": dump_sha256,
                "licence": WIKI_LICENCE,
                "attribution": "Texte adapte de Wikipedia fr, disponible sous GFDL et CC BY-SA 4.0 ; URL des pages dans articles_index.jsonl ; modifications : extraction du wikitext, normalisation (minuscules, accents retires, chiffres en mots), tokenisation BPE 1024.",
                "articles_index": str(out / "articles_index.jsonl"),
                "articles_index_sha256": sha256_file(out / "articles_index.jsonl") if (out / "articles_index.jsonl").exists() else None,
                "pages_evaluation_exclues": sorted(state["excluded_titles"]),
                "val_selection": f"page_id % {args.val_mod} == 0 ; split par page, aucun article partage entre train et val",
            },
            "corpus2_livres": {
                "chemin": str(CORPUS2),
                "licence": "domaine public (Project Gutenberg) - licence par livre dans meta.json",
                "livres": source_info["livres"],
            },
        },
        "tokenizer": state["tokenizer_info"],
        "shard_tokens_cible": int(state["shard_tokens"]),
        "splits": splits,
        "shards": state["shards"],
        "parcours": state["counts"],
        "garde_memoire_fin": garde_memoire(),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", default=str(WORK_DIR / "corpus" / "frwiki-latest-pages-articles.xml.bz2"))
    ap.add_argument("--out", default=str(WORK_DIR / "shards" / "frwiki_livres_100m"))
    ap.add_argument("--target-train", type=int, default=100_000_000)
    ap.add_argument("--target-val", type=int, default=1_000_000)
    ap.add_argument("--shard-tokens", type=int, default=1_000_000)
    ap.add_argument("--min-chars", type=int, default=200)
    ap.add_argument("--val-mod", type=int, default=50)
    ap.add_argument("--batch-pages", type=int, default=20)
    ap.add_argument("--batch-seconds", type=float, default=2.0)
    ap.add_argument("--sans-corpus2", action="store_true")
    ap.add_argument("--reset", action="store_true")
    ap.add_argument("--max-pages", type=int, default=0, help="0 = pas de limite (test seulement)")
    ap.add_argument("--arret-test", action="store_true", help="s'arreter apres max-pages sans finaliser, pour tester la reprise")
    ap.add_argument("--pas-de-mesure", action="store_true", help="ne pas ecrire dans mesures/ (tests)")
    args = ap.parse_args()

    t0 = time.time()
    out = Path(args.out)
    if not out.is_absolute():
        out = (AGENT / out).resolve()
    dump = Path(args.dump)
    if not dump.is_absolute():
        dump = (AGENT / dump).resolve()
    if not dump.exists():
        raise SystemExit(f"dump introuvable : {dump}")
    args.dump = dump
    if dump.stat().st_size != WIKI_DUMP_EXPECTED:
        print(f"AVERTISSEMENT taille dump {dump.stat().st_size} != attendu {WIKI_DUMP_EXPECTED}", flush=True)
    t_hash = time.time()
    dump_sha256 = sha256_file(dump)
    print(f"[corpus] sha256 dump calcule en {time.time()-t_hash:.1f}s : {dump_sha256}", flush=True)
    source_info = {"livres": len(json.loads((CORPUS2 / "meta.json").read_text(encoding="utf-8")).get("books", []))}
    tok = load_tokenizer()
    bpe_sha = sha256_file(ASSETS / "e10_bpe1024.json")
    oov_sha = sha256_file(ASSETS / "e10_bpe1024_oov.json")
    tok_info = {"bpe_sha256": bpe_sha, "oov_sha256": oov_sha, "vocab_size": 1024}
    exclude_raw, exclude_norm = load_excluded_titles()
    guard_start = garde_memoire()
    out.parent.mkdir(parents=True, exist_ok=True)
    disk_start = shutil.disk_usage(out if out.exists() else out.parent)

    state = None if args.reset else load_state(out)
    compat = False
    if state is not None:
        compat = (state.get("format") == 1
                  and state.get("target_train") == args.target_train
                  and state.get("target_val") == args.target_val
                  and state.get("shard_tokens") == args.shard_tokens
                  and state.get("tokenizer_bpe_sha256") == bpe_sha
                  and state.get("tokenizer_oov_sha256") == oov_sha
                  and state.get("sans_corpus2") == bool(args.sans_corpus2))
    if state is None or not compat:
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True, exist_ok=True)
        state = {
            "format": 1,
            "stage": "wiki",
            "target_train": int(args.target_train), "target_val": int(args.target_val),
            "shard_tokens": int(args.shard_tokens), "min_chars": int(args.min_chars),
            "val_mod": int(args.val_mod), "sans_corpus2": bool(args.sans_corpus2),
            "tokenizer_bpe_sha256": bpe_sha, "tokenizer_oov_sha256": oov_sha,
            "tokenizer_info": tok_info,
            "corpus2_done": bool(args.sans_corpus2),
            "last_page_id": -1,
            "shards": [],
            "total_tokens": {"train": 0, "val": 0},
            "total_chars": {"train": 0, "val": 0},
            "cur": {
                "train": {"shard_index": 0, "n_tokens": 0, "n_chars": 0,
                          "tok_bytes": 0, "len_bytes": 0, "source": "corpus2" if not args.sans_corpus2 else "frwiki"},
                "val": {"shard_index": 0, "n_tokens": 0, "n_chars": 0,
                        "tok_bytes": 0, "len_bytes": 0, "source": "frwiki"},
            },
            "counts": {"pages_scanned": 0, "redirects": 0, "exclus_evaluation": 0,
                       "stubs": 0, "vides": 0, "articles_train": 0, "articles_val": 0,
                       "sautes_val_pleine": 0, "sautes_train_plein": 0,
                       "corpus2_tokens_train": 0},
            "excluded_titles": sorted(exclude_raw),
            "articles_bytes": 0,
            "timers": {"tokenisation_s": 0.0, "ecriture_s": 0.0, "corpus2_s": 0.0},
        }
        atomic_write_json(state_path(out), state)
        (out / "articles_index.jsonl").touch()
    else:
        clean_unrecorded(out, state)
        # tronquer partiels et index
        for split in ("train", "val"):
            c = state["cur"][split]
            if int(c.get("n_tokens", 0)) > 0:
                _, p_tok, p_len = part_paths(out, split, int(c["shard_index"]))
                for p, size in ((p_tok, c.get("tok_bytes", 0)), (p_len, c.get("len_bytes", 0))):
                    if p.exists():
                        with p.open("r+b") as f:
                            f.truncate(int(size))
                    elif int(size) > 0:
                        raise RuntimeError(f"partiel manquant : {p}")
        idxp = out / "articles_index.jsonl"
        if idxp.exists():
            with idxp.open("r+b") as f:
                f.truncate(int(state.get("articles_bytes", 0)))
        else:
            idxp.touch()

    state.setdefault("timers", {"tokenisation_s": 0.0, "ecriture_s": 0.0, "corpus2_s": 0.0})
    if not state["corpus2_done"]:
        t_c2 = time.time()
        ingest_corpus2(out, state, tok, source_info, args.shard_tokens)
        state.setdefault("timers", {})["corpus2_s"] = round(float(state.get("timers", {}).get("corpus2_s", 0.0)) + time.time() - t_c2, 3)
        atomic_write_json(state_path(out), state)

    if state.get("stage") == "done" and manifest_path(out).exists():
        print(json.dumps({"statut": "deja_complet", "manifest": str(manifest_path(out)),
                          "total_tokens": state["total_tokens"]}, ensure_ascii=False))
        return 0

    train_target = int(args.target_train)
    val_target = int(args.target_val)
    wiki_train_target = train_target - (0 if args.sans_corpus2 else int(state["counts"].get("corpus2_tokens_train", 0)))
    # Objectif Wikipedia en tokens bruts avant troncature finale.
    need_train = max(0, wiki_train_target - (int(state["total_tokens"]["train"]) - int(state["counts"].get("corpus2_tokens_train", 0))))
    need_val = max(0, val_target - int(state["total_tokens"]["val"]))
    print(f"[corpus] reprise={state['last_page_id']>=0} deja train={state['total_tokens']['train']} val={state['total_tokens']['val']} "
          f"besoin wiki train={need_train} val={need_val} garde={garde_memoire()['garde_go']} Go", flush=True)

    def commit(index_f, finalized_cleanup, batch_last_pid):
        for p in finalized_cleanup:
            shutil.rmtree(p, ignore_errors=True)
        index_f.flush()
        os.fsync(index_f.fileno())
        state["articles_bytes"] = (out / "articles_index.jsonl").stat().st_size
        state["last_page_id"] = int(batch_last_pid)
        atomic_write_json(state_path(out), state)

    pages_batch = 0
    batch_t0 = time.time()
    batch_last_pid = int(state["last_page_id"])
    limit_pages = int(args.max_pages)
    seen_pages = 0
    index_f = (out / "articles_index.jsonl").open("a", encoding="utf-8", newline="\n")
    try:
        with bz2.open(dump, "rb") as fh:
            context = ET.iterparse(fh, events=("end",))
            for event, elem in context:
                if tag_name(elem) != "page":
                    continue
                seen_pages += 1
                def text_of(tag):
                    for c in elem:
                        if tag_name(c) == tag:
                            return c.text or ""
                    return ""
                pid_s = text_of("id").strip()
                pid = int(pid_s) if pid_s.isdigit() else -1
                # Liberer la memoire de l'element apres extraction.
                if pid <= int(state["last_page_id"]):
                    elem.clear()
                    continue
                ns = text_of("ns").strip()
                title = text_of("title")
                redirect = any(tag_name(c) == "redirect" for c in elem)
                rev = None
                for c in elem:
                    if tag_name(c) == "revision":
                        for cc in c:
                            if tag_name(cc) == "id":
                                rev = int(cc.text) if (cc.text or "").isdigit() else None
                                break
                raw_text = ""
                for c in elem:
                    if tag_name(c) == "revision":
                        for cc in c:
                            if tag_name(cc) == "text":
                                raw_text = cc.text or ""
                                break
                state["counts"]["pages_scanned"] += 1
                batch_last_pid = pid
                if ns != "0":
                    state["counts"]["hors_namespace"] = state["counts"].get("hors_namespace", 0) + 1
                elif redirect:
                    state["counts"]["redirects"] += 1
                elif title.replace("_", " ").lower() in exclude_raw or normaliser_texte(title) in exclude_norm:
                    state["counts"]["exclus_evaluation"] += 1
                else:
                    t_tok = time.perf_counter()
                    clean = nettoyer_wikitext(raw_text)
                    norm = normaliser_texte(clean)
                    if len(norm) < int(args.min_chars):
                        state["counts"]["stubs"] += 1
                        state["timers"]["tokenisation_s"] = round(state["timers"].get("tokenisation_s", 0.0) + time.perf_counter() - t_tok, 3)
                    else:
                        ids, lens = tok.encode_with_lengths(norm)
                        state["timers"]["tokenisation_s"] = round(state["timers"].get("tokenisation_s", 0.0) + time.perf_counter() - t_tok, 3)
                        if not ids:
                            state["counts"]["vides"] += 1
                        else:
                            split = "val" if (pid % int(args.val_mod) == 0) else "train"
                            target = val_target if split == "val" else train_target
                            already = int(state["total_tokens"][split]) + int(state["cur"][split]["n_tokens"])
                            if already >= target:
                                key = "sautes_val_pleine" if split == "val" else "sautes_train_plein"
                                state["counts"][key] += 1
                            else:
                                take = min(len(ids), target - already)
                                ids_used, lens_used = ids[:take], lens[:take]
                                n = len(ids_used)
                                c = state["cur"][split]
                                c["source"] = "frwiki"
                                t_ecr = time.perf_counter()
                                append_part(*part_paths(out, split, int(c["shard_index"]))[1:], ids_used, lens_used)
                                c["n_tokens"] += n
                                c["n_chars"] += int(sum(lens_used))
                                _, p_tok, p_len = part_paths(out, split, int(c["shard_index"]))
                                c["tok_bytes"], c["len_bytes"] = p_tok.stat().st_size, p_len.stat().st_size
                                state["counts"]["articles_train" if split == "train" else "articles_val"] += 1
                                rec = {
                                    "page_id": pid, "revision_id": rev, "title": title,
                                    "url": f"https://fr.wikipedia.org/wiki/{title.replace(' ', '_')}",
                                    "split": split, "n_tokens": n, "n_chars": int(sum(lens_used)),
                                    "truncated": take < len(ids), "licence": WIKI_LICENCE,
                                }
                                index_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                                state["timers"]["ecriture_s"] = round(state["timers"].get("ecriture_s", 0.0) + time.perf_counter() - t_ecr, 3)
                elem.clear()
                pages_batch += 1
                # finaliser les shards pleins en fin de lot seulement
                done_train = int(state["total_tokens"]["train"]) + int(state["cur"]["train"]["n_tokens"]) >= train_target
                done_val = int(state["total_tokens"]["val"]) + int(state["cur"]["val"]["n_tokens"]) >= val_target
                if pages_batch >= int(args.batch_pages) or (time.time() - batch_t0) >= float(args.batch_seconds) or done_train and done_val or (limit_pages and seen_pages >= limit_pages):
                    cleanup = []
                    # finaliser shards pleins
                    for split in ("train", "val"):
                        while state["cur"][split]["n_tokens"] >= int(args.shard_tokens) and state["cur"][split]["n_tokens"] > 0:
                            # On ne finalise pas le shard train contenant corpus2 s'il n'a pas atteint la cible ? non, règle standard.
                            src = state["cur"][split].get("source", "frwiki")
                            licence = "domaine public (Project Gutenberg)" if src == "corpus2" else WIKI_LICENCE
                            cleanup += finalize_split(out, state, split, src, licence, {"frwiki": src != "corpus2"})
                    commit(index_f, cleanup, batch_last_pid)
                    pages_batch = 0
                    batch_t0 = time.time()
                    if pages_batch == 0 and (seen_pages % 500 == 0 or (time.time() - t0) > 0):
                        pass
                    if limit_pages and seen_pages >= limit_pages:
                        break
                    if done_train and done_val:
                        break
        # Fin de flux
    finally:
        index_f.close()

    if args.arret_test and limit_pages and seen_pages >= limit_pages:
        print(json.dumps({"statut": "test_arrete", "last_page_id": state["last_page_id"],
                          "total_tokens": state["total_tokens"], "shards": len(state["shards"])},
                         ensure_ascii=False))
        return 0

    # Finaliser les restes (dernier shard de chaque split).
    cleanup = finalize_all_remaining(out, state, "frwiki", WIKI_LICENCE, {"frwiki": True})
    # Si le dernier shard train melange corpus2 + frwiki, source = frwiki ; le meta garde licence frwiki
    # pour le bloc; le manifeste separe les compteurs par source.
    state["stage"] = "done"
    for p in cleanup:
        shutil.rmtree(p, ignore_errors=True)
    state["articles_bytes"] = (out / "articles_index.jsonl").stat().st_size
    atomic_write_json(state_path(out), state)
    manifest = build_manifest(out, state, args, source_info, dump_sha256)
    atomic_write_json(manifest_path(out), manifest)
    disk_end = shutil.disk_usage(out)
    shard_bytes = sum(r["octets_tokens"] + r["octets_lens"] for r in state["shards"])
    summary = {
        "etape": 5,
        "statut": "corpus_pret",
        "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "commande": f"python agents/systeme-deux-phases/src/construire_corpus_frwiki.py --dump {args.dump} --out {args.out} --target-train {args.target_train} --target-val {args.target_val} --shard-tokens {args.shard_tokens}",
        "dump": {"chemin": str(dump), "octets": dump.stat().st_size, "sha256": dump_sha256,
                 "url": WIKI_DUMP_URL, "taille_attendue": WIKI_DUMP_EXPECTED},
        "licences": {"wikipedia": WIKI_LICENCE,
                      "corpus2": "domaine public (Project Gutenberg)",
                      "attribution_fichier": str(out / "articles_index.jsonl")},
        "comptes": state["counts"],
        "train_jetons": int(state["total_tokens"]["train"]),
        "val_jetons": int(state["total_tokens"]["val"]),
        "train_caracteres": int(state["total_chars"]["train"]),
        "val_caracteres": int(state["total_chars"]["val"]),
        "shards": len(state["shards"]),
        "shards_octets": int(shard_bytes),
        "shards_go": round(shard_bytes / 1e9, 3),
        "disque_libre_avant_go": round(disk_start.free / 1e9, 3),
        "disque_libre_apres_go": round(disk_end.free / 1e9, 3),
        "garde_memoire_debut": guard_start,
        "garde_memoire_fin": garde_memoire(),
        "rss_mo": rss_mo(),
        "duree_s": round(time.time() - t0, 3),
        "temps_par_phase": state.get("timers", {}),
        "manifest": str(manifest_path(out)),
    }
    atomic_write_json(out / "summary.json", summary)
    if not args.pas_de_mesure:
        atomic_write_json(MESURES / "etape5_corpus_frwiki_livres_100m.json", summary)
    print(json.dumps({k: summary[k] for k in ("statut", "train_jetons", "val_jetons", "train_caracteres",
                                              "val_caracteres", "shards", "shards_go", "disque_libre_avant_go",
                                              "disque_libre_apres_go", "rss_mo", "duree_s")}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
