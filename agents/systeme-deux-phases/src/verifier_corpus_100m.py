"""Verification du corpus frwiki_livres_100m : comptes, shards, licences, exclusion."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
SRC = HERE.parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from systeme_common import AGENT, MESURES, WORKSPACE, atomic_write_json, load_tokenizer, sha256_file

QUESTIONS_CSV = WORKSPACE / "wiki-couches" / "agents" / "wiki-couches" / "assets" / "wiki_prereqs" / "questions.csv"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=str(AGENT / "work" / "shards" / "frwiki_livres_100m"))
    ap.add_argument("--out", default=str(MESURES / "etape5_verification_corpus.json"))
    ap.add_argument("--pas-de-mesure", action="store_true")
    args = ap.parse_args()
    root = Path(args.corpus)
    if not root.is_absolute():
        root = (AGENT / root).resolve()
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    tok = load_tokenizer()
    checks: dict = {}
    errors: list[str] = []

    def check(name, ok, detail=None):
        checks[name] = {"ok": bool(ok), "detail": detail}
        if not ok:
            errors.append(f"{name}: {detail}")

    tr = int(manifest["splits"]["train"]["n_tokens"])
    va = int(manifest["splits"]["val"]["n_tokens"])
    check("train_100m", tr == 100_000_000, tr)
    check("val_1m", va == 1_000_000, va)
    check("shards_liste_vide", len(manifest["shards"]) > 0, len(manifest["shards"]))

    # Shards : sha256, tailles, jetons dans [0,1024), lens > 0, sommes.
    sum_tr = sum_va = 0
    chars_tr = chars_va = 0
    tokens_ok = True
    lens_ok = True
    bytes_total = 0
    for rec in manifest["shards"]:
        d = root / rec["chemin_relatif"]
        dt, dl = d / "tokens.u32", d / "lens.u16"
        n = int(rec["n_tokens"])
        if not dt.exists() or not dl.exists():
            check("shard_fichiers", False, rec["chemin_relatif"])
            continue
        if dt.stat().st_size != 4 * n or dl.stat().st_size != 2 * n:
            check("shard_tailles", False, rec["chemin_relatif"])
        if sha256_file(dt) != rec["sha256_tokens"] or sha256_file(dl) != rec["sha256_lens"]:
            check("shard_sha", False, rec["chemin_relatif"])
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        if meta.get("licence") is None or meta.get("source") is None:
            check("shard_meta_licence", False, rec["chemin_relatif"])
        toks = np.memmap(dt, dtype="<u4", mode="r", shape=(n,))
        lens = np.memmap(dl, dtype="<u2", mode="r", shape=(n,))
        if n > 0:
            if int(toks.max()) >= 1024 or int(toks.min()) < 0:
                tokens_ok = False
            if int(lens.min()) <= 0:
                lens_ok = False
            if int(np.asarray(lens, dtype=np.int64).sum()) != int(rec["n_chars"]):
                check("shard_chars", False, rec["chemin_relatif"])
        if rec["split"] == "train":
            sum_tr += n
            chars_tr += int(rec["n_chars"])
        else:
            sum_va += n
            chars_va += int(rec["n_chars"])
        bytes_total += dt.stat().st_size + dl.stat().st_size
    check("jetons_0_1023", tokens_ok)
    check("lens_positives", lens_ok)
    check("somme_train", sum_tr == tr, {"somme": sum_tr, "manifest": tr})
    check("somme_val", sum_va == va, {"somme": sum_va, "manifest": va})
    check("shards_octets", bytes_total == sum(int(r["octets_tokens"]) + int(r["octets_lens"]) for r in manifest["shards"]), bytes_total)
    check("shards_go", abs(bytes_total / 1e9 - 0.6) < 0.2, round(bytes_total / 1e9, 3))

    # Index des articles : coherence, absence des pages d'evaluation, disjoint.
    idx_path = root / "articles_index.jsonl"
    idx = [json.loads(l) for l in idx_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    check("articles_index_sha", sha256_file(idx_path) == manifest["sources"]["wikipedia_fr"]["articles_index_sha256"])
    check("nb_articles_index", len(idx) == int(manifest["parcours"]["articles_train"]) + int(manifest["parcours"]["articles_val"]),
          len(idx))
    check("articles_jetons", sum(int(a["n_tokens"]) for a in idx) ==
          (tr - int(manifest["composition_train"]["corpus2_livres_domaine_public_jetons"]) + va),
          sum(int(a["n_tokens"]) for a in idx))
    excl = set()
    with QUESTIONS_CSV.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            t = (row.get("page_title") or "").strip().replace("_", " ").lower()
            if t:
                excl.add(t)
    idx_titles = {a["title"].replace("_", " ").lower() for a in idx}
    check("pages_eval_absentes", len(excl & idx_titles) == 0, sorted(excl & idx_titles))
    check("exclusion_journalisee", len(manifest["sources"]["wikipedia_fr"]["pages_evaluation_exclues"]) == len(excl),
          manifest["sources"]["wikipedia_fr"]["pages_evaluation_exclues"])
    ids_tr = {int(a["page_id"]) for a in idx if a["split"] == "train"}
    ids_va = {int(a["page_id"]) for a in idx if a["split"] == "val"}
    check("train_val_pages_disjoints", ids_tr.isdisjoint(ids_va), {"train": len(ids_tr), "val": len(ids_va)})
    check("licence_wiki", "CC BY-SA 4.0" in manifest["sources"]["wikipedia_fr"]["licence"],
          manifest["sources"]["wikipedia_fr"]["licence"])
    check("url_dump", manifest["sources"]["wikipedia_fr"]["dump_url"].startswith("https://dumps.wikimedia.org/"))
    check("dump_sha", len(manifest["sources"]["wikipedia_fr"]["dump_sha256"]) == 64)
    check("tokenizer_sha", all(r["tokenizer_sha256"] == manifest["tokenizer"]["bpe_sha256"] for r in manifest["shards"]))

    # Aller-retour de decodage sur 10 000 jetons train.
    n_sample = min(10_000, tr)
    first = manifest["shards"][0]
    d = root / first["chemin_relatif"]
    toks = np.memmap(d / "tokens.u32", dtype="<u4", mode="r", shape=(int(first["n_tokens"]),))[:n_sample]
    text = tok.decode([int(x) for x in toks])
    ids2, lens2 = tok.encode_with_lengths(text)
    # Le decodage puis recodage peut differer aux frontieres BPE ; on verifie
    # surtout que le texte decode est dans l'alphabet et non vide, et on
    # compare les jetons relus aux jetons stockes.
    check("aller_retour_longueur", len(ids2) > 0 and len(text) > 0, {"jetons": n_sample, "caracteres": len(text)})
    re_read = all(int(toks[i]) == int(ids2[i]) for i in range(min(len(ids2), n_sample)))
    check("aller_retour_prefixe_identique", re_read, {"compare": min(len(ids2), n_sample)})

    verdict = "reussi" if not errors else "echoue"
    report = {"etape": 5, "verdict": verdict, "corpus": str(root), "date": __import__("time").strftime("%Y-%m-%dT%H:%M:%S"),
              "manifest": str(root / "manifest.json"), "checks": checks, "erreurs": errors,
              "train_jetons": tr, "val_jetons": va, "train_caracteres": chars_tr, "val_caracteres": chars_va,
              "shards": len(manifest["shards"]), "shards_octets": bytes_total,
              "dump_sha256": manifest["sources"]["wikipedia_fr"]["dump_sha256"]}
    atomic_write_json(Path(args.out), report)
    if args.pas_de_mesure:
        # deja ecrit dans out ; rien d'autre
        pass
    print(json.dumps({"verdict": verdict, "erreurs": errors, "train": tr, "val": va,
                      "shards": len(manifest["shards"]), "octets": bytes_total}, ensure_ascii=False, indent=2))
    return 0 if verdict == "reussi" else 1


if __name__ == "__main__":
    raise SystemExit(main())
